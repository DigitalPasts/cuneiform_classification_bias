"""
Information shared among word levels, and the label information each level carries
(paper §3.1.1, "Information shared among word levels").

The four levels are aligned WORD BY WORD within each tablet line (transliteration,
lemmatization, normalization, and word-segmented unicode = the word's sign sequence).
Lines whose word counts differ between levels (2.3% of lines, mostly inline `{{ }}`
glosses in the transliteration) are skipped. Positions where ANY level carries a tag
(X = broken, UNK = unannotated, or a proper-noun/number mask) are excluded: tags are
identical across levels by construction and are not interpretation.

Part 1, level vs level (all aligned real words of the corpus, no labels):
  H(A), H(B), I(A;B), H(B|A), NMI = I(A;B) / min(H(A), H(B))
  H(B|A) = what level B says that level A does not determine; e.g.
  H(norm|translit) = the reconstruction normalization adds to the transliteration.

Part 2, level vs label (per task; words of the task's TRAIN texts; Y = the text's
class, so every token of a text carries its label):
  I(Y; W_l)          label information in one token of level l
  I(Y; W_b | W_a)    label information level b adds beyond level a
Plug-in estimates are biased upward for large vocabularies, so each is reported with
its mean over K label permutations and the EXCESS = observed - permutation mean, which
is the quantity to interpret. Excess is also given as a share of H(Y).
  I(Y; W_l)          labels are shuffled across all TEXTS (vocabulary and text lengths
                     unchanged).
  I(Y; W_b | W_a)    LOCAL permutation (Runge 2018; Kim et al. 2022): for each word w_a,
                     labels are shuffled among the texts that contain w_a. This keeps the
                     dependence of Y on W_a, which a shuffle across all texts destroys; that
                     shuffle over-corrects. All tokens of w_a in one text move together,
                     since a text renders the same word consistently.

All entropies in bits.

    PYTHONUTF8=1 python scripts/analysis/level_information.py [--perms 20]

Outputs in results/information/: level_pairs.csv, label_information.csv,
alignment_coverage.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
FROZEN = REPO_ROOT / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT_DIR = REPO_ROOT / "results" / "information"

# level name -> frozen column; unicode_masked is word-segmented (a word's signs joined)
LEVELS = {"transliteration": "transliteration", "lemmatization": "lemmatization",
          "normalization": "normalization", "unicode": "unicode_masked"}
SHORT = {"transliteration": "tr", "lemmatization": "lem", "normalization": "norm",
         "unicode": "uni"}
# X / UNK + the 14 POS masks applied by oracc-parser (build_dataset.load_mask_set)
MASKS = {"CN", "DN", "EN", "GN", "LN", "MN", "NUM", "ON", "PN", "QN", "RN", "SN", "TN", "WN"}
TAGS = {"X", "UNK"} | MASKS
TASKS = {"genre": "genre_norm", "provenance": "provenance_norm", "period": "period_norm"}
SEED = 42


# ---------------------------------------------------------------------------
# Aligned word positions
# ---------------------------------------------------------------------------

def aligned_positions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per aligned REAL word position: text id + an int code per level.
    Returns (positions, coverage counts)."""
    cols = list(LEVELS.values())
    ids, toks = [], {lv: [] for lv in LEVELS}
    n_lines = n_lines_ok = n_words = n_words_ok = n_tagged = 0
    for row in df[["id", *cols]].itertuples(index=False):
        tid = row[0]
        per = [str(x).split("\n") for x in row[1:]]
        if len({len(p) for p in per}) != 1:
            raise ValueError(f"{tid}: levels have different line counts")
        for lines in zip(*per):
            words = [ln.split() for ln in lines]
            n = len(words[2])                   # normalization
            n_lines += 1
            n_words += n
            if any(len(w) != n for w in words):
                continue
            n_lines_ok += 1
            n_words_ok += n
            for tup in zip(*words):
                if any(t in TAGS for t in tup):
                    n_tagged += 1
                    continue
                ids.append(tid)
                for lv, t in zip(LEVELS, tup):
                    toks[lv].append(t)
    pos = pd.DataFrame({"id": ids})
    for lv in LEVELS:
        pos[lv] = pd.factorize(pd.Series(toks[lv]))[0].astype(np.int64)
    cov = {"lines": n_lines, "lines_aligned": n_lines_ok,
           "norm_words": n_words, "norm_words_in_aligned_lines": n_words_ok,
           "aligned_positions_with_a_tag": n_tagged, "aligned_real_positions": len(pos)}
    return pos, cov


# ---------------------------------------------------------------------------
# Plug-in entropies
# ---------------------------------------------------------------------------

def _joint(*codes: np.ndarray) -> np.ndarray:
    key = codes[0].astype(np.int64)
    for c in codes[1:]:
        key = key * (int(c.max()) + 1) + c
    return key


def H(*codes: np.ndarray) -> float:
    """Joint plug-in entropy (bits) of one or more aligned int code arrays."""
    _, cnt = np.unique(_joint(*codes) if len(codes) > 1 else codes[0],
                       return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log2(p)).sum())


def local_cmi(y_text: np.ndarray, text: np.ndarray, a: np.ndarray, b: np.ndarray,
              rng: np.random.Generator, perms: int) -> tuple[float, np.ndarray]:
    """I(Y; B | A) over tokens, and its values under `perms` local permutations.

    y_text: label code per text; text: text index per token; a, b: codes per token (a may
    be a joint code, e.g. of word and project). A block is one (a, text) pair; within each
    value of a, the labels of its blocks are shuffled."""
    a = np.unique(a, return_inverse=True)[1].astype(np.int64)
    ab = np.unique(_joint(a, b), return_inverse=True)[1].astype(np.int64)
    hA, hAB = H(a), H(ab)
    cmi = lambda y: H(y, a) + hAB - hA - H(y, ab)
    n_text = int(text.max()) + 1
    blocks, block_of = np.unique(a * n_text + text, return_inverse=True)
    y_block = y_text[blocks % n_text]
    stratum = blocks // n_text                       # sorted, since `blocks` is
    null = [cmi(y_block[np.lexsort((rng.random(len(blocks)), stratum))][block_of])
            for _ in range(perms)]
    return cmi(y_text[text]), np.array(null)


def level_pairs(pos: pd.DataFrame) -> pd.DataFrame:
    h = {lv: H(pos[lv].values) for lv in LEVELS}
    rows = []
    for a in LEVELS:
        for b in LEVELS:
            if a == b:
                continue
            hab = H(pos[a].values, pos[b].values)
            mi = h[a] + h[b] - hab
            rows.append({"a": a, "b": b, "vocab_a": int(pos[a].max()) + 1,
                         "vocab_b": int(pos[b].max()) + 1, "H_a": h[a], "H_b": h[b],
                         "I_ab": mi, "H_b_given_a": hab - h[a],
                         "NMI": mi / min(h[a], h[b])})
    return pd.DataFrame(rows)


def label_information(pos: pd.DataFrame, df: pd.DataFrame, perms: int) -> pd.DataFrame:
    """I(Y;W_l) with labels permuted across texts, and I(Y;W_b|W_a) with labels permuted
    among the texts that share w_a (local_cmi), per task."""
    rng = np.random.default_rng(SEED)
    rows = []
    for task, col in TASKS.items():
        tr = df[df[f"split_{task}"] == "train"][["id", col]]
        texts = tr["id"].values
        y_text = pd.factorize(tr[col])[0].astype(np.int64)
        p = pos[pos["id"].isin(set(texts))]
        text_idx = pd.Series(np.arange(len(texts)), index=texts).loc[p["id"].values].values
        W = {lv: p[lv].values for lv in LEVELS}
        hW = {lv: H(W[lv]) for lv in LEVELS}        # Y-independent, computed once

        def stats(y_tok: np.ndarray) -> dict:
            out = {"H_Y": H(y_tok)}
            hYW = {lv: H(y_tok, W[lv]) for lv in LEVELS}
            for lv in LEVELS:
                out[f"I(Y;{SHORT[lv]})"] = out["H_Y"] + hW[lv] - hYW[lv]
            return out

        obs = stats(y_text[text_idx])
        draws = [stats(rng.permutation(y_text)[text_idx]) for _ in range(perms)]
        null = {k: np.array([n[k] for n in draws]) for k in obs if k != "H_Y"}
        for a in LEVELS:
            for b in LEVELS:
                if a != b:
                    k = f"I(Y;{SHORT[b]}|{SHORT[a]})"
                    obs[k], null[k] = local_cmi(y_text, text_idx, W[a], W[b], rng, perms)
        for k, vals in null.items():
            exc = obs[k] - vals.mean()
            rows.append({"task": task, "quantity": k, "observed": obs[k],
                         "perm_mean": vals.mean(), "perm_sd": vals.std(ddof=1),
                         "excess": exc, "excess_share_of_H_Y": exc / obs["H_Y"],
                         "H_Y": obs["H_Y"], "n_tokens": len(p), "n_texts": len(texts),
                         "perms": perms})
        print(f"  {task}: {len(p):,} tokens from {len(texts):,} train texts", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_parquet(FROZEN)
    pos, cov = aligned_positions(df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([cov]).to_csv(OUT_DIR / "alignment_coverage.csv", index=False)
    print(f"Aligned lines {cov['lines_aligned']:,}/{cov['lines']:,} "
          f"({cov['lines_aligned'] / cov['lines']:.1%}); real aligned positions "
          f"{cov['aligned_real_positions']:,} (excluded {cov['aligned_positions_with_a_tag']:,} "
          f"with a tag)", flush=True)

    pairs = level_pairs(pos)
    pairs.to_csv(OUT_DIR / "level_pairs.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\nLevel vs level (bits):")
        print(pairs.to_string(index=False))

    print(f"\nLabel information ({args.perms} permutations) ...", flush=True)
    lab = label_information(pos, df, args.perms)
    lab.to_csv(OUT_DIR / "label_information.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(lab.pivot(index="quantity", columns="task", values="excess").to_string())
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
