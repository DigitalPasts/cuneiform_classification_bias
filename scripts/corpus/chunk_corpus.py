"""
CHUNK long texts into fragment-sized units (worklog §2b), derived from the frozen corpus.

Why: every model has a fixed input limit (512 subword tokens; 2,048 ByT5 bytes), and a
long text was silently cut to its beginning. Instead we cut long texts IN ADVANCE into
pieces that fit, and treat each piece as its own text with the parent's labels. This is
also a realistic task: fragmentary tablets still need attribution.

Rules
  - Unit = tablet LINES. All four levels have identical line breaks, so the chunk
    boundaries are the same at every level (word counts per line differ between levels
    in ~22% of texts, so word-based cuts would not align).
  - Size = normalization words (incl. X / masks). A text with more than CAP words is cut
    into n = ceil(words / CAP) contiguous, near-EQUAL parts at line boundaries (a
    130-word text at CAP 100 -> 2 x ~65, not 100 + 30); n is raised if a part would
    still exceed CAP. A single line longer than CAP (rare) is split into near-equal word
    runs at each level.
  - Each chunk must itself pass the corpus filter (>= label_mapping.CHOSEN_MIN_REAL_TOKENS
    real tokens = normalization tokens other than X / UNK); shorter chunks are dropped
    and counted. If NO chunk of a text passes, the text is kept whole (unsplit, as
    frozen), so no text leaves the corpus.
  - A chunk inherits its parent's labels AND frozen per-task splits, so all chunks of a
    text are always in the same split (asserted).
  - CAP = CHUNK_CAP_WORDS, calibrated so that >= 99% of chunks fit every model's input
    limit at every level (scripts/models/calibrate_chunk_cap.py).

Outputs (git-tracked, like the frozen corpus):
  data/dataset/chunked/corpus_chunked.parquet   one row per chunk (unsplit texts = 1 row)
  data/dataset/chunked/CHUNK_CARD.md            what was split, label distributions
  data/dataset/chunked/chunking_by_label.csv    per task x class: texts, split texts, units
  data/dataset/chunked/chunking_by_split.csv    per task x split: texts, split texts, units

Columns: id (chunk id: parent id, or "<parent>#c<k>" when split), parent_id, chunk_idx
(1-based), n_chunks (kept chunks of the parent), split_into (chunks made, before the
real-token filter; 1 = unsplit text, identical to frozen), n_words, real_tokens,
parent_real_tokens, project, umbrella, the 4 levels, the 3 labels, the 3 split columns.

    PYTHONUTF8=1 python scripts/corpus/chunk_corpus.py [--cap N] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import numpy as np
import pandas as pd

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "corpus"))
import label_mapping as lm

FROZEN = REPO_ROOT / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT_DIR = REPO_ROOT / "data" / "dataset" / "chunked"

CHUNK_CAP_WORDS = 100          # calibrated with ByT5 at 2,048 bytes: calibrate_chunk_cap.py,
                               # data/dataset/chunked/cap_calibration.csv, worklog §2b
MIN_REAL = lm.CHOSEN_MIN_REAL_TOKENS
LEVELS = ["transliteration", "lemmatization", "normalization", "unicode_masked"]
TASKS = {"genre": "genre_norm", "provenance": "provenance_norm", "period": "period_norm"}
NOT_REAL = {"X", "UNK"}        # real tokens = normalization tokens other than these


def real_count(norm_text: str) -> int:
    return sum(1 for t in norm_text.split() if t not in NOT_REAL)


def _segments(row: pd.Series, cap: int) -> list[dict[str, str]]:
    """Lines as aligned segments {level: text}; a line longer than `cap` normalization
    words becomes several segments (near-equal word runs at each level)."""
    per_level = {lv: str(row[lv]).split("\n") for lv in LEVELS}
    n_lines = {len(v) for v in per_level.values()}
    if len(n_lines) != 1:
        raise ValueError(f"{row['id']}: levels have different line counts {n_lines}")
    segs = []
    for i in range(len(per_level["normalization"])):
        n_norm = len(per_level["normalization"][i].split())
        parts = max(1, math.ceil(n_norm / cap))
        if parts == 1:
            segs.append({lv: per_level[lv][i] for lv in LEVELS})
        else:
            split = {lv: np.array_split(np.array(per_level[lv][i].split(), dtype=object), parts)
                     for lv in LEVELS}
            for k in range(parts):
                segs.append({lv: " ".join(split[lv][k]) for lv in LEVELS})
    return segs


def _partition(sizes: list[int], cap: int) -> list[tuple[int, int]]:
    """Contiguous groups [a, b) of `sizes` (each <= cap) with near-equal totals."""
    total = sum(sizes)
    if total <= cap:
        return [(0, len(sizes))]
    cum = np.cumsum(sizes)
    n = math.ceil(total / cap)
    while True:
        bounds, prev = [0], 0
        for k in range(1, n):
            target = k * total / n
            # boundary j: groups end after segment j-1; choose j with cum[j-1] closest
            cands = range(prev + 1, len(sizes))
            if not cands:
                break
            j = min(cands, key=lambda j: abs(cum[j - 1] - target))
            bounds.append(j)
            prev = j
        bounds.append(len(sizes))
        groups = [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
        if max(int(sum(sizes[a:b])) for a, b in groups) <= cap or n >= len(sizes):
            return groups
        n += 1


def chunk_corpus(df: pd.DataFrame, cap: int = CHUNK_CAP_WORDS) -> tuple[pd.DataFrame, dict]:
    rows, n_dropped, n_long_lines, lost = [], 0, 0, []
    keep_cols = ["project", "umbrella", *TASKS.values(), *[f"split_{t}" for t in TASKS]]
    for _, r in df.iterrows():
        segs = _segments(r, cap)
        n_long_lines += len(segs) - (str(r["normalization"]).count("\n") + 1)
        sizes = [len(s["normalization"].split()) for s in segs]
        groups = _partition(sizes, cap)
        chunks, dropped_here = [], 0
        for a, b in groups:
            txt = {lv: "\n".join(s[lv] for s in segs[a:b]) for lv in LEVELS}
            rt = real_count(txt["normalization"])
            if rt < MIN_REAL:
                dropped_here += 1
                continue
            chunks.append((txt, rt, sum(sizes[a:b])))
        if not chunks:         # every chunk too short: keep the text whole, as frozen
            lost.append(r["id"])
            groups = [(0, len(segs))]
        else:
            n_dropped += dropped_here
        if len(groups) == 1:   # unsplit text: keep it exactly as frozen
            chunks = [({lv: r[lv] for lv in LEVELS}, int(r["real_tokens"]), sum(sizes))]
        for k, (txt, rt, nw) in enumerate(chunks, 1):
            rows.append({
                "id": r["id"] if len(groups) == 1 else f"{r['id']}#c{k}",
                "parent_id": r["id"], "chunk_idx": k, "n_chunks": len(chunks),
                "split_into": len(groups),
                "n_words": nw, "real_tokens": rt, "parent_real_tokens": int(r["real_tokens"]),
                **{c: r[c] for c in keep_cols}, **txt,
            })
    out = pd.DataFrame(rows)
    info = {"cap": cap, "n_dropped_chunks": n_dropped, "n_long_line_splits": n_long_lines,
            "lost_parents": lost}
    return out, info


def check(frozen: pd.DataFrame, ch: pd.DataFrame) -> None:
    """Invariants: every parent kept, labels + splits inherited, same split per parent,
    unsplit texts identical to frozen, chunk real tokens >= MIN_REAL."""
    assert ch["id"].is_unique
    assert set(ch["parent_id"]) == set(frozen["id"]), "a text left the corpus"
    par = frozen.set_index("id")
    for c in [*TASKS.values(), *[f"split_{t}" for t in TASKS]]:
        assert (ch[c].values == par.loc[ch["parent_id"], c].values).all(), c
        assert (ch.groupby("parent_id")[c].nunique() == 1).all(), f"{c} differs within a parent"
    one = ch[ch["split_into"] == 1].set_index("id")
    for lv in LEVELS:
        assert (one[lv] == par.loc[one.index, lv]).all(), f"unsplit text changed at {lv}"
    assert (ch["real_tokens"] >= MIN_REAL).all()
    # where no chunk was dropped, the chunks re-join to exactly the parent's words
    full_ids = ch.loc[ch["n_chunks"] == ch["split_into"], "parent_id"].unique()
    sub = ch[ch["parent_id"].isin(full_ids)].sort_values(["parent_id", "chunk_idx"])
    for lv in LEVELS:
        joined = sub.groupby("parent_id")[lv].agg(" ".join).str.split().map(tuple)
        orig = par.loc[joined.index, lv].str.split().map(tuple)
        assert all(a == b for a, b in zip(joined, orig)), f"words differ at {lv}"


def stats(frozen: pd.DataFrame, ch: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_parents = set(ch.loc[ch["split_into"] > 1, "parent_id"])
    by_label, by_split = [], []
    for task, col in TASKS.items():
        sc = f"split_{task}"
        f = frozen[frozen[sc] != ""]
        c = ch[ch[sc] != ""]
        for lab, g in f.groupby(col):
            n_sp = int(g["id"].isin(split_parents).sum())
            by_label.append({
                "task": task, "label": lab, "n_texts": len(g), "n_split_texts": n_sp,
                "pct_texts_split": round(100 * n_sp / len(g), 1),
                "share_of_all_split_texts": None,   # filled below
                "n_units_after_chunking": int((c[col] == lab).sum()),
            })
        tot = sum(x["n_split_texts"] for x in by_label if x["task"] == task)
        for x in by_label:
            if x["task"] == task:
                x["share_of_all_split_texts"] = round(100 * x["n_split_texts"] / max(1, tot), 1)
        for s in ("train", "val", "test"):
            fs, cs = f[f[sc] == s], c[c[sc] == s]
            by_split.append({"task": task, "split": s, "n_texts": len(fs),
                             "n_split_texts": int(fs["id"].isin(split_parents).sum()),
                             "n_units_after_chunking": len(cs)})
    return pd.DataFrame(by_label), pd.DataFrame(by_split)


def card(frozen, ch, info, by_label, by_split) -> str:
    sp = ch[ch["split_into"] > 1]
    per_parent = sp.groupby("parent_id")["n_chunks"].first()   # chunks kept per split text
    lines = [
        "# Chunked dataset — corpus_chunked",
        "",
        f"Derived from `data/dataset/frozen/corpus_frozen.parquet` by "
        f"`scripts/corpus/chunk_corpus.py` (worklog §2b). Long texts are cut at line "
        f"boundaries into near-equal parts of at most **{info['cap']} normalization words**, "
        f"each kept as its own unit with its parent's labels and frozen splits (all chunks "
        f"of a text are in the same split). Chunks with < {MIN_REAL} real tokens are dropped.",
        "",
        f"- Texts: **{len(frozen):,}** → units: **{len(ch):,}**",
        f"- Texts split: **{len(per_parent):,}** ({100 * len(per_parent) / len(frozen):.1f}%), "
        f"into {len(sp):,} chunks; chunks per split text: median "
        f"{int(per_parent.median())}, mean {per_parent.mean():.1f}, max {int(per_parent.max())}; "
        f"split into 2: {int((per_parent == 2).sum()):,}, 3: {int((per_parent == 3).sum()):,}, "
        f"4+: {int((per_parent >= 4).sum()):,}",
        f"- Chunks dropped (< {MIN_REAL} real tokens): {info['n_dropped_chunks']:,}; "
        f"over-long single lines split: {info['n_long_line_splits']:,}; texts with no "
        f"chunk with >= {MIN_REAL} real tokens (kept whole, unsplit): "
        f"{len(info['lost_parents']):,}",
        "",
        "## Load it",
        "```python",
        "import pandas as pd",
        "df = pd.read_parquet('data/dataset/chunked/corpus_chunked.parquet')",
        "```",
        "`parent_id` joins a chunk to its frozen text; text-level scores aggregate the "
        "chunk predictions per `parent_id`.",
        "",
        "## Split texts per task and class",
        "(`chunking_by_label.csv`; `pct_texts_split` = share of that class's texts that "
        "were split; `share_of_all_split_texts` = that class's share of the task's split "
        "texts)",
    ]
    for task in TASKS:
        t = by_label[by_label["task"] == task].sort_values("n_texts", ascending=False)
        lines += ["", f"### {task}", "",
                  "| class | texts | split | % of class split | % of all split | units after chunking |",
                  "|---|---:|---:|---:|---:|---:|"]
        for _, x in t.iterrows():
            lines.append(f"| {x['label']} | {x['n_texts']:,} | {x['n_split_texts']:,} | "
                         f"{x['pct_texts_split']} | {x['share_of_all_split_texts']} | "
                         f"{x['n_units_after_chunking']:,} |")
        tt = t[["n_texts", "n_split_texts", "n_units_after_chunking"]].sum()
        lines.append(f"| **total** | {tt['n_texts']:,} | {tt['n_split_texts']:,} | "
                     f"{100 * tt['n_split_texts'] / tt['n_texts']:.1f} | 100 | "
                     f"{tt['n_units_after_chunking']:,} |")
    lines += ["", "## Per split", "", "| task | split | texts | split texts | units |",
              "|---|---|---:|---:|---:|"]
    for _, x in by_split.iterrows():
        lines.append(f"| {x['task']} | {x['split']} | {x['n_texts']:,} | "
                     f"{x['n_split_texts']:,} | {x['n_units_after_chunking']:,} |")
    lines += ["", "## Regenerate", "`PYTHONUTF8=1 python scripts/corpus/chunk_corpus.py`"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=CHUNK_CAP_WORDS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    frozen = pd.read_parquet(FROZEN)
    ch, info = chunk_corpus(frozen, args.cap)
    check(frozen, ch)
    by_label, by_split = stats(frozen, ch)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ch.to_parquet(args.out_dir / "corpus_chunked.parquet", index=False)
    by_label.to_csv(args.out_dir / "chunking_by_label.csv", index=False, encoding="utf-8")
    by_split.to_csv(args.out_dir / "chunking_by_split.csv", index=False, encoding="utf-8")
    (args.out_dir / "CHUNK_CARD.md").write_text(card(frozen, ch, info, by_label, by_split),
                                                encoding="utf-8")
    n_split = ch.loc[ch["split_into"] > 1, "parent_id"].nunique()
    print(f"cap {args.cap}: {len(frozen):,} texts -> {len(ch):,} units; {n_split:,} texts "
          f"split; {info['n_dropped_chunks']} chunks dropped (<{MIN_REAL} real); "
          f"{info['n_long_line_splits']} long-line splits; {len(info['lost_parents'])} "
          f"texts kept whole (all chunks short) -> {args.out_dir}")


if __name__ == "__main__":
    main()
