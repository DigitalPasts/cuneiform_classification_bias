"""
Rebuild a mask/X/UNK-aligned Unicode cuneiform level for the corpus.

Problem: oracc-parser's Unicode string (`get_unicode_texts` / `signs_to_unicode`)
is built at SIGN granularity and, unlike the word-level strings, it (a) *drops*
masked words (proper nouns / numbers) instead of emitting their POS tag, and
(b) handles breakage per-sign instead of emitting a word-level `X`/`UNK`. So the
Unicode level does not carry the same masks/X/UNK tokens as transliteration /
normalization / lemmatization — the four levels must match on those for a fair
comparison.

Fix: rebuild the Unicode at WORD granularity, mirroring `text_builder.words_to_text`
exactly (empty -> `UNK`, POS in mask set -> the POS tag, break_perc > break_t ->
`X`, with X > mask > UNK precedence, and de-dup by `ref` as the transliteration
path does), but emitting each KEPT word's cuneiform signs instead of its reading.
Everything comes from the on-disk word CSVs (per-sign `unicode` + `break_info`,
`raw_pos`, `signs_break_pct`), so no JSON re-parse is needed.

Output is WORD-SEGMENTED (space between word tokens; a token is either an ASCII
tag — `X`/`UNK`/`PN`/`NUM`/… — or a word's concatenated cuneiform signs). The
baseline "unsegmented" level is produced downstream by splitting each cuneiform
token into codepoints while leaving ASCII tags whole (see `unsegment`).

    PYTHONUTF8=1 python scripts/corpus/unicode_masked.py            # break_t=0.5 (chosen corpus)
    PYTHONUTF8=1 python scripts/corpus/unicode_masked.py -b 1.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import pandas as pd
from tqdm import tqdm

from oracc_parser import reference_data
import oracc_parser.settings as settings
from oracc_parser.io.word_csv import load_word_csv
from oracc_parser.parsing.parse_words import _load_lookups, _normalize_pos

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_mapping as lm

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
CACHE_DIR = REPO_ROOT / "data" / "flat_cache"

# cuneiform Unicode blocks start at U+12000; ASCII tags (X/UNK/PN/NUM/...) never do.
CUNEIFORM_START = "\U00012000"


def load_mask_set() -> set[str]:
    """Normalized POS tags that get masked (numbers + proper nouns)."""
    df = reference_data.get_pos_tags()
    tags = {str(r["Update to"]) for _, r in df.iterrows()
            if str(r["To mask"]).strip().lower() == "yes"}
    return tags - {"nan", ""}


def _norm_pos(raw_pos: str) -> str:
    info = _normalize_pos(raw_pos or "")
    return info.normalized_pos if info else ""


def build_masked_unicode(wdf: pd.DataFrame, mask_set: set[str],
                         max_break_fraction: float) -> str:
    """Word-segmented Unicode with masks/X/UNK aligned to the word levels.

    Mirrors `words_to_text` (frag path): de-dup by `ref`; per word, value =
    concatenated cuneiform signs (or `UNK` if none); POS in mask_set overrides
    to the tag; break_perc > max_break_fraction overrides to `X` (X > mask > UNK).
    """
    if wdf.empty:
        return ""
    d = wdf.drop_duplicates(subset="ref").copy()
    d["_bp"] = pd.to_numeric(d["signs_break_pct"], errors="coerce")
    d = d.dropna(subset=["_bp"])
    d["_line"] = pd.to_numeric(d["line"], errors="coerce").fillna(0)

    lines: list[str] = []
    for _, ldf in d.groupby("_line", sort=True):
        toks: list[str] = []
        for _, r in ldf.iterrows():
            signs = "".join(s for s in str(r["unicode"]).split("; ") if s)
            val = signs if signs else "UNK"
            if _norm_pos(r["raw_pos"]) in mask_set:      # mask overrides UNK
                val = _norm_pos(r["raw_pos"])
            if r["_bp"] > max_break_fraction:            # break overrides all
                val = "X"
            toks.append(val)
        if toks:
            lines.append(" ".join(toks))
    return "\n".join(lines)


def unsegment(word_segmented: str) -> str:
    """Split cuneiform tokens into codepoints; leave ASCII tags whole.

    'X 𒀀𒋙 NUM' -> 'X 𒀀 𒋙 NUM'. So under \\S+ tokenization each sign and each
    tag is one token (masks/X/UNK stay intact instead of splitting into letters).
    """
    out = []
    for tok in word_segmented.split():
        out.append(tok if tok.isascii() else " ".join(tok))
    return " ".join(out)


def word_csv_path(project: str, text_id: str) -> Path:
    return settings.word_csv_dir() / project / f"{text_id}.csv"


def cache_path(break_t: float, min_real_tokens: int = lm.CHOSEN_MIN_REAL_TOKENS) -> Path:
    """Cache file for a corpus. The chosen corpus (lm.CHOSEN_MIN_REAL_TOKENS real
    tokens) keeps the plain name; other real-token thresholds get an `_r{N}` suffix."""
    suffix = "" if min_real_tokens == lm.CHOSEN_MIN_REAL_TOKENS else f"_r{min_real_tokens}"
    return CACHE_DIR / f"unicode_masked_b{break_t:.1f}{suffix}.parquet"


def build_for_corpus(break_t: float,
                     min_real_tokens: int = lm.CHOSEN_MIN_REAL_TOKENS) -> Path:
    _load_lookups()
    mask_set = load_mask_set()
    corp = lm.load_corpus(break_t, min_real_tokens)
    print(f"Corpus: {len(corp):,} texts  (break_t={break_t}, real_tokens>={min_real_tokens}, "
          f"mask set={sorted(mask_set)})")

    rows = []
    missing = 0
    for _, r in tqdm(corp.iterrows(), total=len(corp), desc="rebuild unicode"):
        p = word_csv_path(str(r["project"]), str(r["text_id"]))
        if not p.exists():
            missing += 1
            rows.append({"id": r["id"], "unicode_masked": ""})
            continue
        try:
            wdf = load_word_csv(p)
        except Exception:
            wdf = pd.DataFrame()
        rows.append({"id": r["id"],
                     "unicode_masked": build_masked_unicode(wdf, mask_set, break_t)})
    if missing:
        print(f"  !! {missing} texts had no word CSV on disk (left empty)")

    out = pd.DataFrame(rows)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = cache_path(break_t, min_real_tokens)
    out.to_parquet(cache, index=False)
    print(f"Wrote {cache}  ({len(out):,} rows)")
    return cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--break-t", type=float, default=lm.CHOSEN_BREAK_T)
    ap.add_argument("-r", "--min-real-tokens", type=int, default=lm.CHOSEN_MIN_REAL_TOKENS,
                    help="real-token threshold of the corpus to build for (default: chosen 20; "
                         "other values are for the sensitivity check)")
    args = ap.parse_args()
    build_for_corpus(args.break_t, args.min_real_tokens)


if __name__ == "__main__":
    main()
