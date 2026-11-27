"""
FREEZE the corpus — the single self-contained artifact every model consumes.

Combines, per text, the four word-level strings + the three merged labels + the
three frozen per-task splits into one file, so downstream training (baselines,
transformers, LLMs, possibly on another machine) needs NOTHING
but this file: no oracc-parser, no flat cache, no re-parse.

Inputs (all already produced):
  - label_mapping.load_corpus() + add_normalized_labels()  (break_t=0.5, >= 10 real
    norm tokens = label_mapping.CHOSEN_*; genre/provenance/period_norm)
  - data/flat_cache/unicode_masked_b0.5.parquet            (mask/X-aligned unicode, §5)
  - data/dataset/splits.csv                                (per-task 80/10/10, seed 42)

Output (git-TRACKED so a clone has the data without regenerating):
  - data/dataset/frozen/corpus_frozen.parquet    (~19 MB; read with pandas+pyarrow)
  - data/dataset/frozen/DATA_CARD.md             (row/class/split counts + how to load)

Columns: id, project, umbrella, real_tokens, transliteration, lemmatization, normalization,
unicode_masked (word-segmented; unsegment for the "unseg_unicode" level),
genre_norm, provenance_norm, period_norm, split_genre, split_provenance, split_period.
All corpus rows are kept; a text excluded from a task has "" in that split column.

    PYTHONUTF8=1 python scripts/corpus/freeze_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_mapping as lm

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
SPLITS_CSV = REPO_ROOT / "data" / "dataset" / "splits.csv"
UNI_CACHE = REPO_ROOT / "data" / "flat_cache" / f"unicode_masked_b{lm.CHOSEN_BREAK_T:.1f}.parquet"
OUT_DIR = REPO_ROOT / "data" / "dataset" / "frozen"

LEVELS = ["transliteration", "lemmatization", "normalization", "unicode_masked"]
TASKS = {"genre": "genre_norm", "provenance": "provenance_norm", "period": "period_norm"}
COLS = (["id", "project", "umbrella", "real_tokens"] + LEVELS + list(TASKS.values())
        + [f"split_{t}" for t in TASKS])


def build() -> pd.DataFrame:
    if not SPLITS_CSV.exists():
        sys.exit(f"{SPLITS_CSV} missing — run scripts/corpus/make_splits.py first.")
    if not UNI_CACHE.exists():
        sys.exit(f"{UNI_CACHE} missing — run scripts/corpus/unicode_masked.py first.")

    corp = lm.add_normalized_labels(lm.load_corpus())
    corp["umbrella"] = corp["project"].astype(str).str.split("-").str[0]
    uni = pd.read_parquet(UNI_CACHE)
    splits = pd.read_csv(SPLITS_CSV, dtype=str, keep_default_na=False)

    df = corp.merge(uni, on="id", how="left").merge(splits, on="id", how="left")
    df["unicode_masked"] = df["unicode_masked"].fillna("").map(lm.nfc)
    for c in [f"split_{t}" for t in TASKS]:
        df[c] = df[c].fillna("")
    # real tokens per text (the corpus-filter quantity), for per-length-band scoring
    real = lm.real_token_counts(pd.read_csv(lm.CENSUS_CSV))
    df["real_tokens"] = df["id"].map(real)
    if df["real_tokens"].isna().any():
        sys.exit(f"{int(df['real_tokens'].isna().sum())} corpus ids missing from the census")
    df["real_tokens"] = df["real_tokens"].astype(int)
    return df[COLS].reset_index(drop=True)


def _oracc_version() -> str:
    import oracc_parser
    return getattr(oracc_parser, "__version__", "?")


def _zenodo_record() -> str:
    """The pinned dataset version (oracc-parser >= 0.1.7 defaults to the newest one,
    so its settings no longer name the version the corpus was built from)."""
    import json
    slugs = REPO_ROOT / "scripts" / "download" / "project_slugs.json"
    return json.loads(slugs.read_text(encoding="utf-8")).get("zenodo_record", "?")


def data_card(df: pd.DataFrame) -> str:
    lines = [
        "# Frozen dataset — corpus_frozen",
        "",
        f"**{len(df):,} texts.** Frozen corpus for the cuneiform editorial-bias study.",
        f"Corpus filter: `break_t={lm.CHOSEN_BREAK_T}`, "
        f"**≥{lm.CHOSEN_MIN_REAL_TOKENS} real normalization tokens** (see the main "
        "worklog §2). Built with oracc-parser "
        f"{_oracc_version()} (Zenodo record {_zenodo_record()}). Labels merged per `scripts/corpus/label_mapping.py` (§3); splits "
        "are the frozen per-task stratified 80/10/10 (seed 42, §4). Word levels are "
        "Unicode-NFC; duplicates (one tablet in several projects, or identical text) are "
        "reduced to one row each, listed in `duplicates.csv` (§2c).",
        "",
        "## Load it",
        "```python",
        "import pandas as pd",
        "df = pd.read_parquet('data/dataset/frozen/corpus_frozen.parquet')",
        "```",
        "",
        "## Columns",
        "- `id`, `project`, `umbrella` — text id, ORACC (sub)project, umbrella project.",
        "- `real_tokens` — number of real (present, unbroken at `break_t`) normalization "
        "tokens: the corpus-filter quantity, used for per-length-band scoring.",
        "- `transliteration`, `lemmatization`, `normalization` — three word levels "
        "(already carry masks `CN`/`NUM`/… and `X` for broken words).",
        "- `unicode_masked` — the fourth level, **word-segmented** cuneiform with the "
        "SAME masks/`X`/`UNK` as the others. For the *unsegmented* unicode level, split "
        "every cuneiform token into codepoints but keep ASCII tags whole "
        "(`scripts/corpus/unicode_masked.unsegment`, re-exported by the model loader).",
        "- `genre_norm`, `provenance_norm`, `period_norm` — merged task labels.",
        "- `split_genre`, `split_provenance`, `split_period` — `train`/`val`/`test`, or "
        "`\"\"` if the text is excluded from that task.",
        "",
        "## Tasks (train on TRAIN, model-select on VAL, report on TEST)",
    ]
    for task, col in TASKS.items():
        sc = f"split_{task}"
        used = df[df[sc] != ""]
        n = len(used)
        sizes = used[sc].value_counts().reindex(["train", "val", "test"])
        classes = used[col].value_counts()
        lines.append(
            f"- **{task}** — {n:,} texts, {classes.size} classes "
            f"(train {int(sizes['train']):,} / val {int(sizes['val']):,} / "
            f"test {int(sizes['test']):,}). Classes: "
            + ", ".join(f"{c} {int(k)}" for c, k in classes.items()))
    lines += [
        "",
        "## Regenerate",
        "`PYTHONUTF8=1 python scripts/corpus/freeze_dataset.py` (needs the flat cache "
        "and splits; a plain clone already has this frozen file, so regeneration is "
        "only for when the corpus/label rules change).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    df = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / "corpus_frozen.parquet", index=False)
    # duplicate groups removed by label_mapping.load_corpus (worklog §2c)
    census = pd.read_csv(lm.CENSUS_CSV)
    dup = lm.duplicate_groups(lm.load_corpus(dedupe=False), lm.real_token_counts(census))
    dup.to_csv(OUT_DIR / "duplicates.csv", index=False, encoding="utf-8")
    dropped = dup[~dup["kept"]]
    print(f"Duplicates: {dup['kept'].sum()} groups, {len(dropped)} rows dropped "
          f"({dropped['reason'].value_counts().to_dict()}) -> duplicates.csv")
    (OUT_DIR / "DATA_CARD.md").write_text(data_card(df), encoding="utf-8")

    print(f"Froze {len(df):,} texts -> {OUT_DIR}")
    for task, col in TASKS.items():
        sc = f"split_{task}"
        used = df[df[sc] != ""]
        sizes = used[sc].value_counts().reindex(["train", "val", "test"])
        print(f"  {task:11}: {len(used):,} texts, {used[col].nunique()} classes "
              f"(train {int(sizes['train']):,}/val {int(sizes['val']):,}/"
              f"test {int(sizes['test']):,})")
    print("Wrote corpus_frozen.parquet, DATA_CARD.md")


if __name__ == "__main__":
    main()
