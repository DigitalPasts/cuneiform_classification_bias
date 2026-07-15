"""
Inspect the provenances that oracc-parser leaves as "CITY NOT MAPPED YET".

oracc-parser maps each text's raw catalogue ``provenience`` string through a bundled
``raw_provenience -> normalized_city`` table (metadata/populate.py ``_get_city``). A
non-empty ``provenience`` that isn't an exact key in that table becomes the placeholder
``CITY NOT MAPPED YET`` (an empty provenience becomes blank instead — a separate case).

This script recovers the *raw* city strings hiding behind that placeholder so we can
decide, per value, whether it is a recoverable real city (e.g. "Babylon (mod. Bābil)"
= Babylon), a region ("Assyria"), or genuinely uncertain ("Various") before merging.

Scope: only texts that are actually in the parsed corpus (have word data) count — a
catalogue row with no word CSV never enters any dataset. It also flags how many texts
fall inside a chosen (break x coverage x min-length) dataset, so the counts are
directly actionable for provenance merging.

Output: ``data/label_review/unmapped_cities.csv`` — one row per unmapped raw city:
``raw_provenience, n_texts, n_texts_in_dataset, n_projects, projects``
(``projects`` = "slug(count)" list, sorted by count).

    PYTHONUTF8=1 python scripts/labels/unmapped_cities.py                 # defaults to the chosen dataset
    PYTHONUTF8=1 python scripts/labels/unmapped_cities.py -b 0.5 -c 0.5 -m 20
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

import oracc_parser.settings as settings

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
CENSUS_CSV = REPO_ROOT / "data" / "census" / "data_validation_per_text.csv"
OUT_CSV = REPO_ROOT / "data" / "label_review" / "unmapped_cities.csv"
PLACEHOLDER = "CITY NOT MAPPED YET"


def catalogue_provenience() -> pd.DataFrame:
    """(project slug, text_id) -> raw provenience, from every raw catalogue CSV."""
    recs = []
    for c in sorted(settings.catalogue_dir().glob("*.csv")):
        df = pd.read_csv(c, dtype=str, keep_default_na=False)
        if "provenience" not in df.columns or "text_id" not in df.columns:
            continue
        for _, r in df.iterrows():
            recs.append((c.stem, r["text_id"], r.get("provenience", "")))
    return pd.DataFrame(recs, columns=["project", "text_id", "raw_provenience"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--break-t", type=float, default=0.5)
    ap.add_argument("-c", "--coverage", type=float, default=0.5)
    ap.add_argument("-m", "--min-tokens", type=int, default=20)
    args = ap.parse_args()

    cache = REPO_ROOT / "data" / "flat_cache" / f"flat_break{args.break_t:.1f}.parquet"
    if not cache.exists():
        sys.exit(f"Flat cache not found: {cache}. Run build_dataset.py at break_t={args.break_t} first.")

    # Parsed texts flagged CITY NOT MAPPED YET (normalized provenance is threshold-
    # independent metadata; the cache just supplies the parsed-corpus membership).
    flat = pd.read_parquet(cache).copy()
    flat["project"] = flat["project"].astype(str).str.replace("/", "-", regex=False)
    cnmy = flat[flat["provenance"] == PLACEHOLDER][["id", "project", "text_id"]].copy()

    # Attach the raw city string.
    cat = catalogue_provenience()
    m = cnmy.merge(cat, on=["project", "text_id"], how="left")
    m["raw_provenience"] = m["raw_provenience"].fillna("(join miss)")

    # Which of these are in the chosen dataset?
    census = pd.read_csv(CENSUS_CSV)
    col = f"nm_cov_{args.break_t:.1f}"
    in_ds = set(census[(census["n_tokens"] >= args.min_tokens)
                       & (census[col] >= args.coverage - 1e-9)]["id"])
    m["in_dataset"] = m["id"].isin(in_ds)

    # Group per raw city.
    def projects_str(g: pd.DataFrame) -> str:
        vc = g["project"].value_counts()
        return "; ".join(f"{p}({n})" for p, n in vc.items())

    out = (m.groupby("raw_provenience")
             .apply(lambda g: pd.Series({
                 "n_texts": len(g),
                 "n_texts_in_dataset": int(g["in_dataset"].sum()),
                 "n_projects": g["project"].nunique(),
                 "projects": projects_str(g),
             }), include_groups=False)
             .reset_index()
             .sort_values(["n_texts", "n_texts_in_dataset"], ascending=False))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")

    total, in_ds_n = len(m), int(m["in_dataset"].sum())
    print(f"'{PLACEHOLDER}' texts (parsed corpus): {total:,} across "
          f"{out.shape[0]} distinct raw cities")
    print(f"of those, in dataset (break_t={args.break_t}, cov>={args.coverage:.0%}, "
          f"min_tokens>={args.min_tokens}): {in_ds_n:,}")
    print(f"\nWrote {OUT_CSV}\n")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
