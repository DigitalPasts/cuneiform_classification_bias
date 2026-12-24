"""
Apply the label fixes of 2026-12-13 to the frozen dataset, without rebuilding it.

Fixes (both in scripts/corpus/label_mapping.py / data/label_maps/genre_mapping.csv, so a
full rebuild reproduces them):
  - genre map: subgenres 'Delivery note', 'Work contract', 'Work Contract', 'Work-contract',
    'Collection of loans' -> Administrative (found in the review of the hard test texts);
  - provenience: one site under two names (PROVENANCE_SAME_SITE): Tell Billa -> Šibaniba,
    Cutha -> Kutha, Tell Fakhariyah -> Tell Fekheriye; and the urap excavation units
    ('TK1 Room ...'), mapped to Ur by oracc-parser, -> Tell Khaiber (a separate site).
Idempotent: once applied, a rerun finds no differences.

The script RECOMPUTES genre and provenience for every frozen text from the raw catalogue
with the current rules, and compares with the frozen labels. It refuses to write unless
every difference is one of the expected fixes. Texts, splits, and everything else stay as
frozen; the one text that newly enters a provenience class (the 'Cutha' text, before in
'Other') is put in the training split.

Writes data/dataset/frozen/corpus_frozen.parquet, data/dataset/chunked/corpus_chunked.parquet
and data/dataset/splits.csv in place, after copying the previous versions to
data/dataset/archive_labels_2026-12-12/ (local, not tracked).

    PYTHONUTF8=1 python scripts/corpus/relabel_frozen.py [--dry-run]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO / "scripts" / "corpus"))
import label_mapping as lm  # noqa: E402

DS = REPO / "data" / "dataset"
FROZEN = DS / "frozen" / "corpus_frozen.parquet"
CHUNKED = DS / "chunked" / "corpus_chunked.parquet"
SPLITS = DS / "splits.csv"
ARCH = DS / "archive_labels_2026-12-12"
GENRE_FIX = {"Delivery note", "Work contract", "Work Contract", "Work-contract", "Collection of loans"}


def parser_city(raw: str) -> str:
    from oracc_parser.metadata import populate
    populate._ensure_loaded()
    return populate._get_city(raw, "relabel", "relabel").city_name   # '' -> CITY NOT MAPPED YET


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    f = pd.read_parquet(FROZEN)
    x = f[["id", "project", "genre_norm", "provenance_norm"]].copy()
    x["text_id"] = x.id.str.split("_").str[-1]
    x = lm.attach_catalogue_fields(x)
    # genre, recomputed
    g = [lm.normalize_genre(a_, b, c) for a_, b, c in zip(x.raw_genre, x.genres, x.subgenre)]
    g = [lm.recover_blank_genre(p, d) if v == "" else v for v, p, d in zip(g, x.project, x.designation)]
    x["genre_new"] = g
    src = [lm.genre_source(a_, b, c) for a_, b, c in zip(x.raw_genre, x.genres, x.subgenre)]
    x["genre_fix"] = [s == "subgenre" and v in GENRE_FIX for s, v in src]
    # provenience, recomputed (same-site merge, then the rare-city cutoff on this corpus)
    cities = {r: parser_city(r) for r in x.raw_provenience.unique()}
    x["provenance_norm_new"] = [lm.normalize_provenance(cities[r], r) for r in x.raw_provenience]
    x = lm.apply_provenance_rare_merge(x, col="provenance_norm_new")

    # --- compare
    dg = x[(x.genre_new != x.genre_norm) & (x.genre_norm != "")]
    bad_g = dg[~dg.genre_fix]
    print(f"genre: {len(dg)} labels differ; {int(dg.genre_fix.sum())} from the map fix; "
          f"{len(bad_g)} unexpected")
    print((dg.genre_norm + " -> " + dg.genre_new).value_counts().to_string())
    dp = x[x.provenance_norm_new != x.provenance_norm]
    exp = dp.provenance_norm.eq("Tell Billa") & dp.provenance_norm_new.eq("Šibaniba") | \
        dp.raw_provenience.eq("Cutha") & dp.provenance_norm_new.eq("Kutha") | \
        dp.raw_provenience.str.startswith(lm.PROVENANCE_TELL_KHAIBER_PREFIX) & \
        dp.provenance_norm.eq("Ur") & dp.provenance_norm_new.eq("Tell Khaiber")
    print(f"provenience: {len(dp)} labels differ; {int(exp.sum())} expected")
    print((dp.provenance_norm + " -> " + dp.provenance_norm_new).value_counts().to_string())
    if len(bad_g) or (~exp).any():
        print("UNEXPECTED differences, nothing written:")
        print(bad_g[["id", "raw_genre", "genres", "subgenre", "genre_norm", "genre_new"]].head(20).to_string())
        print(dp[~exp][["id", "raw_provenience", "provenance_norm", "provenance_norm_new"]].head(20).to_string())
        sys.exit(1)
    if a.dry_run:
        return

    new_g = dict(zip(dg.id, dg.genre_new))
    new_p = dict(zip(dp.id, dp.provenance_norm_new))
    entering = set(dp[dp.provenance_norm == "Other"].id)   # newly inside a target class
    ARCH.mkdir(parents=True, exist_ok=True)
    for p in (FROZEN, CHUNKED, SPLITS):
        if not (ARCH / p.name).exists():      # keep the ORIGINAL (pre-relabel) files
            shutil.copy2(p, ARCH / p.name)

    def patch(df: pd.DataFrame, key: str) -> pd.DataFrame:
        df = df.copy()
        df["genre_norm"] = [new_g.get(k, v) for k, v in zip(df[key], df.genre_norm)]
        df["provenance_norm"] = [new_p.get(k, v) for k, v in zip(df[key], df.provenance_norm)]
        m = df[key].isin(entering) & (df.split_provenance == "")
        df.loc[m, "split_provenance"] = "train"
        return df

    f2 = patch(f, "id")
    f2.to_parquet(FROZEN, index=False)
    c = pd.read_parquet(CHUNKED)
    patch(c, "parent_id").to_parquet(CHUNKED, index=False)
    s = pd.read_csv(SPLITS, dtype=str, keep_default_na=False)
    s.loc[s.id.isin(entering) & (s.split_provenance == ""), "split_provenance"] = "train"
    s.to_csv(SPLITS, index=False)
    print(f"written; {len(entering)} text(s) newly in a provenience class -> train; "
          f"provenience classes now {f2[f2.split_provenance != ''].provenance_norm.nunique()}; "
          f"previous files in {ARCH.relative_to(REPO)}")


if __name__ == "__main__":
    main()
