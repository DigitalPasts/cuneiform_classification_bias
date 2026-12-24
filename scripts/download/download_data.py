"""
Regenerate the ORACC dataset (oracc_data/) from Zenodo via oracc-parser.

This reproduces the corpus the study uses, without depending on any previously
downloaded copy. It:
  1. fetch_data()            -> downloads catalogues.zip -> oracc_data/catalogues/
  2. extract_project_csvs()  -> lazily downloads each project's per-word CSVs
                                (by umbrella zip) -> oracc_data/oracc_csvs/<slug>/

The canonical project list (140 slugs, 32 umbrella zips) AND the Zenodo record
(dataset version) are pinned in ``scripts/download/project_slugs.json`` so
re-downloads reproduce exactly the same corpus. Pinning the record matters since
oracc-parser 0.1.7, which otherwise downloads the NEWEST dataset version. If the
file is absent, it falls back to every catalogue fetch_data() provides.

Run from the repo root with the `oracc_bias` conda env (Python 3.12):

    python scripts/download/download_data.py
    python scripts/download/download_data.py --check   # just report what's present, no download

Typical wall-clock: ~20-40 min on a normal connection. Idempotent / resumable:
projects already on disk are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

from oracc_parser.download.fetch_data import fetch_data, extract_project_csvs
import oracc_parser.settings as settings

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
SLUGS_JSON = Path(__file__).resolve().parent / "project_slugs.json"


def pinned_slugs() -> list[str] | None:
    if SLUGS_JSON.exists():
        data = json.loads(SLUGS_JSON.read_text(encoding="utf-8"))
        return sorted(data.get("slugs", []))
    return None


def pinned_record() -> str | None:
    """Zenodo record id of the dataset version the corpus was built from."""
    if SLUGS_JSON.exists():
        return json.loads(SLUGS_JSON.read_text(encoding="utf-8")).get("zenodo_record")
    return None


# Pin the dataset version before any download call (oracc-parser >= 0.1.7 reads this).
if pinned_record():
    settings.ZENODO_RECORD_URL = f"https://zenodo.org/records/{pinned_record()}"


def present_report() -> None:
    wd = settings.word_csv_dir()
    if not wd.exists():
        print(f"No word-CSV dir yet: {wd}")
        return
    projs = sorted(d for d in os.listdir(wd) if (wd / d).is_dir())
    total = sum(len(os.listdir(wd / p)) for p in projs)
    print(f"On disk: {len(projs)} projects, {total:,} per-text CSVs in {wd}")
    pinned = pinned_slugs()
    if pinned:
        missing = [s for s in pinned if not (wd / s).exists()]
        print(f"Pinned target: {len(pinned)} projects; missing: {len(missing)}")
        if missing:
            print("  " + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Report what's present; no download.")
    args = ap.parse_args()

    print(f"DATA_DIR = {settings.data_dir()}")
    if args.check:
        present_report()
        return

    print("Step 1/2: fetching catalogues from Zenodo ...")
    fetch_data()  # catalogues.zip -> catalogue_dir(); word CSVs are lazy per-project

    slugs = pinned_slugs()
    if slugs is None:
        slugs = sorted(p.stem for p in settings.catalogue_dir().glob("*.csv"))
        print(f"No pinned slug list; using all {len(slugs)} catalogues.")
    else:
        print(f"Using pinned list of {len(slugs)} projects.")

    print("Step 2/2: downloading per-project word CSVs (by umbrella zip) ...")
    failed = []
    for slug in tqdm(slugs, desc="projects"):
        try:
            extract_project_csvs(slug)  # idempotent: skips if already on disk
        except Exception as e:
            failed.append((slug, f"{type(e).__name__}: {e}"))
            tqdm.write(f"  !! {slug}: {e}")

    print("\nDone.")
    present_report()
    if failed:
        print(f"\n{len(failed)} project(s) failed:")
        for slug, err in failed:
            print(f"  {slug}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
