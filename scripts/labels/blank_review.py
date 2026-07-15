"""
Regenerate the "still-unrecovered label" review files, for catalogue hunting.

After the recovery/merge rules in ``label_mapping.py`` run, some texts still have
no usable label. These are the ones worth chasing in the raw ORACC catalogues.
This script lists them per project (where to look) and per text (what to look up),
on the CURRENT chosen corpus with the CURRENT rules — so re-run it whenever the
rules in ``label_mapping.py`` change.

Targets
-------
* **genre** — texts whose ``genre_norm`` is still blank (no genre/genres/subgenre,
  and not caught by the project/publication recovery). Files:
    - ``data/label_review/genre_blank_by_project.csv``   (umbrella, project, n_blank)
    - ``data/label_review/genre_blank_texts.csv``        (per text, + the empty genre fields)
* **provenance** — texts oracc-parser left as ``CITY NOT MAPPED YET`` that the
  city-variant recovery did not rescue (so a raw ``provenience`` string exists but
  isn't mapped — recoverable by hand). Files:
    - ``data/label_review/provenance_unmapped_by_project.csv``  (umbrella, project, n_unmapped)
    - ``data/label_review/provenance_unmapped_texts.csv``       (per text, + raw_provenience)

The genuinely-uncertain provenances (raw ``Uncertain``/``unknown``) are NOT listed
— they fold into ``Uncertain`` and there is nothing to look up.

    PYTHONUTF8=1 python scripts/labels/blank_review.py
    PYTHONUTF8=1 python scripts/labels/blank_review.py -b 0.5 -r 20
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

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "corpus"))
import label_mapping as lm

RESULTS = REPO_ROOT / "data" / "label_review"
PLACEHOLDER = lm.PROVENANCE_PLACEHOLDER  # "CITY NOT MAPPED YET"


def _by_project(df: pd.DataFrame, count_col: str) -> pd.DataFrame:
    return (df.groupby(["umbrella", "project"]).size()
              .reset_index(name=count_col)
              .sort_values(count_col, ascending=False))


def _write(df: pd.DataFrame, name: str) -> Path:
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def review(break_t: float, min_real_tokens: int) -> None:
    corp = lm.load_corpus(break_t, min_real_tokens)
    corp = lm.add_normalized_labels(corp)
    corp["umbrella"] = corp["project"].astype(str).str.split("-").str[0]
    print(f"Corpus: break_t={break_t}, real_tokens>={min_real_tokens} -> {len(corp):,} texts\n")

    # --- GENRE: still-blank after recovery -------------------------------
    gblank = corp[corp["genre_norm"] == ""].copy()
    gcols = [c for c in ("id", "project", "umbrella", "designation", "genre",
                         "genres", "subgenre", "period", "provenance") if c in gblank.columns]
    p1 = _write(_by_project(gblank, "n_blank"), "genre_blank_by_project.csv")
    p2 = _write(gblank[gcols].sort_values(["project", "id"]), "genre_blank_texts.csv")
    print(f"GENRE — still blank: {len(gblank)} texts across {gblank['project'].nunique()} projects")
    print(f"  {p1.name}  /  {p2.name}")
    print(_by_project(gblank, "n_blank").to_string(index=False))
    print()

    # --- PROVENANCE: CITY NOT MAPPED YET not rescued by recovery ----------
    unmapped = corp[(corp["provenance"] == PLACEHOLDER)
                    & (~corp["raw_provenience"].isin(lm.PROVENANCE_RECOVERY))].copy()
    pcols = [c for c in ("id", "project", "umbrella", "designation", "raw_provenience",
                         "period", "genre") if c in unmapped.columns]
    p3 = _write(_by_project(unmapped, "n_unmapped"), "provenance_unmapped_by_project.csv")
    p4 = _write(unmapped[pcols].sort_values(["project", "id"]), "provenance_unmapped_texts.csv")
    print(f"PROVENANCE — '{PLACEHOLDER}' not recovered: {len(unmapped)} texts across "
          f"{unmapped['project'].nunique()} projects, "
          f"{unmapped['raw_provenience'].nunique()} distinct raw proveniences")
    print(f"  {p3.name}  /  {p4.name}")
    print(_by_project(unmapped, "n_unmapped").to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--break-t", type=float, default=lm.CHOSEN_BREAK_T)
    ap.add_argument("-r", "--min-real-tokens", type=int, default=lm.CHOSEN_MIN_REAL_TOKENS)
    args = ap.parse_args()
    review(args.break_t, args.min_real_tokens)


if __name__ == "__main__":
    main()
