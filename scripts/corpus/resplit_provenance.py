"""
Re-split the provenience task after the label fixes of 2026-12-13 (relabel_frozen.py).

The provenience split was stratified on the old labels, in which Ur and Tell Khaiber
were one class; after the fix, Ur (21 texts) had a single test text. Provenience is
retrained from scratch anyway, so its split is redrawn with the same procedure as
make_splits.py (task_labels + split_labels: stratified 80/10/10, seed 42) on the frozen
corpus with the corrected labels. The genre and period splits are not touched.

Updates split_provenance in data/dataset/splits.csv, the frozen corpus, and the chunked
corpus (chunks inherit their text's split). The pre-fix files are in
data/dataset/archive_labels_2026-12-12/.

    PYTHONUTF8=1 python scripts/corpus/resplit_provenance.py
"""
from __future__ import annotations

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
import make_splits as MS  # noqa: E402

DS = REPO / "data" / "dataset"
FROZEN = DS / "frozen" / "corpus_frozen.parquet"
CHUNKED = DS / "chunked" / "corpus_chunked.parquet"
SPLITS = DS / "splits.csv"


def main() -> None:
    f = pd.read_parquet(FROZEN).reset_index(drop=True)
    col, drop = MS.TASKS["provenance"]
    y = MS.task_labels(f, col, drop)
    assign = MS.split_labels(y.index, y)
    new = pd.Series([assign.get(i, "") for i in range(len(f))], index=f.id)
    old = f.set_index("id").split_provenance
    print(f"provenience: {len(y)} texts, {y.nunique()} classes; split changed for "
          f"{int((new != old).sum())} texts")
    f["split_provenance"] = new.values
    f.to_parquet(FROZEN, index=False)
    c = pd.read_parquet(CHUNKED)
    c["split_provenance"] = c.parent_id.map(new).fillna("").values
    c.to_parquet(CHUNKED, index=False)
    s = pd.read_csv(SPLITS, dtype=str, keep_default_na=False)
    s["split_provenance"] = s.id.map(new).fillna("")
    s.to_csv(SPLITS, index=False)
    t = f[f.split_provenance != ""]
    print(t.split_provenance.value_counts().to_dict())
    tab = pd.crosstab(t.provenance_norm, t.split_provenance)[["train", "val", "test"]]
    print(tab.sort_values("train").head(8).to_string())


if __name__ == "__main__":
    main()
