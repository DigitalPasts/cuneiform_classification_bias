"""
Freeze the train/val/test splits used by every model (baselines + LLMs).

Per the design decision (Session 4): a SEPARATE stratified 80/10/10 split per
classification task, so each split is stratified on that task's own label. The
same split is reused by the NB/LR baselines and later by the transformer / LLM
runs, so their numbers are comparable.

For each task we keep only the target classes (label_mapping drop-sets: genre ->
drop blank/Uncertain/unmapped; provenance -> drop Other/Uncertain; period -> drop
blank/Uncertain/First Millennium/Other), then split stratified on the task label
with a fixed seed. Texts excluded from a task get an empty split cell for it.

Output: data/dataset/splits.csv — one row per corpus text id, columns
``split_genre`` / ``split_provenance`` / ``split_period`` each in
{train, val, test} or "" (excluded from that task).

    PYTHONUTF8=1 python scripts/corpus/make_splits.py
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
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_mapping as lm

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT_CSV = REPO_ROOT / "data" / "dataset" / "splits.csv"

SEED = 42
VAL_FRAC = 0.10
TEST_FRAC = 0.10
MIN_CLASS = 10  # guard: a class this small can't be stratified into 3 splits

# task -> (normalized label column, set of labels to drop from the task)
TASKS = {
    "genre":      ("genre_norm", {"", lm.UNCERTAIN_LABEL}),
    "provenance": ("provenance_norm", {"", lm.PROVENANCE_RARE_LABEL, lm.UNCERTAIN_LABEL}),
    "period":     ("period_norm", {""} | set(lm.PERIOD_NON_TARGET)),
}


def task_labels(corp: pd.DataFrame, col: str, drop: set[str]) -> pd.Series:
    """Series (index = corpus row) of kept task labels; excluded rows dropped."""
    lab = corp[col].fillna("").astype(str).str.strip()
    keep = ~lab.isin(drop)
    if col == "genre_norm":                       # stray unmapped genre values
        keep &= ~lab.str.startswith(lm.GENRE_UNMAPPED)
    lab = lab[keep]
    vc = lab.value_counts()
    small = vc[vc < MIN_CLASS].index
    if len(small):
        print(f"  [{col}] dropping {len(small)} class(es) < {MIN_CLASS}: {list(small)}")
        lab = lab[~lab.isin(small)]
    return lab


def split_labels(ids: pd.Index, y: pd.Series) -> dict[str, str]:
    """Stratified 80/10/10 assignment: id -> train|val|test."""
    ids = pd.Index(ids)
    tr, tmp = train_test_split(ids, test_size=VAL_FRAC + TEST_FRAC,
                               stratify=y.loc[ids], random_state=SEED)
    rel_test = TEST_FRAC / (VAL_FRAC + TEST_FRAC)
    va, te = train_test_split(tmp, test_size=rel_test,
                              stratify=y.loc[tmp], random_state=SEED)
    out = {i: "train" for i in tr}
    out.update({i: "val" for i in va})
    out.update({i: "test" for i in te})
    return out


def main() -> None:
    print("Loading corpus + normalized labels ...")
    corp = lm.add_normalized_labels(lm.load_corpus())
    corp = corp.reset_index(drop=True)
    ids = corp["id"].astype(str)
    print(f"  {len(corp):,} texts\n")

    out = pd.DataFrame({"id": ids})
    for task, (col, drop) in TASKS.items():
        y = task_labels(corp, col, drop)          # indexed by row position
        assign = split_labels(y.index, y)          # row-pos -> split
        colname = f"split_{task}"
        out[colname] = [assign.get(i, "") for i in range(len(corp))]
        # report
        counts = (pd.Series({i: s for i, s in assign.items()})
                  .value_counts().reindex(["train", "val", "test"]))
        n_cls = y.nunique()
        print(f"{task:11}: {int(counts.sum()):>6,} texts, {n_cls} classes  ->  "
              f"train {int(counts['train']):,} / val {int(counts['val']):,} / "
              f"test {int(counts['test']):,}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
