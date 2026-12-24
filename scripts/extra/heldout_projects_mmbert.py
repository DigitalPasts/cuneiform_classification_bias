"""
Held-out-project evaluation for mmBERT on genre (companion to
scripts/extra/heldout_projects.py, which does NB/LR on all tasks and levels).

Same texts and the SAME 5 folds as the n-gram run (genre, group = ORACC project, all
11 genre classes are eligible): for each fold k and each scheme (random = stratified
5-fold over texts; grouped = stratified group 5-fold, no project of a test text in
training), mmBERT is fine-tuned on the other four folds and tested on fold k. A random
10% of the training texts (seed 42) is the validation set for early stopping; the
learning rate is the one selected for the main grid (genre validation, seed 42). One seed.

Implementation: `data.load_dataset` is replaced by the chunked corpus with
`split_genre` rewritten per (scheme, fold); everything else is `train.train_one`.
Outputs go to results/heldout/mmbert/<scheme>_f<k>_<level>/ (run JSON + predictions).

    PYTHONUTF8=1 python scripts/extra/heldout_projects_mmbert.py \
        [--levels normalization transliteration] [--folds 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "models"))
sys.path.insert(0, str(_HERE.parent / "analysis"))
import config as C  # noqa: E402
import data as D  # noqa: E402

TASK, GROUP = "genre", "project"
LABEL = f"{TASK}_norm"
OUT = C.REPO_ROOT / "results" / "heldout" / "mmbert"


def fold_table() -> pd.DataFrame:
    """parent_id -> fold per scheme, identical to heldout_projects.py. Read from
    results/heldout/mmbert/folds.csv if present (heldout_projects.py needs oracc-parser,
    which the model environment does not have: write the CSV with `--write-folds` in the
    corpus environment first)."""
    if (OUT / "folds.csv").exists():
        return pd.read_csv(OUT / "folds.csv")
    import heldout_projects as H
    chunks = pd.read_parquet(C.DATASET)
    c = chunks[chunks[f"split_{TASK}"].isin(["train", "val", "test"])]
    texts = c.groupby("parent_id").agg(**{LABEL: (LABEL, "first"), GROUP: (GROUP, "first")})
    keep = H.eligible(texts, LABEL, GROUP)
    texts = texts[texts[LABEL].isin(keep)].reset_index()
    for scheme in ("random", "grouped"):
        texts[scheme] = H.folds(texts, LABEL, GROUP, scheme)
    return texts


def patched_dataset(base: pd.DataFrame, folds: pd.DataFrame, scheme: str, k: int) -> pd.DataFrame:
    f = folds.set_index("parent_id")[scheme]
    rng = np.random.default_rng(42)
    train_texts = f.index[f != k].to_numpy()
    val = set(rng.choice(train_texts, size=int(round(0.1 * len(train_texts))), replace=False))
    split = {p: ("test" if fk == k else ("val" if p in val else "train")) for p, fk in f.items()}
    df = base.copy()
    df[f"split_{TASK}"] = df["parent_id"].map(split).fillna("excluded")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="*", default=["normalization", "transliteration"])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--schemes", nargs="*", default=["grouped", "random"])
    ap.add_argument("--write-folds", action="store_true",
                    help="only compute and save folds.csv (run in the corpus environment)")
    a = ap.parse_args()
    if a.write_folds:
        OUT.mkdir(parents=True, exist_ok=True)
        fold_table().to_csv(OUT / "folds.csv", index=False)
        print(f"wrote {OUT / 'folds.csv'}")
        return
    import train as T  # torch; model environment only
    sel = pd.read_csv(C.OUT_DIR / "selected_lr.csv").set_index(["model", "task", "level"])["selected_lr"]
    base = pd.read_parquet(C.DATASET)
    folds = fold_table()
    OUT.mkdir(parents=True, exist_ok=True)
    folds.to_csv(OUT / "folds.csv", index=False)
    for level in a.levels:
        lr = float(sel[("mmbert", TASK, level)])
        for k in a.folds:
            for scheme in a.schemes:
                out_dir = OUT / f"{scheme}_f{k}_{level}"
                if any(out_dir.glob("*_test_text_preds.csv")):
                    print(f"skip {out_dir.name} (done)", flush=True)
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                df = patched_dataset(base, folds, scheme, k)
                if hasattr(D.load_dataset, "cache_clear"):
                    D.load_dataset.cache_clear()
                D.load_dataset = (lambda d=df: d)          # noqa: E731
                print(f"=== {scheme} fold {k} {level} lr {lr:g}: "
                      f"{(df[f'split_{TASK}'] == 'train').sum()} train units, "
                      f"{(df[f'split_{TASK}'] == 'test').sum()} test units", flush=True)
                res = T.train_one("mmbert", TASK, level, lr, 42, out_dir=out_dir)
                (out_dir / "summary.json").write_text(json.dumps(
                    {k2: v for k2, v in res.items() if isinstance(v, (int, float, str))},
                    indent=2, default=str))


if __name__ == "__main__":
    main()
