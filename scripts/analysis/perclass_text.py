"""
Per-class test scores per text for every model, task, and word level.

The NB / LR baselines are refitted exactly as in baseline_clf.py (same vectorizers and
classifiers, deterministic) because that script saves only LR's per-chunk per-class table;
their per-text predictions are written to results/baselines/chunked/preds/ and checked
against results/baselines/chunked/summary.csv. Transformers: the saved per-text test
predictions of the runs at the selected learning rate (3 seeds; scores averaged over seeds).

Output: results/perclass/perclass_text.csv (model, task, level, class, support,
precision, recall, f1, n_pred = texts predicted as the class).

    PYTHONUTF8=1 python scripts/analysis/perclass_text.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB

import baseline_clf as B
import unicode_init as U  # Unicode subword runs: readings init (see unicode_init.py)

REPO = B.REPO_ROOT
PRED_DIR = REPO / "results" / "baselines" / "chunked" / "preds"
RUN_DIR = REPO / "results" / "models" / "runs"
SEL = REPO / "results" / "models" / "selected_lr.csv"
OUT = REPO / "results" / "perclass" / "perclass_text.csv"
TRANSFORMERS = ["mmbert", "camelbert", "mdeberta", "canine", "byt5"]


def baseline_preds(df: pd.DataFrame, task: str, level: str) -> dict[str, pd.DataFrame]:
    label_col, (src, transform) = B.TASK_LABEL[task], B.LEVELS[level]
    split_col = f"split_{task}"
    d = df[df[split_col].isin(["train", "test"])].copy()
    d["text"] = d[src].fillna("").astype(str).map(transform)
    tr, te = d[d[split_col] == "train"], d[d[split_col] == "test"]
    out = {}
    for tag, tfidf, clf in (("nb", False, MultinomialNB()),
                            ("lr", True, LogisticRegression(max_iter=5000))):
        vec = B._vec(tfidf, level)
        clf.fit(vec.fit_transform(tr["text"]), tr[label_col])
        proba = pd.DataFrame(clf.predict_proba(vec.transform(te["text"])),
                             columns=clf.classes_, index=te.index)
        mean = proba.groupby(te["parent_id"]).mean()
        gold = te.groupby("parent_id")[label_col].first().loc[mean.index]
        out[tag] = pd.DataFrame({"id": mean.index, "gold": gold.values,
                                 "pred": mean.idxmax(axis=1).values})
    return out


def scores(p: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    pr, rc, f, s = precision_recall_fscore_support(p["gold"], p["pred"], labels=classes,
                                                   average=None, zero_division=0)
    n_pred = p["pred"].value_counts().reindex(classes, fill_value=0).to_numpy()
    return pd.DataFrame({"class": classes, "support": s, "precision": pr, "recall": rc,
                         "f1": f, "n_pred": n_pred})


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines-only", action="store_true",
                    help="only write the baselines' per-text predictions (no transformers, "
                         "no perclass_text.csv), e.g. while the grid is still running")
    args = ap.parse_args()
    df = pd.read_parquet(B.CHUNKED)
    summ = pd.read_csv(B.OUT_DIR / "chunked" / "summary.csv")
    sel = pd.read_csv(SEL).set_index(["model", "task", "level"])["selected_lr"]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in B.TASK_LABEL:
        for level in B.LEVELS:
            bp = baseline_preds(df, task, level)
            classes = sorted(bp["lr"]["gold"].unique())
            for tag, p in bp.items():
                p.to_csv(PRED_DIR / f"{tag}_{task}_{level}_test_text_preds.csv", index=False,
                         encoding="utf-8")
                ref = summ[(summ.task == task) & (summ.level == level) & (summ.model == tag)
                           & (summ.unit == "text")].iloc[0]
                acc = accuracy_score(p["gold"], p["pred"])
                f1 = f1_score(p["gold"], p["pred"], average="macro", zero_division=0)
                if not (np.isclose(acc, ref["accuracy"]) and np.isclose(f1, ref["f1_macro"])):
                    sys.exit(f"baseline mismatch {tag} {task} {level}: {acc:.4f}/{f1:.4f} vs "
                             f"{ref['accuracy']:.4f}/{ref['f1_macro']:.4f}")
                rows.append(scores(p, classes).assign(model=tag, task=task, level=level))
            for m in ([] if args.baselines_only else TRANSFORMERS):
                lr = sel[(m, task, level)]
                per_seed = []
                for f in sorted(U.run_dir(m, level, RUN_DIR).glob(f"{m}_{task}_{level}_lr{lr:.0e}_s*_test_text_preds.csv")):
                    per_seed.append(scores(pd.read_csv(f, keep_default_na=False), classes))
                if not per_seed:
                    sys.exit(f"no predictions for {m} {task} {level} lr={lr}")
                avg = pd.concat(per_seed).groupby("class", sort=False).mean().reset_index()
                rows.append(avg.assign(model=m, task=task, level=level,
                                       n_seeds=len(per_seed)))
            print(f"{task:11} {level:16} done")
    if args.baselines_only:
        print(f"Wrote baseline predictions in {PRED_DIR.relative_to(REPO)} (match summary.csv)")
        return
    out = pd.concat(rows, ignore_index=True)
    out = out[["model", "task", "level", "class", "support", "precision", "recall", "f1",
               "n_pred"] + (["n_seeds"] if "n_seeds" in out else [])]
    out.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)} and baseline predictions in "
          f"{PRED_DIR.relative_to(REPO)} (baselines match summary.csv)")


if __name__ == "__main__":
    main()
