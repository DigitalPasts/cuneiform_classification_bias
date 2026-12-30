"""
Held-out-project evaluation for the n-gram baselines (RQ2: does the editorial unit help
the classifier at test time?).

The main experiments use random stratified splits, so a test text's project is (almost
always) also in training, and a model can use what is typical of the project. Here the
same texts are classified twice, with 5-fold cross-validation:

- random:  StratifiedKFold over texts (as in the main splits; projects shared),
- grouped: StratifiedGroupKFold with the ORACC project (or umbrella) as the group, so
           no project of a test text is seen in training.

Same texts, same classes, same fold sizes (roughly), same models (NB on counts, LR on
TF-IDF, with baseline_clf.py's vectorizer: character n-grams since 2026-12-14), so the drop from random to grouped
measures how much the baselines rely on project-specific signal.

Eligible classes: a class must have at least MIN_GROUP_TEXTS texts in at least two
groups, otherwise it cannot be learned from one project and tested on another. Texts of
other classes are dropped (counts printed). Within a grouped fold, a test text whose
class has no training texts in that fold cannot be predicted; it is counted and scored
as wrong (reported as `n_unseen_class`).

Units: the chunked corpus (as the main results); predictions per text = mean chunk
probabilities. The val split is not used (no tuning), so train+val+test are pooled.

    PYTHONUTF8=1 python scripts/extra/heldout_projects.py              # project
    PYTHONUTF8=1 python scripts/extra/heldout_projects.py --group umbrella

Writes results/heldout/{group}_summary.csv, {group}_perclass.csv, {group}_preds.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))  # baseline_clf
import baseline_clf as B

REPO = B.REPO_ROOT
CHUNKED = B.CHUNKED
OUT = REPO / "results" / "heldout"
K = 5
SEED = 42
MIN_GROUP_TEXTS = 5


def eligible(texts: pd.DataFrame, label: str, group: str) -> set[str]:
    k = texts.groupby([label, group]).size()
    k = k[k >= MIN_GROUP_TEXTS].groupby(level=0).size()
    return set(k[k >= 2].index)


def folds(texts: pd.DataFrame, label: str, group: str, scheme: str) -> np.ndarray:
    """Fold index (0..K-1) per text."""
    f = np.full(len(texts), -1)
    y = texts[label].to_numpy()
    if scheme == "random":
        it = StratifiedKFold(K, shuffle=True, random_state=SEED).split(texts, y)
    else:
        it = StratifiedGroupKFold(K, shuffle=True, random_state=SEED).split(
            texts, y, groups=texts[group].to_numpy())
    for i, (_, te) in enumerate(it):
        f[te] = i
    return f


def run(task: str, level: str, chunks: pd.DataFrame, group: str) -> tuple[list, list, list]:
    label = B.TASK_LABEL[task]
    src, transform = B.LEVELS[level]
    split_col = f"split_{task}"
    c = chunks[chunks[split_col].isin(["train", "val", "test"])].copy()
    texts = c.groupby("parent_id").agg(**{label: (label, "first"), group: (group, "first")})
    keep = eligible(texts, label, group)
    texts = texts[texts[label].isin(keep)].reset_index()
    c = c[c.parent_id.isin(texts.parent_id)]
    c["text"] = c[src].fillna("").astype(str).map(transform)
    gold_t = texts.set_index("parent_id")[label]

    rows, pcs, preds = [], [], []
    for scheme in ("random", "grouped"):
        fid = pd.Series(folds(texts, label, group, scheme), index=texts.parent_id)
        cf = c.parent_id.map(fid).to_numpy()
        for tag, tfidf, make in (("nb", False, MultinomialNB),
                                 ("lr", True, lambda: LogisticRegression(max_iter=5000))):
            t0 = time.time()
            text_pred, unseen = {}, 0
            for k in range(K):
                tr, te = c[cf != k], c[cf == k]
                vec = B._vec(tfidf, level)
                Xtr = vec.fit_transform(tr["text"])
                clf = make().fit(Xtr, tr[label])
                proba = pd.DataFrame(clf.predict_proba(vec.transform(te["text"])),
                                     columns=clf.classes_, index=te.index)
                mean = proba.groupby(te["parent_id"]).mean()
                p = mean.idxmax(axis=1)
                seen = set(clf.classes_)
                unseen += int((~gold_t.loc[mean.index].isin(seen)).sum())
                text_pred.update(p.to_dict())
            pr = pd.Series(text_pred).loc[gold_t.index]
            g = gold_t
            classes = sorted(keep)
            f1c = f1_score(g, pr, labels=classes, average=None, zero_division=0)
            rows.append({"task": task, "level": level, "group": group, "scheme": scheme,
                         "model": tag, "n_texts": len(g), "n_classes": len(classes),
                         "n_groups": texts[group].nunique(), "n_unseen_class": unseen,
                         "accuracy": accuracy_score(g, pr),
                         "f1_macro": float(np.mean(f1c)),
                         "f1_weighted": f1_score(g, pr, labels=classes, average="weighted",
                                                 zero_division=0),
                         "seconds": round(time.time() - t0, 1)})
            pcs += [{"task": task, "level": level, "group": group, "scheme": scheme,
                     "model": tag, "label": cl, "f1": f, "support": int((g == cl).sum())}
                    for cl, f in zip(classes, f1c)]
            preds += [{"task": task, "level": level, "group": group, "scheme": scheme,
                       "model": tag, "parent_id": i, "gold": g[i], "pred": pr[i],
                       "fold": int(fid[i]), "group_id": texts.set_index("parent_id")[group][i]}
                      for i in g.index]
            print(f"{task:10} {level:15} {scheme:7} {tag}: macro-F1 {rows[-1]['f1_macro']:.3f} "
                  f"acc {rows[-1]['accuracy']:.3f} (unseen-class texts {unseen}; "
                  f"{rows[-1]['seconds']:.0f}s)", flush=True)
    return rows, pcs, preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["project", "umbrella"], default="project")
    ap.add_argument("--tasks", nargs="*", default=list(B.TASK_LABEL))
    ap.add_argument("--levels", nargs="*", default=list(B.LEVELS))
    a = ap.parse_args()
    chunks = pd.read_parquet(CHUNKED)
    OUT.mkdir(parents=True, exist_ok=True)
    R, P, Q = [], [], []
    for task in a.tasks:
        for level in a.levels:
            r, p, q = run(task, level, chunks, a.group)
            R += r; P += p; Q += q
            pd.DataFrame(R).to_csv(OUT / f"{a.group}_summary.csv", index=False)
    pd.DataFrame(P).to_csv(OUT / f"{a.group}_perclass.csv", index=False)
    pd.DataFrame(Q).to_csv(OUT / f"{a.group}_preds.csv", index=False)
    s = pd.DataFrame(R).pivot_table(index=["task", "level", "model"], columns="scheme",
                                    values="f1_macro")
    s["drop"] = s["random"] - s["grouped"]
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
