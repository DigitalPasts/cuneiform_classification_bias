"""
Quick Naive-Bayes / Logistic-Regression baselines — how hard is each task?

Runs on the chosen corpus (break_t=0.5, >=20 real norm tokens) at the NORMALIZATION
level, for the three targets (genre / provenance / period), using the merged labels
from label_mapping.py. This is a difficulty probe before the transformer grid — if a
task is near-trivial or near-impossible for these, we rethink (e.g. bump real tokens).

Features: whitespace tokens of the normalization string (unigrams). Note the input
still contains `X` (over-broken) / `UNK` tokens — an honest baseline; the breakage
signal is part of what the paper interrogates.

Non-target buckets are dropped per task: genre -> drop blank/Uncertain/UNMAPPED;
provenance -> drop Other/Uncertain; period -> drop blank/Uncertain/Unknown. Classes
with < MIN_CLASS texts are dropped so the stratified split and macro-F1 are meaningful.

    PYTHONUTF8=1 python scripts/baseline_clf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_mapping as lm

MIN_CLASS = 15
TEST_SIZE = 0.2
SEED = 42
TEXT_COL = "normalization"

TASKS = {
    "genre":      ("genre_norm", {"", "(blank)", "Uncertain"}),
    "provenance": ("provenance_norm", {"Other", "Uncertain"}),
    "period":     ("period_norm", {"", "(blank)", "Uncertain", "Unknown"}),
}


def run_task(name: str, df: pd.DataFrame, label_col: str, drop: set[str]) -> dict:
    d = df[[TEXT_COL, label_col]].copy()
    d[label_col] = d[label_col].fillna("").astype(str).str.strip()
    d = d[~d[label_col].isin(drop)]
    d = d[~d[label_col].str.startswith(lm.GENRE_UNMAPPED)]        # stray unmapped genre
    d = d[d[TEXT_COL].fillna("").astype(str).str.strip() != ""]   # need text
    vc = d[label_col].value_counts()
    keep = vc[vc >= MIN_CLASS].index
    d = d[d[label_col].isin(keep)]

    X, y = d[TEXT_COL].astype(str), d[label_col]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

    tok = r"(?u)\S+"  # keep whitespace-delimited cuneiform tokens as features
    nb = Pipeline([("v", CountVectorizer(token_pattern=tok, min_df=2)),
                   ("c", MultinomialNB())]).fit(Xtr, ytr)
    lr = Pipeline([("v", TfidfVectorizer(token_pattern=tok, min_df=2)),
                   ("c", LogisticRegression(max_iter=2000, n_jobs=-1))]).fit(Xtr, ytr)

    maj = yte.value_counts(normalize=True).iloc[0]  # predict-majority accuracy
    res = {"task": name, "n_texts": len(d), "n_classes": len(keep),
           "majority_acc": maj}
    for tag, model in (("nb", nb), ("lr", lr)):
        pred = model.predict(Xte)
        res[f"{tag}_acc"] = accuracy_score(yte, pred)
        res[f"{tag}_f1"] = f1_score(yte, pred, average="macro")
    return res


def main() -> None:
    print("Loading corpus (break_t=0.5, >=20 real norm tokens) + labels ...")
    corp = lm.load_corpus()
    corp = lm.add_normalized_labels(corp)
    print(f"  {len(corp):,} texts\n")

    rows = [run_task(n, corp, col, drop) for n, (col, drop) in TASKS.items()]
    out = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    out.to_csv("results/baseline_results.csv", index=False, encoding="utf-8")

    print(f"{'task':11} {'texts':>7} {'cls':>4} {'majority':>9} "
          f"{'NB acc':>7} {'NB f1':>7} {'LR acc':>7} {'LR f1':>7}")
    print("-" * 68)
    for r in rows:
        print(f"{r['task']:11} {r['n_texts']:>7,} {r['n_classes']:>4} "
              f"{r['majority_acc']:>9.3f} {r['nb_acc']:>7.3f} {r['nb_f1']:>7.3f} "
              f"{r['lr_acc']:>7.3f} {r['lr_f1']:>7.3f}")
    print("\n(acc = accuracy on 20% test split; f1 = macro-F1; majority = predict "
          "most-frequent class)\nWrote results/baseline_results.csv")


if __name__ == "__main__":
    main()
