"""
Does the n-gram baselines' gain on Unicode come from the representation or from the
n-gram granularity?

The main baselines (baseline_clf.py) use word 1-3-grams on transliteration,
lemmatization and normalization, but SIGN 1-3-grams on unsegmented Unicode (each
cuneiform sign is a token; word boundaries are ignored). This script adds, on the same
chunked corpus, frozen splits and text-level aggregation:

  translit_signs   transliteration split into sign readings at '-', '.', '{', '}'
                   (ša₂-pi₂-ir -> ša₂ pi₂ ir; {d}aš-šur -> d aš šur), word boundaries
                   ignored, sign 1-3-grams: the same granularity as the Unicode baseline.
  translit_char    character 2-5-grams within word boundaries (char_wb) on transliteration
  norm_char        character 2-5-grams (char_wb) on normalization

NB on counts and LR on TF-IDF, min_df / max_df as in baseline_clf.py.
Writes results/baselines/granularity/summary.csv (chunk and text units).

    PYTHONUTF8=1 python scripts/extra/baseline_granularity.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))  # baseline_clf
import baseline_clf as B

OUT = B.REPO_ROOT / "results" / "baselines" / "granularity"
SIGN_SPLIT = re.compile(r"[-.{}]+")


def to_signs(s: str) -> str:
    return " ".join(t for tok in s.split() for t in SIGN_SPLIT.split(tok) if t)


VARIANTS = {
    "translit_signs": ("transliteration", to_signs, dict(analyzer="word", token_pattern=B.TOKEN,
                                                         ngram_range=(1, 3))),
    "translit_char": ("transliteration", lambda s: s, dict(analyzer="char_wb", ngram_range=(2, 5))),
    "norm_char": ("normalization", lambda s: s, dict(analyzer="char_wb", ngram_range=(2, 5))),
}


def run(task: str, name: str, df: pd.DataFrame) -> list[dict]:
    label = B.TASK_LABEL[task]
    src, transform, vkw = VARIANTS[name]
    split = f"split_{task}"
    d = df[df[split].isin(["train", "test"])].copy()
    d["text"] = d[src].fillna("").astype(str).map(transform)
    tr, te = d[d[split] == "train"], d[d[split] == "test"]
    rows = []
    for tag, tfidf, clf in (("nb", False, MultinomialNB()),
                            ("lr", True, LogisticRegression(max_iter=5000))):
        t0 = time.time()
        cls = TfidfVectorizer if tfidf else CountVectorizer
        vec = cls(lowercase=False, min_df=B.MIN_DF, max_df=B.MAX_DF, **vkw)
        Xtr = vec.fit_transform(tr["text"])
        clf.fit(Xtr, tr[label])
        Xte = vec.transform(te["text"])
        pred = clf.predict(Xte)
        base = {"task": task, "level": name, "model": tag, "n_features": Xtr.shape[1]}
        rows.append({**base, "unit": "chunk", "n_test": len(te), **B._scores(te[label], pred)})
        proba = pd.DataFrame(clf.predict_proba(Xte), columns=clf.classes_, index=te.index)
        mean = proba.groupby(te["parent_id"]).mean()
        tgold = te.groupby("parent_id")[label].first().loc[mean.index]
        rows.append({**base, "unit": "text", "n_test": len(mean),
                     **B._scores(tgold, mean.idxmax(axis=1))})
        print(f"{task:10} {name:15} {tag}: text macro-F1 {rows[-1]['f1_macro']:.3f} "
              f"({Xtr.shape[1]} features, {time.time() - t0:.0f}s)", flush=True)
    return rows


def main() -> None:
    df = pd.read_parquet(B.CHUNKED)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in B.TASK_LABEL:
        for name in VARIANTS:
            rows += run(task, name, df)
            pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(f"wrote {OUT / 'summary.csv'}")


if __name__ == "__main__":
    sys.exit(main())
