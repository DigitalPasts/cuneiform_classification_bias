"""
NB / Logistic-Regression baselines — how hard is each task at each word level?

A difficulty probe before the transformer grid, on the chosen corpus (break_t=0.5,
>= label_mapping.CHOSEN_MIN_REAL_TOKENS = 10 real norm tokens) with the merged labels from label_mapping.py. Uses the frozen
per-task splits from make_splits.py (data/dataset/splits.csv): train on the task's TRAIN
split, evaluate on its TEST split (val is reserved for the LLMs). The same splits are
reused by the transformer / LLM runs, so numbers are comparable.

Four word levels, all with the SAME tokenization so they differ only in representation:
transliteration (raw, with ATF marks), lemmatization, normalization, and unsegmented
unicode. The unicode level is the mask/X/UNK-ALIGNED rebuild from unicode_masked.py
(oracc-parser's native unicode drops masks and word-level X — see that script), then
split to one-codepoint-per-token with ASCII tags kept whole.

FEATURES (2026-12-14): the baselines read CHARACTER n-grams (FEATURES = "char", the
default): character 2-5-grams within words (scikit-learn char_wb) on transliteration,
lemmatization and normalization; on unseg_unicode, where every sign is one character,
sign 1-3-grams over the unsegmented sign stream (as before). `--features word` gives
the earlier word 1-3-gram baselines described below (results archived in
results/baselines/archive_word_2026-12-14/).

Word vectorizer (kept from the 2023 setup, with the agreed changes):
  * token_pattern = \\S+  (whitespace tokens; keeps 1-char tokens, subscripts, hyphens,
    brackets/{det}/erasure marks intact instead of splitting on them into nonsense)
  * lowercase=False (logogram vs syllabic distinction is meaningful)
  * ngram_range=(1,3) for every level
  * fit on TRAIN only (the 2023 code leaked vocab/IDF across CV folds), sparse matrices
  * NB -> raw COUNTS ; Logistic Regression -> TF-IDF  (per the design decision)
Damage/mask tokens (X / UNK / CN / NUM / RN / ...) are KEPT — breakage/masking is part
of what the paper interrogates, and it is exactly what the transformers will see.

    PYTHONUTF8=1 python scripts/corpus/make_splits.py       # once, freezes data/dataset/splits.csv
    PYTHONUTF8=1 python scripts/corpus/unicode_masked.py     # once, builds the aligned unicode
    PYTHONUTF8=1 python scripts/analysis/baseline_clf.py
    PYTHONUTF8=1 python scripts/analysis/baseline_clf.py --chunked   # worklog §2b

--chunked: train/test on the CHUNKED corpus (data/dataset/chunked/corpus_chunked.parquet:
long texts cut at line boundaries into units that fit the transformers' input limits,
each with its parent's labels + split), the same units the transformer grid uses. Scores
are reported per chunk (unit="chunk") and per text (unit="text": each text's chunk class
probabilities averaged, argmax). Writes results/baselines/chunked/.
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

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "corpus"))
import label_mapping as lm
from unicode_masked import unsegment

SPLITS_CSV = REPO_ROOT / "data" / "dataset" / "splits.csv"
UNI_CACHE = REPO_ROOT / "data" / "flat_cache" / f"unicode_masked_b{lm.CHOSEN_BREAK_T:.1f}.parquet"
OUT_DIR = REPO_ROOT / "results" / "baselines"
CHUNKED = REPO_ROOT / "data" / "dataset" / "chunked" / "corpus_chunked.parquet"

SEED = 42
FEATURES = "char"          # "char" (paper, 2026-12-14) or "word" (earlier baselines)
NGRAM = (1, 3)             # word n-grams, and sign n-grams on unseg_unicode
CHAR_NGRAM = (2, 5)        # character n-grams within words (char_wb)
MIN_DF = 20
MAX_DF = 0.85
TOKEN = r"(?u)\S+"

# task -> normalized label column (splits.csv already fixed the kept classes/rows)
TASK_LABEL = {"genre": "genre_norm", "provenance": "provenance_norm", "period": "period_norm"}

# level name -> (source column, text transform)
LEVELS = {
    "transliteration": ("transliteration", lambda s: s),
    "lemmatization":   ("lemmatization", lambda s: s),
    "normalization":   ("normalization", lambda s: s),
    "unseg_unicode":   ("unicode_masked", unsegment),
}


def _vec(tfidf: bool, level: str, min_df: int = MIN_DF, max_df: float = MAX_DF):
    """The baselines' vectorizer for one level (FEATURES: char or word n-grams)."""
    cls = TfidfVectorizer if tfidf else CountVectorizer
    if FEATURES == "char" and level != "unseg_unicode":
        return cls(lowercase=False, analyzer="char_wb", ngram_range=CHAR_NGRAM,
                   min_df=min_df, max_df=max_df)
    return cls(lowercase=False, token_pattern=TOKEN, ngram_range=NGRAM,
               min_df=min_df, max_df=max_df)


def run_cell(task: str, level: str, df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Train NB (counts) + LR (tf-idf) for one (task, level); return summary rows +
    a per-class table (from the LR model)."""
    label_col = TASK_LABEL[task]
    src, transform = LEVELS[level]
    split_col = f"split_{task}"

    d = df[df[split_col].isin(["train", "test"])].copy()
    d["text"] = d[src].fillna("").astype(str).map(transform)
    tr, te = d[d[split_col] == "train"], d[d[split_col] == "test"]
    Xtr_text, ytr = tr["text"], tr[label_col]
    Xte_text, yte = te["text"], te[label_col]

    classes = sorted(ytr.unique())
    maj_label = ytr.value_counts().idxmax()
    maj_acc = float((yte == maj_label).mean())

    has_parent = "parent_id" in d.columns
    rows, perclass = [], None
    for model_tag, tfidf, clf in (
        ("nb", False, MultinomialNB()),
        ("lr", True, LogisticRegression(max_iter=5000)),
    ):
        vec = _vec(tfidf, level)
        Xtr = vec.fit_transform(Xtr_text)      # fit on TRAIN only
        Xte = vec.transform(Xte_text)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)

        base = {"task": task, "level": level, "model": model_tag,
                "n_train": len(tr), "n_classes": len(classes),
                "n_features": Xtr.shape[1]}
        rows.append({**base, "unit": "chunk" if has_parent else "text", "n_test": len(te),
                     "majority_acc": maj_acc, **_scores(yte, pred)})
        if has_parent:   # text level: mean chunk probabilities per parent text
            proba = pd.DataFrame(clf.predict_proba(Xte), columns=clf.classes_,
                                 index=te.index)
            mean = proba.groupby(te["parent_id"]).mean()
            tgold = te.groupby("parent_id")[label_col].first().loc[mean.index]
            tpred = mean.idxmax(axis=1)
            rows.append({**base, "unit": "text", "n_test": len(mean),
                         "majority_acc": float((tgold == maj_label).mean()),
                         **_scores(tgold, tpred)})
        if model_tag == "lr":
            p, r, f, s = precision_recall_fscore_support(
                yte, pred, labels=classes, average=None, zero_division=0)
            perclass = pd.DataFrame(
                {"precision": p, "recall": r, "f1": f, "support": s}, index=classes)
    return rows, perclass


def _scores(gold, pred) -> dict:
    return {"accuracy": accuracy_score(gold, pred),
            "f1_macro": f1_score(gold, pred, average="macro", zero_division=0),
            "f1_weighted": f1_score(gold, pred, average="weighted", zero_division=0)}


def load_unchunked() -> pd.DataFrame:
    if not SPLITS_CSV.exists():
        sys.exit(f"{SPLITS_CSV} missing — run scripts/corpus/make_splits.py first.")
    if not UNI_CACHE.exists():
        sys.exit(f"{UNI_CACHE} missing — run scripts/corpus/unicode_masked.py first.")
    print("Loading corpus + labels + splits + aligned unicode ...")
    corp = lm.add_normalized_labels(lm.load_corpus())
    splits = pd.read_csv(SPLITS_CSV, dtype=str, keep_default_na=False)
    uni = pd.read_parquet(UNI_CACHE)
    df = corp.merge(splits, on="id", how="left").merge(uni, on="id", how="left")
    df["unicode_masked"] = df["unicode_masked"].fillna("")
    print(f"  {len(df):,} texts\n")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunked", action="store_true",
                    help="use the chunked corpus (chunk- and text-level scores)")
    ap.add_argument("--features", choices=["char", "word"], default=FEATURES)
    ap.add_argument("--corpus", type=Path, default=CHUNKED,
                    help="chunked corpus to use (e.g. an archived pre-relabel copy)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output root")
    args = ap.parse_args()
    globals()["FEATURES"] = args.features
    out_dir = args.out / "chunked" if args.chunked else args.out
    print(f"Features: {args.features} n-grams; corpus {args.corpus}; out {out_dir}")
    if args.chunked:
        if not args.corpus.exists():
            sys.exit(f"{args.corpus} missing — run scripts/corpus/chunk_corpus.py first.")
        df = pd.read_parquet(args.corpus)
        print(f"Chunked corpus: {len(df):,} units from {df['parent_id'].nunique():,} texts\n")
    else:
        df = load_unchunked()

    (out_dir / "perclass").mkdir(parents=True, exist_ok=True)
    summary = []
    for task in TASK_LABEL:
        for level in LEVELS:
            rows, perclass = run_cell(task, level, df)
            summary.extend(rows)
            perclass.to_csv(out_dir / "perclass" / f"lr_{task}_{level}.csv",
                            encoding="utf-8")
            for unit in dict.fromkeys(x["unit"] for x in rows):
                r = {x["model"]: x for x in rows if x["unit"] == unit}
                print(f"{task:11} {level:16} {unit:5} cls={r['nb']['n_classes']:>2} "
                      f"maj={r['nb']['majority_acc']:.3f} | "
                      f"NB acc={r['nb']['accuracy']:.3f} f1M={r['nb']['f1_macro']:.3f} | "
                      f"LR acc={r['lr']['accuracy']:.3f} f1M={r['lr']['f1_macro']:.3f}")
        print()

    out = pd.DataFrame(summary)
    out.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")
    print(f"Wrote {out_dir / 'summary.csv'}  and per-class tables in {out_dir / 'perclass'}")


if __name__ == "__main__":
    main()
