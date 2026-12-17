"""
Sensitivity of the NB/LR baselines to the real-token corpus threshold.

The frozen corpus keeps texts with >= label_mapping.CHOSEN_MIN_REAL_TOKENS REAL
normalization tokens at break_t=0.5 (worklog §2). This re-runs the baselines with the
TRAINING threshold at N = 5, 10, 15, 20, 25, scored on a test set that is the same for
every N, so only the training data varies. Two test sets (``--test-set``):

PROVENANCE OF THE PAPER NUMBERS: the tracked results in results/sensitivity/ were
produced against the >= 20 frozen corpus (13,463 texts, oracc-parser 0.1.6), i.e. at
commit f5af050 ("Rebuild corpus with oracc-parser 0.1.6 (>=20 ...)"), when the chosen
threshold was still 20. Those results led to lowering it to 10. Rerunning this script
now uses the >= 10 frozen corpus (its class sets / val / test splits) and the
reference-threshold assertion at N=10, so the numbers will differ; check out
f5af050 to reproduce the paper section exactly.

``frozen25`` (default) — does adding shorter TRAINING texts change anything?
  Test, per task: the frozen TEST texts that also have >= 25 real tokens.
  Training pool at N: texts with >= N real tokens, excluding that task's frozen VAL
  and TEST texts. At N=20 this is exactly the frozen TRAIN split (asserted).

``length-bands`` — how much does performance drop on SHORTER test texts?
  Test, per task: BAND_SIZE texts from each real-token band 5-9, 10-14, 15-19, 20-24,
  25+ (equal-sized bands), sampled within each band stratified on the label in
  proportion to that band's own class distribution (largest-remainder allocation; any
  class with >= 2 texts in a band gets at least one test slot). Drawn from all
  labelled texts except the task's frozen VAL split (so the >= 20 bands also take
  texts from frozen TRAIN — the frozen corpus/splits are NOT modified; this is a
  self-contained experiment). Training pool at N: texts with >= N real tokens,
  excluding frozen VAL and these test texts. Scored overall and per band, with each
  band's majority-class share reported so length effects aren't read off a
  shifting label mix.

Both modes:
  * Fixed label space: each task's class set is the frozen one. Rare-class cutoffs
    are corpus-count dependent, so labels are computed WITHOUT the rare merge and
    texts whose label is not a frozen class are left out of that task.
  * Same vectorizers/models as scripts/analysis/baseline_clf.py.

Outputs (results/sensitivity/rerun_r{CHOSEN}/; the paper copies sit one level up):
  frozen25:      real_tokens_summary.csv, real_tokens_corpus.csv
  length-bands:  length_bands_summary.csv   one row per (N, task, level, model, band)
                 length_bands_corpus.csv    train sizes per N
                 length_bands_test_ids.csv  the shared test set (id, task, band, label)

    PYTHONUTF8=1 python scripts/analysis/sensitivity_real_tokens.py
    PYTHONUTF8=1 python scripts/analysis/sensitivity_real_tokens.py --test-set length-bands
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "corpus"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
import label_mapping as lm  # noqa: E402
import unicode_masked as um  # noqa: E402
from baseline_clf import LEVELS, TASK_LABEL, _vec, run_cell  # noqa: E402

FROZEN = REPO_ROOT / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
# Default output is a subfolder so a rerun never overwrites the tracked paper results
# directly under results/sensitivity/ (see the provenance note above).
OUT_DIR = REPO_ROOT / "results" / "sensitivity" / f"rerun_r{lm.CHOSEN_MIN_REAL_TOKENS}"
BREAK_T = lm.CHOSEN_BREAK_T
DEFAULT_THRESHOLDS = [5, 10, 15, 20, 25]

# length-bands mode
SEED = 42
BAND_SIZE = 250
BAND_EDGES = [5, 10, 15, 20, 25]            # band = [edge_i, edge_{i+1}); last is open
BAND_LABELS = ["5-9", "10-14", "15-19", "20-24", "25+"]


def real_token_counts(break_t: float) -> pd.Series:
    """id -> number of real (present, unbroken) normalization tokens at break_t."""
    census = pd.read_csv(lm.CENSUS_CSV)
    col = f"{lm.LEVEL_TAG['norm']}_cov_{break_t:.1f}"
    return pd.Series((census[col] * census["n_tokens"]).round().astype(int).values,
                     index=census["id"], name="real_tokens")


def length_band(real_tokens: pd.Series) -> pd.Series:
    edges = BAND_EDGES + [np.inf]
    return pd.cut(real_tokens, edges, right=False, labels=BAND_LABELS).astype(str)


def load_wide_corpus(n_min: int) -> pd.DataFrame:
    """Corpus at >= n_min real tokens, labels without rare merges, aligned unicode."""
    print(f"Loading corpus at >= {n_min} real tokens ...")
    corp = lm.add_normalized_labels(lm.load_corpus(BREAK_T, n_min), rare_merge=False)
    uni_cache = um.cache_path(BREAK_T, n_min)
    if not uni_cache.exists():
        print(f"Building aligned unicode for >= {n_min} (one-time) ...")
        um.build_for_corpus(BREAK_T, n_min)
    corp = corp.merge(pd.read_parquet(uni_cache), on="id", how="left")
    corp["unicode_masked"] = corp["unicode_masked"].fillna("")
    corp["real_tokens"] = corp["id"].map(real_token_counts(BREAK_T))
    assert corp["real_tokens"].notna().all(), "corpus ids missing from census"
    corp["band"] = length_band(corp["real_tokens"])
    print(f"  {len(corp):,} texts\n")
    return corp


def check_labels(corp: pd.DataFrame, in_task: pd.DataFrame, label_col: str, task: str):
    """Labels here must agree with the frozen ones wherever the frozen task has them."""
    shared = corp[corp["id"].isin(in_task.index)].set_index("id")[label_col]
    bad = (shared != in_task.loc[shared.index, label_col]).sum()
    assert bad == 0, f"{task}: {bad} labels differ from the frozen corpus"


# ---------------------------------------------------------------------------
# frozen25 mode (aggregate metrics via baseline_clf.run_cell)
# ---------------------------------------------------------------------------

def run_frozen25(corp: pd.DataFrame, frozen: pd.DataFrame, thresholds: list[int]) -> None:
    n_test = max(thresholds)
    fz = frozen.set_index("id")
    summary, corpus_rows = [], []
    for task, label_col in TASK_LABEL.items():
        sc = f"split_{task}"
        in_task = fz[fz[sc] != ""]
        classes = set(in_task[label_col])
        valtest = set(in_task.index[in_task[sc].isin(["val", "test"])])
        test_ids = set(in_task.index[in_task[sc] == "test"]) \
            & set(corp.loc[corp["real_tokens"] >= n_test, "id"])
        check_labels(corp, in_task, label_col, task)

        lab_ok = corp[label_col].isin(classes)
        is_test = corp["id"].isin(test_ids)
        for n in thresholds:
            train = (corp["real_tokens"] >= n) & lab_ok & ~corp["id"].isin(valtest)
            if n == lm.CHOSEN_MIN_REAL_TOKENS:
                frozen_train = set(in_task.index[in_task[sc] == "train"])
                assert set(corp.loc[train, "id"]) == frozen_train, \
                    f"{task}: N=20 training pool != frozen train split"
            d = corp.copy()
            d[sc] = ""
            d.loc[train, sc] = "train"
            d.loc[is_test, sc] = "test"
            corpus_rows.append({
                "N": n, "task": task,
                "corpus_texts": int((corp["real_tokens"] >= n).sum()),
                "n_train": int(train.sum()), "n_test": int(is_test.sum()),
                "train_classes": int(corp.loc[train, label_col].nunique()),
                "smallest_train_class": int(corp.loc[train, label_col].value_counts().min()),
            })
            for level in LEVELS:
                rows, _ = run_cell(task, level, d)
                for r in rows:
                    r["N"] = n
                summary.extend(rows)
                rr = {x["model"]: x for x in rows}
                print(f"N={n:>2} {task:11} {level:16} train={rows[0]['n_train']:>6,} "
                      f"test={rows[0]['n_test']:>5,} | "
                      f"NB acc={rr['nb']['accuracy']:.3f} f1M={rr['nb']['f1_macro']:.3f} | "
                      f"LR acc={rr['lr']['accuracy']:.3f} f1M={rr['lr']['f1_macro']:.3f}",
                      flush=True)
        print()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(summary)
    cols = ["N"] + [c for c in out.columns if c != "N"]
    out[cols].to_csv(OUT_DIR / "real_tokens_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(corpus_rows).to_csv(OUT_DIR / "real_tokens_corpus.csv", index=False,
                                     encoding="utf-8")
    piv = out.pivot_table(index=["task", "level", "model"], columns="N",
                          values="f1_macro").round(3)
    with pd.option_context("display.width", 200):
        print("macro-F1 on the shared test set, by real-token threshold N:\n")
        print(piv.to_string())
    print(f"\nWrote {OUT_DIR / 'real_tokens_summary.csv'} and real_tokens_corpus.csv")


# ---------------------------------------------------------------------------
# length-bands mode
# ---------------------------------------------------------------------------

def _allocate(counts: pd.Series, k: int) -> dict[str, int]:
    """Split k slots over classes proportionally to counts (largest remainder),
    giving every class with >= 2 texts at least one slot, never exceeding counts."""
    k = min(k, int(counts.sum()))
    exact = counts / counts.sum() * k
    alloc = np.floor(exact).astype(int)
    for c in (exact - alloc).sort_values(ascending=False).index[: k - alloc.sum()]:
        alloc[c] += 1
    # guarantee a slot to classes with >= 2 texts, taken from the largest allocations
    for c in counts.index:
        if alloc[c] == 0 and counts[c] >= 2:
            donor = alloc.idxmax()
            alloc[donor] -= 1
            alloc[c] += 1
    return {c: int(min(alloc[c], counts[c])) for c in counts.index if alloc[c] > 0}


def sample_length_test(pool: pd.DataFrame, label_col: str,
                       rng: np.random.Generator) -> pd.DataFrame:
    """BAND_SIZE texts per length band, label-stratified within the band."""
    picks = []
    for band in BAND_LABELS:
        b = pool[pool["band"] == band]
        for cls, k in _allocate(b[label_col].value_counts(), BAND_SIZE).items():
            ids = b.loc[b[label_col] == cls, "id"].to_numpy()
            picks.extend(rng.choice(ids, size=k, replace=False))
    return pool[pool["id"].isin(set(picks))]


def fit_predict(task: str, level: str, train: pd.DataFrame,
                test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Same vectorizers/models as baseline_clf.run_cell, returning test predictions."""
    label_col = TASK_LABEL[task]
    src, transform = LEVELS[level]
    xtr = train[src].fillna("").astype(str).map(transform)
    xte = test[src].fillna("").astype(str).map(transform)
    preds = {}
    for model_tag, tfidf, clf in (("nb", False, MultinomialNB()),
                                  ("lr", True, LogisticRegression(max_iter=5000))):
        vec = _vec(tfidf, level)
        clf.fit(vec.fit_transform(xtr), train[label_col])
        preds[model_tag] = clf.predict(vec.transform(xte))
    return preds


def run_length_bands(corp: pd.DataFrame, frozen: pd.DataFrame,
                     thresholds: list[int]) -> None:
    rng = np.random.default_rng(SEED)
    fz = frozen.set_index("id")
    summary, corpus_rows, test_rows = [], [], []
    for task, label_col in TASK_LABEL.items():
        sc = f"split_{task}"
        in_task = fz[fz[sc] != ""]
        classes = set(in_task[label_col])
        val = set(in_task.index[in_task[sc] == "val"])
        check_labels(corp, in_task, label_col, task)

        pool = corp[corp[label_col].isin(classes) & ~corp["id"].isin(val)]
        test = sample_length_test(pool, label_col, rng)
        test_ids = set(test["id"])
        test_rows.append(test[["id", "band", label_col]]
                         .rename(columns={label_col: "label"}).assign(task=task))
        sizes = test["band"].value_counts().reindex(BAND_LABELS).fillna(0).astype(int)
        print(f"[{task}] test set: {len(test):,} texts  "
              + "  ".join(f"{b}:{n}" for b, n in sizes.items()))

        # band-level majority share (label-mix reference) on the test set itself
        band_maj = {b: float(g[label_col].value_counts(normalize=True).iloc[0])
                    for b, g in test.groupby("band")}
        band_maj["all"] = float(test[label_col].value_counts(normalize=True).iloc[0])

        for n in thresholds:
            tr_mask = ((pool["real_tokens"] >= n) & ~pool["id"].isin(test_ids))
            train = pool[tr_mask]
            assert not (set(train["id"]) & test_ids)
            maj_label = train[label_col].value_counts().idxmax()
            corpus_rows.append({
                "N": n, "task": task, "n_train": len(train), "n_test": len(test),
                "train_classes": int(train[label_col].nunique()),
                "smallest_train_class": int(train[label_col].value_counts().min()),
            })
            for level in LEVELS:
                preds = fit_predict(task, level, train, test)
                for model_tag, pred in preds.items():
                    y = test[label_col].to_numpy()
                    groups = [("all", np.ones(len(test), bool))] + \
                        [(b, (test["band"] == b).to_numpy()) for b in BAND_LABELS]
                    for band, m in groups:
                        if not m.any():
                            continue
                        summary.append({
                            "N": n, "task": task, "level": level, "model": model_tag,
                            "band": band, "n_train": len(train), "n_test": int(m.sum()),
                            "accuracy": accuracy_score(y[m], pred[m]),
                            "f1_macro": f1_score(y[m], pred[m], average="macro",
                                                 zero_division=0),
                            "train_majority_acc": float((y[m] == maj_label).mean()),
                            "band_majority_share": band_maj[band],
                        })
                r = {(x["model"]): x for x in summary[-12:] if x["band"] == "all"}
                print(f"N={n:>2} {task:11} {level:16} train={len(train):>6,} | "
                      f"NB acc={r['nb']['accuracy']:.3f} f1M={r['nb']['f1_macro']:.3f} | "
                      f"LR acc={r['lr']['accuracy']:.3f} f1M={r['lr']['f1_macro']:.3f}",
                      flush=True)
        print()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(summary)
    out.to_csv(OUT_DIR / "length_bands_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(corpus_rows).to_csv(OUT_DIR / "length_bands_corpus.csv", index=False,
                                     encoding="utf-8")
    pd.concat(test_rows)[["task", "id", "band", "label"]].to_csv(
        OUT_DIR / "length_bands_test_ids.csv", index=False, encoding="utf-8")

    with pd.option_context("display.width", 220, "display.max_rows", 500):
        for metric in ("accuracy", "f1_macro"):
            piv = (out[out["band"] == "all"]
                   .pivot_table(index=["task", "level", "model"], columns="N",
                                values=metric).round(3))
            print(f"\n{metric} on the FULL length-banded test set, by training threshold N:\n")
            print(piv.to_string())
        piv = (out[out["band"] != "all"]
               .pivot_table(index=["task", "model", "N"], columns="band",
                            values="accuracy")[BAND_LABELS].round(3))
        print("\naccuracy by test length band (mean over the 4 levels):\n")
        print(piv.to_string())
    print(f"\nWrote {OUT_DIR / 'length_bands_summary.csv'}, length_bands_corpus.csv, "
          f"length_bands_test_ids.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thresholds", type=int, nargs="+", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--test-set", choices=["frozen25", "length-bands"], default="frozen25")
    args = ap.parse_args()
    thresholds = sorted(set(args.thresholds))
    if lm.CHOSEN_MIN_REAL_TOKENS not in thresholds:
        sys.exit(f"Include the chosen threshold {lm.CHOSEN_MIN_REAL_TOKENS} as the reference.")
    if args.test_set == "length-bands" and thresholds[0] > BAND_EDGES[0]:
        sys.exit(f"length-bands needs the corpus down to {BAND_EDGES[0]} real tokens.")

    frozen = pd.read_parquet(FROZEN)
    corp = load_wide_corpus(min(thresholds[0], BAND_EDGES[0])
                            if args.test_set == "length-bands" else thresholds[0])
    if args.test_set == "frozen25":
        run_frozen25(corp, frozen, thresholds)
    else:
        run_length_bands(corp, frozen, thresholds)


if __name__ == "__main__":
    main()
