"""
Editor swap (design 1): how much does it help a classifier to have seen a text's editor,
when the text's content is represented in training by other editors?

Editorial units (--unit): editor (lemmatizer from the catalogue credits; sub-project when a
text has no credits), umbrella, or team (team_broad). Content cell = genre x period x
provenience (editor_credits.load_texts).

For one task (all texts with a split for it; val/test pooled with train, no tuning):
1. Units go to K folds, largest first, each to the least-loaded fold that holds none of the
   units it shares a cell with (>= MIN_COVER texts each), so that matched editors are
   held out separately.
2. For fold k, the texts of its units (E) are split into two halves within (unit, cell).
   One half is the test set; the other (H) is the editor's own training data. Then the
   halves swap, so every text of E is tested once.
3. Two training sets with the same number of texts per task label:
     OUT = all texts outside E;
     IN  = OUT - R + H', where R is a random set of OUT texts matched one-to-one to H':
           an H text whose cell occurs in OUT is matched within that cell (and dropped from
           H' once the cell's OUT texts are used up); an H text whose cell is absent from
           OUT (or that has no valid cell) is matched by task label.
   So IN and OUT have the same number of texts of every cell present in OUT and of every
   label; they differ only in whether H' (the editor's own texts) or R (other editors'
   texts of the same cell, or label) is in training. `h_cell` records the dose: how many
   of the editor's own texts of the test text's cell IN contains.
4. Same models and features as the baselines (NB on counts, LR on TF-IDF, character
   n-grams; chunked corpus, text prediction = mean chunk probability).

delta = accuracy(IN) - accuracy(OUT) on the same test texts. Test texts are split by
coverage: `covered` if OUT has >= MIN_COVER texts of the test text's cell (its content is
represented by other editors), else `uncovered`. On covered texts, delta measures the
benefit of having seen the editor; on uncovered ones it also includes content.
95% CIs: bootstrap over units (texts of a unit are resampled together).

    PYTHONUTF8=1 python scripts/extra/editor_swap.py --unit editor
    PYTHONUTF8=1 python scripts/extra/editor_swap.py --summarize   # after all runs

Writes results/editors/swap_preds_{unit}.csv(.gz), swap_matching_{unit}.csv and (with
--summarize) swap_summary.csv and swap.pdf/png.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))  # baseline_clf
import baseline_clf as B
import editor_credits as E

REPO = B.REPO_ROOT
OUT_DIR = REPO / "results" / "editors"
UNITS = {"editor": "editor_unit", "umbrella": "umbrella", "team": "team_broad"}
K = 5
SEED = 42
MIN_COVER = 5
N_BOOT = 1000


def assign_folds(t: pd.DataFrame, unit: str) -> dict[str, int]:
    sizes = t[unit].value_counts()
    cu = t[t.cell != ""].groupby(["cell", unit]).size()
    cu = cu[cu >= MIN_COVER].reset_index()
    nbrs: dict[str, set] = defaultdict(set)
    for _, g in cu.groupby("cell"):
        for a, b in itertools.combinations(g[unit], 2):
            nbrs[a].add(b)
            nbrs[b].add(a)
    fold, load = {}, [0] * K
    for u in sizes.index:
        bad = {fold[v] for v in nbrs[u] if v in fold}
        cand = [k for k in range(K) if k not in bad] or list(range(K))
        k = min(cand, key=lambda k: (load[k], k))
        fold[u] = k
        load[k] += sizes[u]
    return fold


def halves(e: pd.DataFrame, unit: str, rng: np.random.Generator) -> pd.Series:
    """0/1 per text, alternating within (unit, cell-or-label) after shuffling."""
    h = pd.Series(0, index=e.index)
    key = e.cell.where(e.cell != "", "label:" + e.label)
    start = 0
    for _, idx in e.groupby([e[unit], key]).groups.items():
        idx = rng.permutation(np.asarray(idx))
        h[idx] = (np.arange(len(idx)) + start) % 2
        start = 1 - start if len(idx) % 2 else start  # balance odd strata
    return h


def match(h: pd.DataFrame, out: pd.DataFrame, rng: np.random.Generator):
    """R: one OUT text per H text, same cell if possible, else same label."""
    by_cell = {c: deque(rng.permutation(g.index.to_numpy()))
               for c, g in out[out.cell != ""].groupby("cell")}
    by_label = {l: deque(rng.permutation(g.index.to_numpy())) for l, g in out.groupby("label")}
    used, r_idx, h_keep, how = set(), [], [], []

    def pop(q):
        while q:
            i = q.popleft()
            if i not in used:
                return i
        return None

    for i in rng.permutation(h.index.to_numpy()):
        c, l = h.at[i, "cell"], h.at[i, "label"]
        if c and c in by_cell:
            j, kind = pop(by_cell[c]), "cell"
            if j is None:
                how.append("dropped_cell")
                continue
        else:
            j, kind = (pop(by_label[l]) if l in by_label else None), "label"
            if j is None:
                how.append("dropped_label")
                continue
        used.add(j)
        r_idx.append(j)
        h_keep.append(i)
        how.append(kind)
    return r_idx, h_keep, pd.Series(how).value_counts().to_dict()


def fit_predict(train_ids, test_ids, chunks_by_parent, level, label_of):
    src, transform = B.LEVELS[level]
    tr = pd.concat([chunks_by_parent[i] for i in train_ids])
    te = pd.concat([chunks_by_parent[i] for i in test_ids])
    xtr = tr[src].fillna("").astype(str).map(transform)
    xte = te[src].fillna("").astype(str).map(transform)
    vec = B._vec(False, level)
    Ctr = vec.fit_transform(xtr)
    Cte = vec.transform(xte)
    tf = TfidfTransformer().fit(Ctr)
    ytr = tr.parent_id.map(label_of).to_numpy()
    res = {}
    for m, clf, A, Bm in (("nb", MultinomialNB(), Ctr, Cte),
                          ("lr", LogisticRegression(max_iter=5000), tf.transform(Ctr), tf.transform(Cte))):
        clf.fit(A, ytr)
        p = pd.DataFrame(clf.predict_proba(Bm), columns=clf.classes_).groupby(te.parent_id.to_numpy()).mean()
        p = p.loc[list(test_ids)]
        gold = pd.Series(list(test_ids), index=list(test_ids)).map(label_of)
        pg = [p.at[i, g] if g in p.columns else 0.0 for i, g in gold.items()]
        res[m] = pd.DataFrame({"pred": p.idxmax(axis=1), "p_gold": pg}, index=p.index)
    return res


def run(task: str, level: str, unit_kind: str, t: pd.DataFrame, chunks_by_parent) -> tuple[list, list]:
    unit = UNITS[unit_kind]
    lab = B.TASK_LABEL[task]
    d = t[t[f"split_{task}"] != ""].copy()
    d["label"] = d[lab]
    d = d.set_index("id")
    label_of = d.label
    fold = d[unit].map(assign_folds(d.reset_index(), unit))
    rng = np.random.default_rng(SEED)
    preds, matching = [], []
    for k in range(K):
        e = d[fold == k]
        out = d[fold != k]
        cell_n_out = out[out.cell != ""].groupby("cell").size()
        hv = halves(e, unit, rng)
        for hh in (0, 1):
            test = e[hv == hh]
            h = e[hv != hh]
            r_idx, h_keep, how = match(h, out, rng)
            train_out = out.index.to_numpy()
            train_in = np.concatenate([out.index.difference(pd.Index(r_idx)).to_numpy(), np.array(h_keep)])
            matching.append({"task": task, "level": level, "unit_kind": unit_kind, "fold": k, "half": hh,
                             "n_units": e[unit].nunique(), "n_test": len(test), "n_h": len(h),
                             "matched_cell": how.get("cell", 0), "matched_label": how.get("label", 0),
                             "dropped_cell": how.get("dropped_cell", 0),
                             "dropped_label": how.get("dropped_label", 0), "n_train": len(train_out)})
            r_in = fit_predict(train_in, test.index, chunks_by_parent, level, label_of)
            r_out = fit_predict(train_out, test.index, chunks_by_parent, level, label_of)
            seen = set(out.label)
            cov = test.cell.map(cell_n_out).fillna(0).astype(int)
            hk = h.loc[h_keep]
            dose = test.cell.map(hk[hk.cell != ""].groupby("cell").size()).fillna(0).astype(int)
            for m in ("nb", "lr"):
                preds.append(pd.DataFrame({
                    "task": task, "level": level, "unit_kind": unit_kind, "model": m, "fold": k,
                    "half": hh, "id": test.index, "unit": test[unit].to_numpy(),
                    "cell": test.cell.to_numpy(), "label": test.label.to_numpy(),
                    "cell_n_out": cov.to_numpy(), "h_cell": dose.to_numpy(),
                    "label_seen": test.label.isin(seen).to_numpy(),
                    "pred_in": r_in[m].pred.to_numpy(), "pred_out": r_out[m].pred.to_numpy(),
                    "p_in": r_in[m].p_gold.to_numpy(), "p_out": r_out[m].p_gold.to_numpy()}))
    return preds, matching


def boot_ci(df: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    g = df.assign(d=(df.pred_in == df.label).astype(int) - (df.pred_out == df.label).astype(int)) \
        .groupby("unit").d.agg(["sum", "size"])
    s, n = g["sum"].to_numpy(), g["size"].to_numpy()
    if len(g) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def summarize() -> None:
    frames = [pd.read_csv(f, keep_default_na=False) for f in sorted(OUT_DIR.glob("swap_preds_*.csv.gz"))]
    p = pd.concat(frames)
    p = p[p.label_seen.astype(str).str.lower() == "true"]
    p["covered"] = (p.cell != "") & (p.cell_n_out >= MIN_COVER)
    rng = np.random.default_rng(SEED)
    rows = []
    for key, g in p.groupby(["unit_kind", "task", "level", "model"]):
        for subset, s in (("all", g), ("covered", g[g.covered]), ("uncovered", g[~g.covered])):
            if s.empty:
                continue
            ai, ao = (s.pred_in == s.label).mean(), (s.pred_out == s.label).mean()
            labs = sorted(s.label.unique())
            lo, hi = boot_ci(s, rng)
            rows.append(dict(zip(["unit_kind", "task", "level", "model"], key), subset=subset,
                             n_texts=len(s), n_units=s.unit.nunique(), acc_in=ai, acc_out=ao,
                             delta_acc=ai - ao, ci_lo=lo, ci_hi=hi,
                             f1_in=f1_score(s.label, s.pred_in, labels=labs, average="macro", zero_division=0),
                             f1_out=f1_score(s.label, s.pred_out, labels=labs, average="macro", zero_division=0),
                             p_in=s.p_in.mean(), p_out=s.p_out.mean()))
    out = pd.DataFrame(rows)
    out["delta_f1"] = out.f1_in - out.f1_out
    out.to_csv(OUT_DIR / "swap_summary.csv", index=False)
    print(out[(out.model == "lr")].round(3).to_string(index=False))
    figure(out)


def figure(s: pd.DataFrame) -> None:
    import fig_style as S
    S.setup()
    plt = S.plt
    kinds = [k for k in UNITS if k in set(s.unit_kind)]
    tasks = [t for t, _ in S.TASKS]
    levels = [l for l, _ in S.LEVELS]
    fig, axes = plt.subplots(len(kinds), 3, figsize=(7.2, 1.9 * len(kinds)), sharey=True, squeeze=False)
    for i, kd in enumerate(kinds):
        for j, task in enumerate(tasks):
            ax = axes[i, j]
            for off, (subset, mk) in zip((-0.12, 0.12), (("covered", "o"), ("uncovered", "s"))):
                r = s[(s.unit_kind == kd) & (s.task == task) & (s.model == "lr") & (s.subset == subset)] \
                    .set_index("level").reindex(levels)
                x = np.arange(len(levels)) + off
                ax.errorbar(x, r.delta_acc, yerr=[r.delta_acc - r.ci_lo, r.ci_hi - r.delta_acc], fmt=mk,
                            ms=4, mfc="black" if subset == "covered" else "white", color="black", lw=0.8,
                            capsize=1.5, label=f"{subset} content")
            ax.axhline(0, color="0.5", lw=0.6)
            ax.set_xticks(range(len(levels)), [dict(S.LEVELS)[l] for l in levels], rotation=40, ha="right")
            if i == 0:
                ax.set_title(dict(S.TASKS)[task])
            if j == 0:
                ax.set_ylabel(f"{kd}: acc(IN) − acc(OUT)")
    axes[0, 0].legend(fontsize=6.3, loc="upper left")
    fig.suptitle("Gain from having seen the editor (LR, same test texts, same training size per label)", fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"swap.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=list(UNITS), default="editor")
    ap.add_argument("--tasks", nargs="*", default=list(B.TASK_LABEL))
    ap.add_argument("--levels", nargs="*", default=list(B.LEVELS))
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="keep the task x level slices already saved for this unit, run the rest "
                         "(each slice reseeds its RNG, so results equal an uninterrupted run)")
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        summarize()
        return
    t = E.load_texts()
    chunks = pd.read_parquet(B.CHUNKED)
    chunks_by_parent = {i: g for i, g in chunks.groupby("parent_id")}
    P, M, done = [], [], set()
    fp, fm = OUT_DIR / f"swap_preds_{a.unit}.csv.gz", OUT_DIR / f"swap_matching_{a.unit}.csv"
    if a.resume and fp.exists() and fm.exists():
        old = pd.read_csv(fp, keep_default_na=False)
        old["label_seen"] = old.label_seen.astype(str).str.lower() == "true"
        P = [old]
        M = pd.read_csv(fm).to_dict("records")
        done = set(zip(old.task, old.level))
        print(f"resuming: {len(done)} task x level slices already saved", flush=True)
    for task in a.tasks:
        for level in a.levels:
            if (task, level) in done:
                continue
            t0 = time.time()
            p, m = run(task, level, a.unit, t, chunks_by_parent)
            P += p
            M += m
            q = pd.concat(p)
            q = q[q.label_seen]
            cov = (q.cell != "") & (q.cell_n_out >= MIN_COVER)
            msg = []
            for mdl in ("nb", "lr"):
                for name, sel in (("cov", cov), ("unc", ~cov)):
                    s = q[sel & (q.model == mdl)]
                    msg.append(f"{mdl}-{name} {(s.pred_in == s.label).mean() - (s.pred_out == s.label).mean():+.3f}")
            print(f"{a.unit:8} {task:10} {level:15} n={len(q) // 2:5} covered={cov.mean():.2f}  "
                  + "  ".join(msg) + f"  ({time.time() - t0:.0f}s)", flush=True)
            pd.concat(P).to_csv(OUT_DIR / f"swap_preds_{a.unit}.csv.gz", index=False)
            pd.DataFrame(M).to_csv(OUT_DIR / f"swap_matching_{a.unit}.csv", index=False)


if __name__ == "__main__":
    main()
