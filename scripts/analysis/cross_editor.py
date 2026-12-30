"""
Cross-editor test for the n-gram baselines (reviewer request, 2026-12-25): with genre,
period and provenience held fixed, is a text classified worse when its editorial group
was not seen in training?

Rows (each a set of cells; a cell = one genre x period x provenience combination, plus
the value held fixed):
  A  different team:                         vary team_broad (results/projects/team_map.csv)
  B  same lemmatizer, different umbrella:    fix lemmatizer, vary umbrella project
  C  same lemmatizer, different edition:     fix lemmatizer, vary the print edition
  D  same edition, different lemmatizer:     fix edition, vary lemmatizer
Lemmatizer and edition come from the ORACC credits (results/projects/text_editors.csv,
scripts/analysis/editor_credits.py). Editions were checked by hand (2026-12-25): SAA 21's two
spellings are merged, RINAP editions are its sub-projects (credits do not name the volume;
rinap5p1 -> rinap5).

Cell rule: groups with >= MIN_GROUP texts; >= 2 such groups; the largest is the SEEN group,
the others together the UNSEEN side, which needs >= MIN_TEST texts (sampled down to CAP).
Excluded by hand:
  - A, Royal Inscription / Middle Assyrian / Assur: 10 of TCMA's 22 texts are 'Royal
    document' (archival) in ORACC, mapped to Royal Inscription by label_mapping.py;
  - C, lemmatizer Newton+Novotny+Tushingham: SAAB 5 and 9 (parts 1 and 2 of one article
    series by the same authors) are in one ORACC sub-project; the only cell whose editions
    do not differ in sub-project. Volumes of one series (SAA, RIMA, RINAP) count as
    different editions.

Protocol per row and repeat: UNSEEN = the unseen side of every cell; SEEN = a random sample
of the seen group in the same cell, as large as UNSEEN (at most half the group, so the group
stays in training). Both are removed from training. NB (counts) and LR (tf-idf) with
baseline_clf.py's vectorizers are trained on the task's TRAIN split (chunked corpus, all
classes) minus those texts; texts are predicted from their mean chunk probabilities.
Reported: per-text accuracy on UNSEEN minus accuracy on SEEN (the drop), pooled over the
cells of a row, with a 95% bootstrap CI (texts resampled within cell x side; each text's
correctness averaged over the repeats it was drawn in).

    PYTHONUTF8=1 python scripts/analysis/cross_editor.py

Writes results/heldout/cross_editor_{cells,preds,summary,percell}.csv.
"""
from __future__ import annotations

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
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_clf as B

REPO = B.REPO_ROOT
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
EDITORS = REPO / "results" / "projects" / "text_editors.csv"
TEAM_MAP = REPO / "results" / "projects" / "team_map.csv"
OUT = REPO / "results" / "heldout"

MIN_GROUP, MIN_TEST, CAP = 10, 20, 100
REPEATS, SEED, N_BOOT = 5, 42, 2000
N_JOBS = 12
KEY = ["genre_norm", "period_norm", "provenance_norm"]
TASKS = list(B.TASK_LABEL)
LEVELS = list(B.LEVELS)

ROWS = {  # row -> (fixed column or None, varied column, needs credits)
    "A": (None, "team", False),
    "B": ("lemmatizer", "umbrella", True),
    "C": ("lemmatizer", "edition", True),
    "D": ("edition", "lemmatizer", True),
}
ROW_NAMES = {"A": "different team", "B": "same lemmatizer, different umbrella",
             "C": "same lemmatizer, different edition", "D": "same edition, different lemmatizer"}
EXCLUDE = [("A", ("Royal Inscription", "Middle Assyrian", "Assur"), None),
           ("C", None, "Newton+Novotny+Tushingham")]


def edition(r) -> str | float:
    if r.umbrella == "rinap":
        return r.project.replace("rinap-rinap5p1", "rinap-rinap5")
    if not isinstance(r.source, str):
        return np.nan
    return r.source.replace("Ashurbanipal", "Assurbanipal").strip()


def load_texts() -> pd.DataFrame:
    f = pd.read_parquet(FROZEN, columns=["id", "project", "umbrella"] + KEY
                        + [f"split_{t}" for t in TASKS])
    f = f[(f[[f"split_{t}" for t in TASKS]] != "").all(axis=1)]
    e = pd.read_csv(EDITORS, usecols=["id", "source", "lemmatizer"])
    d = f.merge(e, on="id", how="left")
    d["team"] = d.umbrella.map(pd.read_csv(TEAM_MAP).set_index("umbrella").team_broad)
    d["edition"] = d.apply(edition, axis=1)
    return d


def excluded(row: str, combo: tuple, fixed_val) -> bool:
    return any(r == row and (c is None or c == combo) and (v is None or v == fixed_val)
               for r, c, v in EXCLUDE)


def find_cells(d: pd.DataFrame) -> pd.DataFrame:
    cells = []
    for row, (fixed, vary, credits) in ROWS.items():
        x = d.dropna(subset=[vary] + ([fixed] if fixed else []))
        by = KEY + ([fixed] if fixed else [])
        for k, s in x.groupby(by):
            combo, fixed_val = tuple(k[:3]), (k[3] if fixed else None)
            n = s[vary].value_counts()
            n = n[n >= MIN_GROUP]
            if len(n) < 2 or n.iloc[1:].sum() < MIN_TEST or excluded(row, combo, fixed_val):
                continue
            seen = s[s[vary] == n.index[0]]
            unseen = s[s[vary].isin(n.index[1:])]
            cells.append(dict(row=row, cell=f"{row}{len([c for c in cells if c['row'] == row]) + 1}",
                              genre=combo[0], period=combo[1], provenance=combo[2],
                              fixed=fixed_val, seen_group=n.index[0],
                              unseen_groups=" | ".join(f"{g} ({c})" for g, c in n.iloc[1:].items()),
                              n_seen=len(seen), n_unseen=len(unseen),
                              seen_ids=list(seen.id), unseen_ids=list(unseen.id)))
    return pd.DataFrame(cells)


def draw(cells: pd.DataFrame, row: str, rep: int) -> pd.DataFrame:
    """Held-out texts of one row and repeat: id, cell, side."""
    rng = np.random.default_rng(SEED + rep)
    out = []
    for c in cells[cells.row == row].itertuples():
        u = list(c.unseen_ids)
        if len(u) > CAP:
            u = list(rng.choice(u, CAP, replace=False))
        k = min(len(u), len(c.seen_ids) // 2)
        s = list(rng.choice(c.seen_ids, k, replace=False))
        out += [(i, c.cell, "unseen") for i in u] + [(i, c.cell, "seen") for i in s]
    return pd.DataFrame(out, columns=["id", "cell", "side"])


def run_job(row: str, rep: int, task: str, level: str, held: pd.DataFrame) -> pd.DataFrame:
    ch = pd.read_parquet(B.CHUNKED)
    label, split = B.TASK_LABEL[task], f"split_{task}"
    src, transform = B.LEVELS[level]
    ch["text"] = ch[src].fillna("").astype(str).map(transform)
    out_ids = set(held.id)
    tr = ch[(ch[split] == "train") & ~ch.parent_id.isin(out_ids)]
    te = ch[ch.parent_id.isin(out_ids)]
    gold = te.groupby("parent_id")[label].first()
    res = []
    for model, tfidf, clf in (("nb", False, MultinomialNB()),
                              ("lr", True, LogisticRegression(max_iter=5000))):
        vec = B._vec(tfidf, level)
        clf.fit(vec.fit_transform(tr["text"]), tr[label])
        proba = pd.DataFrame(clf.predict_proba(vec.transform(te["text"])),
                             columns=clf.classes_, index=te.index)
        pred = proba.groupby(te["parent_id"]).mean().idxmax(axis=1)
        p = held.assign(row=row, rep=rep, task=task, level=level, model=model,
                        gold=held.id.map(gold), pred=held.id.map(pred))
        res.append(p)
    return pd.concat(res)


def boot_drop(p: pd.DataFrame, rng) -> tuple[float, float, float, float, float, int, int]:
    """Pooled accuracy on seen / unseen texts and the drop with a 95% CI."""
    t = p.groupby(["cell", "side", "id"]).correct.mean().reset_index()
    acc = t.groupby("side").correct.mean()
    strata = [g.correct.to_numpy() for _, g in t.groupby(["cell", "side"])]
    sides = [s for (_, s), _ in t.groupby(["cell", "side"])]
    drops = np.empty(N_BOOT)
    for b in range(N_BOOT):
        sm = {"seen": [0.0, 0], "unseen": [0.0, 0]}
        for arr, side in zip(strata, sides):
            r = arr[rng.integers(0, len(arr), len(arr))]
            sm[side][0] += r.sum()
            sm[side][1] += len(r)
        drops[b] = sm["seen"][0] / sm["seen"][1] - sm["unseen"][0] / sm["unseen"][1]
    n = t.side.value_counts()
    return (acc["seen"], acc["unseen"], acc["seen"] - acc["unseen"],
            *np.percentile(drops, [2.5, 97.5]), int(n["seen"]), int(n["unseen"]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_texts()
    cells = find_cells(d)
    print(f"{len(d):,} texts with all three labels; cells per row: "
          + ", ".join(f"{r} {n}" for r, n in cells.row.value_counts().sort_index().items()))
    print(cells.drop(columns=["seen_ids", "unseen_ids"]).to_string(index=False), "\n")
    cells.drop(columns=["seen_ids", "unseen_ids"]).to_csv(OUT / "cross_editor_cells.csv", index=False)

    jobs = [(row, rep, task, level, draw(cells, row, rep))
            for row in ROWS for rep in range(REPEATS) for task in TASKS for level in LEVELS]
    t0 = time.time()
    print(f"{len(jobs)} jobs (x NB + LR) on {N_JOBS} workers ...", flush=True)
    preds = pd.concat(Parallel(n_jobs=N_JOBS, verbose=5)(delayed(run_job)(*j) for j in jobs))
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    preds["correct"] = (preds.gold == preds.pred).astype(float)
    preds.to_csv(OUT / "cross_editor_preds.csv.gz", index=False)

    rng = np.random.default_rng(SEED)
    rows, percell = [], []
    for (row, task, level, model), p in preds.groupby(["row", "task", "level", "model"]):
        s, u, drop, lo, hi, ns, nu = boot_drop(p, rng)
        rows.append(dict(row=row, name=ROW_NAMES[row], task=task, level=level, model=model,
                         acc_seen=s, acc_unseen=u, gap=drop, ci_lo=lo, ci_hi=hi,
                         n_seen_texts=ns, n_unseen_texts=nu))
        a = p.groupby(["cell", "side"]).correct.mean().unstack()
        for cell, r in a.iterrows():
            percell.append(dict(row=row, cell=cell, task=task, level=level, model=model,
                                acc_seen=r.get("seen"), acc_unseen=r.get("unseen")))
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "cross_editor_summary.csv", index=False)
    pd.DataFrame(percell).to_csv(OUT / "cross_editor_percell.csv", index=False)

    pd.set_option("display.width", 200)
    for model in ("lr", "nb"):
        v = summ[summ.model == model].assign(
            cell=lambda x: x.apply(lambda r: f"{r.gap:+.3f} [{r.ci_lo:+.2f},{r.ci_hi:+.2f}]", axis=1))
        print(f"\nDrop in accuracy, seen - unseen group ({model.upper()}):")
        print(v.pivot_table(index=["row", "task"], columns="level", values="cell",
                            aggfunc="first")[LEVELS].to_string())
    print(f"\nWrote {OUT}/cross_editor_*.csv")


if __name__ == "__main__":
    main()
