"""
Statistics and LaTeX table for the cross-editor test (cross_editor.py must have run).

Reads results/heldout/cross_editor_preds.csv.gz and writes to results/heldout/:
  cross_editor_cell_ci.csv          per cell x task x level x model: gap (seen - unseen
                                    accuracy), 95% bootstrap CI, p, Holm-adjusted p over all tests
  cross_editor_level_contrasts.csv  per row (C, D) x model x task: pooled gap at one level
                                    minus the gap at another, with 95% CI and p
  cross_editor_table.tex            row x task x level gaps for LR and NB (Appendix table)

Bootstrap: texts resampled within cell x side, the same resample at every level (so level
contrasts are paired); each text's correctness is averaged over the repeats it was drawn in.

    PYTHONUTF8=1 python scripts/analysis/cross_editor_stats.py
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

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT = REPO / "results" / "heldout"
LEVELS = ["transliteration", "lemmatization", "normalization", "unseg_unicode"]
TASKS = ["genre", "period", "provenance"]
B, SEED = 10_000, 42
ROW_NAMES = {"A": "Different team", "B": "Same lemm., diff.\\ umbrella",
             "C": "Same lemm., diff.\\ edition", "D": "Same edition, diff.\\ lemm."}


def holm(p) -> np.ndarray:
    p = np.asarray(p)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def p_two(d: np.ndarray) -> float:
    return max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B)


def per_text(preds: pd.DataFrame) -> pd.DataFrame:
    preds = preds.assign(c=(preds.gold == preds.pred).astype(float))
    return preds.groupby(["row", "model", "task", "cell", "side", "id", "level"]).c.mean() \
        .unstack("level")[LEVELS]


def boot_sides(groups, rng) -> tuple[np.ndarray, np.ndarray]:
    """groups: iterable of (side, text x level array). Pooled bootstrap accuracy per side."""
    sums = {"seen": np.zeros((B, 4)), "unseen": np.zeros((B, 4))}
    n = {"seen": 0, "unseen": 0}
    for side, a in groups:
        sums[side] += a[rng.integers(0, len(a), (B, len(a)))].sum(1)
        n[side] += len(a)
    return sums["seen"] / n["seen"], sums["unseen"] / n["unseen"]


def main() -> None:
    t = per_text(pd.read_csv(OUT / "cross_editor_preds.csv.gz"))
    rng = np.random.default_rng(SEED)

    # per cell (rows C and D)
    cells = []
    for (row, m, task, cell), g in t.groupby(level=["row", "model", "task", "cell"]):
        if row not in ("C", "D"):
            continue
        s, u = (g.xs(x, level="side").to_numpy() for x in ("seen", "unseen"))
        bs, bu = boot_sides([("seen", s), ("unseen", u)], rng)
        bg, gap = bs - bu, s.mean(0) - u.mean(0)
        for j, lv in enumerate(LEVELS):
            cells.append(dict(row=row, model=m, task=task, cell=cell, level=lv, acc_seen=s.mean(0)[j],
                              acc_unseen=u.mean(0)[j], gap=gap[j], ci_lo=np.percentile(bg[:, j], 2.5),
                              ci_hi=np.percentile(bg[:, j], 97.5), p=p_two(bg[:, j])))
    cells = pd.DataFrame(cells)
    cells["p_holm"] = holm(cells.p)
    cells.to_csv(OUT / "cross_editor_cell_ci.csv", index=False)
    print(f"cells: {len(cells)} tests, CI excludes 0 in {(cells.p < .05).sum()}, "
          f"Holm-significant {(cells.p_holm < .05).sum()}")

    # pooled level contrasts per row (C, D)
    con = []
    for (row, m, task), g in t.groupby(level=["row", "model", "task"]):
        if row not in ("C", "D"):
            continue
        bs, bu = boot_sides([(side, h.to_numpy()) for (_, side), h
                             in g.groupby(level=["cell", "side"])], rng)
        bg = bs - bu
        for a in range(4):
            for b in range(a + 1, 4):
                d = bg[:, a] - bg[:, b]
                con.append(dict(row=row, model=m, task=task, level_a=LEVELS[a], level_b=LEVELS[b],
                                diff=d.mean(), ci_lo=np.percentile(d, 2.5),
                                ci_hi=np.percentile(d, 97.5), p=p_two(d)))
    con = pd.DataFrame(con)
    con.to_csv(OUT / "cross_editor_level_contrasts.csv", index=False)
    print(con[con.task == "provenance"].round(3).to_string(index=False))

    # LaTeX table from cross_editor_summary.csv (row-level gaps with CIs)
    s = pd.read_csv(OUT / "cross_editor_summary.csv")
    gap_col = "gap" if "gap" in s.columns else "drop"
    n = s.groupby("row")[["n_seen_texts", "n_unseen_texts"]].first()
    lines = [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{4}{c}{Logistic regression} & \multicolumn{4}{c}{Naive Bayes} \\",
             r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
             r"Row (seen / unseen texts) & Task & Tr. & Le. & No. & Uni. & Tr. & Le. & No. & Uni. \\",
             r"\midrule"]
    for row in "ABCD":
        for i, task in enumerate(TASKS):
            head = (f"{row}: {ROW_NAMES[row]} ({n.loc[row, 'n_seen_texts']:,} / "
                    f"{n.loc[row, 'n_unseen_texts']:,})") if i == 0 else ""
            vals = []
            for m in ("lr", "nb"):
                for lv in LEVELS:
                    r = s[(s.row == row) & (s.task == task) & (s.level == lv) & (s.model == m)].iloc[0]
                    k = int(round(100 * r[gap_col]))
                    v = "0" if k == 0 else f"{k:+d}".replace("-", "$-$")
                    vals.append(rf"\textbf{{{v}}}" if (r.ci_lo > 0 or r.ci_hi < 0) else v)
            lines.append(f"{head} & {task.replace('provenance', 'provenience')} & " + " & ".join(vals) + r" \\")
        if row != "D":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "cross_editor_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT / 'cross_editor_table.tex'}")


if __name__ == "__main__":
    main()
