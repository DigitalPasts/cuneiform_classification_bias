"""
Test macro-F1 against training cost (paper Figure fig:cost).

One panel per task, one point per transformer:
  x: GPU energy of one training run (kWh, NVML counter) at the selected learning rate,
     first averaged over the 3 seeds of each word level; marker = mean over the four
     levels, horizontal bar = the lowest to the highest level.
  y: test macro-F1 per text; marker = mean over the four levels, vertical bar = the
     lowest to the highest level.
Dashed line: the logistic-regression baseline (CPU, energy not measured), mean over levels.

Reads results/models/runs.csv, results/models/selected_lr.csv, results/results_all.csv.
Output: results/figures/cost_text.png/.pdf, and the PDF also to docs/figures/.

    PYTHONUTF8=1 python scripts/analysis/cost_figure.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import fig_style as S
import unicode_init as U  # Unicode subword runs: readings init (see unicode_init.py)

RUNS = S.REPO_ROOT / "results" / "models" / "runs.csv"
SEL = S.REPO_ROOT / "results" / "models" / "selected_lr.csv"
RES = S.REPO_ROOT / "results" / "results_all.csv"
METRIC = "f1_macro"
XTICKS = [0.03, 0.1, 0.3, 1.0]


def energy_per_level() -> pd.DataFrame:
    """Mean kWh of one training run at the selected LR, per model, task, and level."""
    r = U.swap_runs(pd.read_csv(RUNS), keep_sweep=True)
    sel = pd.read_csv(SEL)[["model", "task", "level", "selected_lr"]]
    # selected_lr.csv lists the genre-selected rate for every task (reused across tasks)
    m = r.merge(sel, on=["model", "task", "level"])
    m = m[m["lr"] == m["selected_lr"]]
    return (m.groupby(["model", "task", "level"])["gpu_energy_wh"].mean() / 1000
            ).rename("kwh").reset_index()


def main() -> None:
    S.setup()
    e = energy_per_level()
    res = pd.read_csv(RES)
    res = res[res["unit"] == "text"]
    fig, axes = plt.subplots(1, len(S.TASKS), figsize=(6.8, 2.35))
    for j, (task, title) in enumerate(S.TASKS):
        ax = axes[j]
        t = res[res["task"] == task]
        ax.axhline(t[t["model"] == "lr"][METRIC].mean(), color="black", linestyle="--",
                   linewidth=0.8, zorder=1)
        for key, _, colr, _, _ in S.TRANSFORMERS:
            v = t[t["model"] == key][METRIC]
            x = e[(e["model"] == key) & (e["task"] == task)]["kwh"]
            xm, ym = x.mean(), v.mean()
            ax.plot([xm, xm], [v.min(), v.max()], color=colr, linewidth=1.0, zorder=2,
                    solid_capstyle="butt")
            ax.plot([x.min(), x.max()], [ym, ym], color=colr, linewidth=1.0, zorder=2,
                    solid_capstyle="butt")
            ax.scatter([xm], [ym], **S.marker_kw(key, 24))
        ax.set_xscale("log")
        ax.set_xlim(0.022, 1.3)
        ax.xaxis.set_major_locator(FixedLocator(XTICKS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{v:g}" for v in XTICKS])
        ax.set_title(title)
        ax.set_xlabel("GPU energy per training run (kWh)")
    axes[0].set_ylabel(f"{S.METRIC_LABEL[METRIC]} (per text)")
    handles = S.legend_handles([m[0] for m in S.TRANSFORMERS])
    handles.append(Line2D([], [], color="black", linestyle="--", linewidth=0.8, label="LR"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.04), handletextpad=0.3, columnspacing=1.1,
               borderpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    S.save(fig, "cost_text")


if __name__ == "__main__":
    main()
