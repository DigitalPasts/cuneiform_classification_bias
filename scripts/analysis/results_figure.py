"""
Test scores of every model per task and word level (paper Figure fig:results).

Macro-F1, one panel per task; word levels on the x axis; within
each level every model has a fixed slot (baselines left, then the five transformers).
Transformers: mean over the 3 seeds at the selected LR, with a bar from the lowest to the
highest seed; NB / LR: one deterministic run (hollow markers).

Reads results/results_all.csv (written by scripts/analysis/results_table.py).
Output: results/figures/results_<unit>.png/.pdf, and the PDF also to docs/figures/.

    PYTHONUTF8=1 python scripts/analysis/results_figure.py              # per text
    PYTHONUTF8=1 python scripts/analysis/results_figure.py --unit chunk
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

import fig_style as S

SRC = S.REPO_ROOT / "results" / "results_all.csv"
UNIT_LABEL = {"text": "per text", "chunk": "per chunk"}
SLOT = 0.11          # x offset between models within a level


def panel(ax, d: pd.DataFrame, metric: str) -> None:
    n = len(S.MODELS)
    for i, (key, _, col, _, _) in enumerate(S.MODELS):
        off = (i - (n - 1) / 2) * SLOT
        sub = d[d["model"] == key].set_index("level")
        for j, (lv, _) in enumerate(S.LEVELS):
            if lv not in sub.index:
                continue
            r = sub.loc[lv]
            x = j + off
            lo, hi = r.get(f"{metric}_min"), r.get(f"{metric}_max")
            if pd.notna(lo) and pd.notna(hi):
                ax.plot([x, x], [lo, hi], color=col, linewidth=1.0, zorder=2,
                        solid_capstyle="butt")
            ax.scatter([x], [r[metric]], **S.marker_kw(key, 20))
    for j in range(1, len(S.LEVELS)):
        ax.axvline(j - 0.5, color="#bdbdbd", linewidth=0.5, linestyle="-", zorder=1)
    ax.set_xlim(-0.5, len(S.LEVELS) - 0.5)
    ax.set_xticks(range(len(S.LEVELS)))
    ax.set_xticklabels([lab for _, lab in S.LEVELS])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=list(UNIT_LABEL), default="text")
    args = ap.parse_args()

    S.setup()
    df = pd.read_csv(SRC)
    df = df[df["unit"] == args.unit]
    metrics = ["f1_macro"]
    fig, axes = plt.subplots(len(metrics), len(S.TASKS), figsize=(6.8, 2.35), sharex=True,
                             squeeze=False)
    for r, metric in enumerate(metrics):
        for c, (task, title) in enumerate(S.TASKS):
            ax = axes[r, c]
            panel(ax, df[df["task"] == task], metric)
            if r == 0:
                ax.set_title(title)
        axes[r, 0].set_ylabel(f"{S.METRIC_LABEL[metric]} ({UNIT_LABEL[args.unit]})")
    fig.legend(handles=S.legend_handles([m[0] for m in S.MODELS]), loc="upper center",
               ncol=len(S.MODELS), bbox_to_anchor=(0.5, 1.04), handletextpad=0.2,
               columnspacing=1.1, borderpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.6, w_pad=0.8)
    S.save(fig, f"results_{args.unit}")


if __name__ == "__main__":
    main()
