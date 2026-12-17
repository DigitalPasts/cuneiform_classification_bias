"""
Genre learning-rate sweep (paper Figure fig:lr).

The sweep that selects every model's learning rate: genre, seed 42, three rates per model
(ByT5 an order of magnitude higher). Top row: validation macro-F1 per chunk, the selection
criterion; bottom row: test macro-F1 per text of the same runs. One panel per word level;
the selected rate is the highest point in the top row. Points below the y range (ByT5 at 1e-3) are drawn on the
bottom edge with their value.

Reads the archived results/models/archive/grid_e10_p3_labels_2026-12-12/runs.csv.
Output: results/figures/lr_sweep_genre.png/.pdf, and the PDF also to docs/figures/.

    PYTHONUTF8=1 python scripts/analysis/lr_figure.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

import fig_style as S

# The genre sweep that selected every LR ran before the 2026-12-13 relabel; its runs were
# archived when genre/provenance were retrained at the frozen LRs (worklog §12).
RUNS = (S.REPO_ROOT / "results" / "models" / "archive" / "grid_e10_p3_labels_2026-12-12"
        / "runs.csv")
ROWS = [("val_f1_macro", "Val. macro-F1\n(per chunk)"),
        ("test_text_f1_macro", "Test macro-F1\n(per text)")]
YLIM = (0.60, 0.885)
XTICKS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
XLABELS = ["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"]


def main() -> None:
    S.setup()
    r = pd.read_csv(RUNS)
    g = r[(r["task"] == "genre") & (r["seed"] == 42)]

    fig, axes = plt.subplots(len(ROWS), len(S.LEVELS), figsize=(6.8, 3.3),
                             sharex=True, sharey=True)
    for i, (col, ylab) in enumerate(ROWS):
        for j, (lv, _) in enumerate(S.LEVELS):
            ax = axes[i, j]
            for key, _, colr, _, _ in S.TRANSFORMERS:
                d = g[(g["model"] == key) & (g["level"] == lv)].sort_values("lr")
                x, y = d["lr"].to_numpy(), d[col].to_numpy()
                yc = y.clip(min=YLIM[0])
                ax.plot(x, yc, color=colr, linewidth=1.0, zorder=2)
                ax.scatter(x, yc, **S.marker_kw(key, 18))
                for xi, yi in zip(x, y):
                    if yi < YLIM[0]:
                        ax.annotate(f"{yi:.2f}", (xi, YLIM[0]), xytext=(0, 4),
                                    textcoords="offset points", ha="center", va="bottom",
                                    fontsize=6.5)
            ax.set_xscale("log")
            ax.set_xlim(7e-6, 1.5e-3)
            ax.set_ylim(*YLIM)
            ax.xaxis.set_major_locator(FixedLocator(XTICKS))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels(XLABELS)
            if i == 0:
                ax.set_title(S.LEVEL_NAMES[lv])
            if i == len(ROWS) - 1:
                ax.set_xlabel("Learning rate")
        axes[i, 0].set_ylabel(ylab)
    handles = S.legend_handles([m[0] for m in S.TRANSFORMERS])
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.02), handletextpad=0.2, columnspacing=1.1,
               borderpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.5, w_pad=0.5)
    S.save(fig, "lr_sweep_genre")


if __name__ == "__main__":
    main()
