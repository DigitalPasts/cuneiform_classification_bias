"""
Class sizes per task (paper Figure fig:classes).

Texts per class for genre, provenience, and period (all texts with a split for the task:
train + val + test), sorted by size, on a log scale. Classes with under 5% of the task's
texts ("small classes", the same set as on the test split alone) are drawn in a second
colour; the dashed line marks 5%. Panel widths are proportional to the number of classes.

Reads data/dataset/chunked/corpus_chunked.parquet (one row per chunk; deduplicated by text).
Output: results/figures/class_sizes.png/.pdf, and the PDF also to docs/figures/.

    PYTHONUTF8=1 python scripts/analysis/class_figure.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import fig_style as S

CHUNKED = S.REPO_ROOT / "data" / "dataset" / "chunked" / "corpus_chunked.parquet"
SMALL = 0.05
C_LARGE, C_SMALL = "#0072B2", "#E69F00"


def counts() -> dict[str, pd.Series]:
    cols = ["parent_id"] + [f"{t}_norm" for t, _ in S.TASKS] + [f"split_{t}" for t, _ in S.TASKS]
    d = pd.read_parquet(CHUNKED, columns=cols).drop_duplicates("parent_id")
    out = {}
    for task, _ in S.TASKS:
        s = d[d[f"split_{task}"].isin(["train", "val", "test"])]
        out[task] = s[f"{task}_norm"].value_counts()
    return out


def main() -> None:
    S.setup()
    c = counts()
    widths = [len(c[t]) + 2 for t, _ in S.TASKS]
    fig, axes = plt.subplots(1, len(S.TASKS), figsize=(6.8, 2.6), sharey=True,
                             gridspec_kw={"width_ratios": widths})
    for ax, (task, title) in zip(axes, S.TASKS):
        v = c[task]
        thr = SMALL * v.sum()
        small = v < thr
        ax.bar(range(len(v)), v.values, width=0.75, bottom=0,
               color=[C_SMALL if s else C_LARGE for s in small], zorder=2)
        ax.axhline(thr, color="black", linestyle="--", linewidth=0.7, zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(15, 9000)
        ax.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000, 2000, 5000]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-0.7, len(v) - 0.3)
        ax.set_xticks(range(len(v)))
        ax.set_xticklabels(v.index, rotation=90, fontsize=6.3)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title}: {int(small.sum())} of {len(v)} classes small", fontsize=8)
    axes[0].set_ylabel("Texts (log scale)")
    fig.legend(handles=[Patch(color=C_LARGE, label=r"$\geq$5% of the task's texts"),
                        Patch(color=C_SMALL, label="<5% (small)"),
                        plt.Line2D([], [], color="black", linestyle="--", linewidth=0.7,
                                   label="5% threshold")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), handlelength=1.4,
               columnspacing=1.2, borderpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    S.save(fig, "class_sizes")


if __name__ == "__main__":
    main()
