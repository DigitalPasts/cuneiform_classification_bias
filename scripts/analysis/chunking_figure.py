"""
Class distribution per task BEFORE vs AFTER chunking (paper Figure fig:chunking; worklog §2b).

Dumbbell per class: hollow = the class's share of the task's TEXTS (frozen corpus, before
chunking); filled = its share of the task's UNITS after chunking (data/dataset/chunked/).
The line between them is the shift. Log x axis, so small classes (0.1-1%) are readable and
an equal ratio looks equal at any size. The column right of each panel gives the % of the
class's texts that were split. Provenience on the left; genre over period on the right.

Same plain style as the other results figures (fig_style.py).
Reads data/dataset/chunked/chunking_by_label.csv (written by scripts/corpus/chunk_corpus.py).
Output: results/figures/chunking_class_shift.png/.pdf, and the PDF also to docs/figures/.

    PYTHONUTF8=1 python scripts/analysis/chunking_figure.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import fig_style as S

SRC = S.REPO_ROOT / "data" / "dataset" / "chunked" / "chunking_by_label.csv"
BEFORE, AFTER = "#0072B2", "#E69F00"     # validated pair (fig_style palette slots 1-2)
TITLES = {"provenance": "Provenience", "genre": "Genre", "period": "Period"}
TICKS = [0.1, 0.3, 1, 3, 10, 30]
XLIM = (0.07, 60)


def shares(df: pd.DataFrame, task: str) -> pd.DataFrame:
    d = df[df["task"] == task].copy()
    d["before"] = 100 * d["n_texts"] / d["n_texts"].sum()
    d["after"] = 100 * d["n_units_after_chunking"] / d["n_units_after_chunking"].sum()
    return d.sort_values("before", ascending=False).reset_index(drop=True)


def panel(ax, d: pd.DataFrame, task: str, xlabel: bool) -> None:
    y = list(range(len(d)))
    for yi, b, a in zip(y, d["before"], d["after"]):
        ax.plot([b, a], [yi, yi], color="#7f7f7f", linewidth=0.8, zorder=2)
    ax.scatter(d["after"], y, s=16, color=AFTER, edgecolors="black", linewidths=0.4,
               zorder=3)
    ax.scatter(d["before"], y, s=16, facecolors="none", edgecolors=BEFORE,
               linewidths=1.0, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(FixedLocator(TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}%" for t in TICKS])
    ax.set_ylim(len(d) - 0.5, -0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"], fontsize=7)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.grid(axis="y", visible=False)
    if xlabel:
        ax.set_xlabel("Share of the task (log scale)")
    # right-hand column: % of the class's texts that were split
    tr = ax.get_yaxis_transform()
    ax.text(1.03, -0.6, "split", transform=tr, fontsize=6.8, ha="left", va="bottom",
            style="italic")
    for yi, p in zip(y, d["pct_texts_split"]):
        ax.text(1.03, yi, f"{p:.0f}%", transform=tr, fontsize=6.8, ha="left",
                va="center")
    n_t, n_u = int(d["n_texts"].sum()), int(d["n_units_after_chunking"].sum())
    ax.set_title(f"{TITLES[task]}: {n_t:,} texts, {n_u:,} units", pad=10)


def main() -> None:
    S.setup()
    df = pd.read_csv(SRC)
    data = {t: shares(df, t) for t in TITLES}
    n_g, n_p = len(data["genre"]), len(data["period"])
    fig = plt.figure(figsize=(6.8, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[n_g + 2.2, n_p + 2.2], width_ratios=[1, 1],
                          left=0.19, right=0.93, top=0.9, bottom=0.07, wspace=0.95,
                          hspace=0.32)
    panel(fig.add_subplot(gs[:, 0]), data["provenance"], "provenance", True)
    panel(fig.add_subplot(gs[0, 1]), data["genre"], "genre", False)
    panel(fig.add_subplot(gs[1, 1]), data["period"], "period", True)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=4.4, markerfacecolor="none",
               markeredgecolor=BEFORE, markeredgewidth=1.0, label="texts (before chunking)"),
        Line2D([], [], marker="o", linestyle="none", markersize=4.4, markerfacecolor=AFTER,
               markeredgecolor="black", markeredgewidth=0.4, label="units (after chunking)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995),
               handletextpad=0.3, columnspacing=1.5, borderpad=0.4)
    S.save(fig, "chunking_class_shift")


if __name__ == "__main__":
    main()
