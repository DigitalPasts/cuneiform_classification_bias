"""
Class distribution per task BEFORE vs AFTER chunking (paper figure; worklog §2b).

Dumbbell per class: hollow blue = the class's share of the task's TEXTS (frozen corpus,
before chunking); filled orange = its share of the task's UNITS after chunking
(data/dataset/chunked/). The line between them is the shift. The x axis is
logarithmic so small classes (0.1-1%) are readable and an equal ratio looks equal at
any size. The right-hand column gives the % of the class's texts that were split.

Layout (double column, ACL): provenience on the left (29 classes); genre over period
on the right. Reads only data/dataset/chunked/chunking_by_label.csv (written by
scripts/corpus/chunk_corpus.py).

Output: results/figures/chunking_class_shift.png (+ .pdf for LaTeX).

    PYTHONUTF8=1 python scripts/analysis/chunking_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
SRC = REPO_ROOT / "data" / "dataset" / "chunked" / "chunking_by_label.csv"
OUT_DIR = REPO_ROOT / "results" / "figures"

# --- palette (dataviz reference, light surface; matches label_figure.py) ---
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BEFORE = "#2a78d6"   # categorical slot 1 (blue)   - hollow marker
AFTER = "#eb6834"    # categorical slot 2 (orange) - filled marker
# (validated with the dataviz validator, light mode: CVD ΔE 24.7, normal 33.6)

TITLES = {"provenance": "Provenience", "genre": "Genre", "period": "Period"}
TICKS = [0.1, 0.3, 1, 3, 10, 30]
XLIM = (0.06, 60)

FIG_W = 6.6          # in, ACL double column
SIDE = 0.06          # outer margin
LAB_W = 1.12         # y-label gutter
SPLIT_W = 0.36       # right-hand "% split" column
COLGAP = 0.16
ROW = 0.158          # in per class row
TITLE = 0.44         # panel title + subtitle
XLAB = 0.24          # x tick labels
PANELGAP = 0.22      # between genre and period
TOP = 0.50           # suptitle + legend
BOT = 0.30           # x-axis caption


def shares(df: pd.DataFrame, task: str) -> pd.DataFrame:
    d = df[df["task"] == task].copy()
    d["before"] = 100 * d["n_texts"] / d["n_texts"].sum()
    d["after"] = 100 * d["n_units_after_chunking"] / d["n_units_after_chunking"].sum()
    return d.sort_values("before", ascending=False).reset_index(drop=True)


def panel(ax: plt.Axes, d: pd.DataFrame, task: str) -> None:
    y = range(len(d))
    for yi, (b, a) in zip(y, zip(d["before"], d["after"])):
        ax.plot([b, a], [yi, yi], color=MUTED, linewidth=0.9, zorder=2,
                solid_capstyle="round")
    ax.scatter(d["after"], list(y), s=20, color=AFTER, edgecolors=SURFACE,
               linewidths=0.6, zorder=3)
    ax.scatter(d["before"], list(y), s=20, facecolors="none", edgecolors=BEFORE,
               linewidths=1.1, zorder=4)

    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(FixedLocator(TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}%" for t in TICKS])
    ax.set_ylim(len(d) - 0.5, -0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(d["label"], fontsize=6.8, color=INK2)
    ax.tick_params(axis="x", labelsize=6.5, colors=MUTED, length=2, pad=1)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_facecolor(SURFACE)

    # right-hand column: % of the class's texts that were split
    tr = ax.get_yaxis_transform()
    ax.annotate("split", xy=(1.03, 1), xycoords="axes fraction", xytext=(0, 1),
                textcoords="offset points", fontsize=6.3, color=MUTED,
                ha="left", va="bottom")
    for yi, p in zip(y, d["pct_texts_split"]):
        ax.text(1.03, yi, f"{p:.0f}%", transform=tr, fontsize=6.3, color=INK2,
                ha="left", va="center")

    n_t, n_u = int(d["n_texts"].sum()), int(d["n_units_after_chunking"].sum())
    ax.set_title(f"{TITLES[task]}  ({len(d)} classes)", fontsize=8.2, color=INK,
                 loc="left", pad=19)
    ax.annotate(f"{n_t:,} texts → {n_u:,} units", xy=(0, 1),
                xycoords="axes fraction", xytext=(0, 9), textcoords="offset points",
                fontsize=6.8, color=INK2, ha="left", va="bottom")


def main() -> None:
    df = pd.read_csv(SRC)
    data = {t: shares(df, t) for t in TITLES}

    left_h = len(data["provenance"]) * ROW
    right_h = (len(data["genre"]) + len(data["period"])) * ROW + TITLE + XLAB + PANELGAP
    body = max(left_h, right_h)
    fig_h = TOP + TITLE + body + XLAB + BOT
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fig.patch.set_facecolor(SURFACE)

    plot_w = (FIG_W - 2 * SIDE - 2 * LAB_W - 2 * SPLIT_W - COLGAP) / 2
    x0 = [SIDE + LAB_W, SIDE + LAB_W + plot_w + SPLIT_W + COLGAP + LAB_W]

    def add(col: int, top_in: float, n_rows: int) -> plt.Axes:
        h = n_rows * ROW
        return fig.add_axes([x0[col] / FIG_W, 1 - (top_in + h) / fig_h,
                             plot_w / FIG_W, h / fig_h])

    top = TOP + TITLE
    panel(add(0, top, len(data["provenance"])), data["provenance"], "provenance")
    panel(add(1, top, len(data["genre"])), data["genre"], "genre")
    top2 = top + len(data["genre"]) * ROW + XLAB + PANELGAP + TITLE
    panel(add(1, top2, len(data["period"])), data["period"], "period")

    fig.text(SIDE / FIG_W, 1 - 0.16 / fig_h,
             "Class shares before and after chunking long texts",
             fontsize=10.5, color=INK, ha="left", va="center")
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=4.6,
               markerfacecolor="none", markeredgecolor=BEFORE, markeredgewidth=1.1,
               label="share of the task's texts (before)"),
        Line2D([], [], marker="o", linestyle="none", markersize=4.8,
               markerfacecolor=AFTER, markeredgecolor=SURFACE, markeredgewidth=0.6,
               label="share of the task's units (after chunking)"),
    ]
    fig.legend(handles=handles, loc="center left", ncol=2, frameon=False,
               bbox_to_anchor=(SIDE / FIG_W - 0.008, 1 - 0.36 / fig_h),
               fontsize=7, labelcolor=INK2, handletextpad=0.3, columnspacing=1.6)
    pct = {t: 100 * d["n_split_texts"].sum() / d["n_texts"].sum() for t, d in data.items()}
    lo, hi = f"{min(pct.values()):.0f}", f"{max(pct.values()):.0f}"
    overall = f"{lo}%" if lo == hi else f"{lo}–{hi}%"
    fig.text(SIDE / FIG_W, 0.20 / fig_h,
             "x axis: % of the task's texts / units, log scale.  split: % of the class's "
             "texts cut into chunks (≤100 normalization words, at line breaks).",
             fontsize=6.3, color=MUTED, ha="left", va="center")
    fig.text(SIDE / FIG_W, 0.08 / fig_h,
             f"Overall, {overall} of each task's texts were split. Chunks inherit "
             "their text's label and train/val/test split.",
             fontsize=6.3, color=MUTED, ha="left", va="center")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "chunking_class_shift.png"
    fig.savefig(out, dpi=300, facecolor=SURFACE)
    fig.savefig(out.with_suffix(".pdf"), facecolor=SURFACE)
    print(f"Wrote {out} (+ .pdf)")


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass
    main()
