"""
Double-column 2x2 label-distribution figure for the paper (ACL style).

Plots the four classification targets on the CURRENT chosen corpus, using the
NORMALIZED labels (post recovery/merge in ``label_mapping.py``) — i.e. the classes
the experiments actually see, with the up-to-date counts. Unlike
``build_dataset.py`` (which plots the RAW oracc metadata for threshold
exploration), this uses the merged labels and the used-vs-excluded colour coding.

Panels (grid): project (umbrella) · Provenience / genre · period. Each shows the
top-N task classes (blue), a light-blue ``(+N more)`` fold of any further task
classes, then the excluded buckets in grey (always last). Bars are one thickness
throughout; each grid row is as tall as its taller panel.

Output: ``results/figures/label_figure_{tag}.png`` (and ``.pdf`` for LaTeX).

    PYTHONUTF8=1 python scripts/analysis/label_figure.py
    PYTHONUTF8=1 python scripts/analysis/label_figure.py -b 0.5 -r 10 --top-n 12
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "corpus"))
import label_mapping as lm

OUT_DIR = REPO_ROOT / "results" / "figures"

# Panels: (column, title). Project rolls up to umbrella; the others are the merged
# label columns from label_mapping.add_normalized_labels.
# Panels: (column, title, blank-label, not-used labels, combined-grey-label).
# The blank-label renames the empty class per panel ("No Genre" etc.). The
# not-used set = the buckets EXCLUDED from that classification task (drop-sets,
# pulled from label_mapping so they can't drift); these render grey and are always
# sorted to the end. The empty/blank class is always not-used. When a combined-grey
# label is given, all grey buckets EXCEPT the merged-rare "Other" are collapsed into
# one grey bar with that label (genre/period have several tiny excluded buckets;
# "Other" stays separate, matching Provenience). Project (umbrella) is the leakage
# variable, not a task target, so it has no excluded buckets.
RARE_LABELS = {lm.PROVENANCE_RARE_LABEL, lm.PERIOD_RARE_LABEL}  # {"Other"} — kept separate
PANELS = [
    ("umbrella", "Project (umbrella)", "No Project", set(), None),
    ("provenance_norm", "Provenience", "No Provenience", set(lm.PROVENANCE_NON_CITY), None),
    ("genre_norm", "Genre", "No Genre", {lm.UNCERTAIN_LABEL}, "No / Uncertain Genre"),
    ("period_norm", "Period", "No Period", set(lm.PERIOD_NON_TARGET), "No / Uncertain Period"),
]

# --- palette (dataviz reference, light surface) — matches build_dataset.py ---
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = "#2a78d6"   # task class, shown individually (blue)
FOLD = "#9dc0ec"     # smaller TASK classes aggregated for space (light blue) — still used
UNUSED = "#c3c2b7"   # excluded from the task: no-label / uncertain / merged-rare (grey)

# Double-column (full text width) ACL figure is ~6.3–6.6 in wide.
FIG_W = 6.6


def _bars(values: pd.Series, blank_label: str, not_used: set[str], top_n: int,
          combined_grey: str | None = None) -> tuple[list[tuple[str, int, str]], int]:
    """Ordered (label, height, color) bars for one panel + the distinct-class count.

    Order: task classes (blue, top_n by count) -> a light-blue fold of any further
    task classes ("+N more", still used) -> the not-used buckets (grey), always
    last. The empty class is renamed to `blank_label` and treated as not-used. If
    `combined_grey` is given, all grey buckets except the merged-rare "Other" are
    collapsed into one grey bar with that label.
    """
    v = values.fillna("").astype(str).str.strip().replace("", blank_label)
    counts = v.value_counts()                       # sorted desc
    n_distinct = counts.size
    grey_labels = {blank_label} | set(not_used)
    task = counts[~counts.index.isin(grey_labels)]
    grey = counts[counts.index.isin(grey_labels)]

    bars = [(lbl, int(h), SERIES) for lbl, h in task.head(top_n).items()]
    folded = task.iloc[top_n:]
    if len(folded):
        bars.append((f"(+{len(folded)} more)", int(folded.sum()), FOLD))

    grey_items = [(lbl, int(h)) for lbl, h in grey.items()]
    if combined_grey is not None:
        merge = [(l, h) for l, h in grey_items if l not in RARE_LABELS]
        rest = [(l, h) for l, h in grey_items if l in RARE_LABELS]
        if merge:
            grey_items = sorted([(combined_grey, sum(h for _, h in merge))] + rest,
                                key=lambda t: -t[1])
    bars += [(lbl, h, UNUSED) for lbl, h in grey_items]
    return bars, n_distinct


def _panel(ax: plt.Axes, values: pd.Series, title: str, blank_label: str,
           not_used: set[str], top_n: int, combined_grey: str | None,
           n_slots: int | None = None) -> None:
    bars, n_distinct = _bars(values, blank_label, not_used, top_n, combined_grey)
    labels = [b[0] for b in bars]
    heights = [b[1] for b in bars]
    colors = [b[2] for b in bars]
    y = range(len(labels))
    ax.barh(y, heights, color=colors, height=0.74, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=7, color=INK2)
    # Fix the y-scale to n_slots so bars are the same thickness across a grid row
    # (shorter panels get empty space below their last bar; x-axes stay aligned).
    ax.set_ylim((n_slots if n_slots else len(labels)) - 0.5, -0.5)

    pad = max(heights) * 0.01 if heights else 0
    for yi, h in zip(y, heights):
        ax.text(h + pad, yi, f"{h:,}", va="center", ha="left",
                fontsize=6.5, color=INK2, zorder=4)

    ax.set_title(f"{title}  ({n_distinct} classes)", fontsize=9, color=INK,
                 loc="left", pad=4)
    ax.set_xlim(0, max(heights) * 1.22 if heights else 1)
    ax.tick_params(axis="x", labelsize=6.5, colors=MUTED, length=2, pad=1)
    ax.tick_params(axis="y", length=0, pad=1)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_facecolor(SURFACE)


def make_figure(corp: pd.DataFrame, tag: str, top_n: int) -> Path:
    corp = corp.copy()
    corp["umbrella"] = corp["project"].astype(str).str.split("-").str[0]

    n_bars = [len(_bars(corp[col], blank, nu, top_n, cg)[0])
              for col, _, blank, nu, cg in PANELS]

    # 2x2 grid, laid out in absolute inches so bars are the same thickness in every
    # panel and titles/x-axes line up. Row height = the taller of its two panels;
    # the shorter panel is padded with empty slots (see _panel n_slots).
    ROWS = [(0, 1), (2, 3)]                       # PANEL indices per grid row
    row_max = [max(n_bars[a], n_bars[b]) for a, b in ROWS]
    BAR = 0.165      # in per bar
    TITLE = 0.26     # in for a panel title
    XLAB = 0.20      # in for x tick labels below a row
    ROWGAP = 0.42    # in between rows
    SUPT = 0.42      # in for the suptitle
    NOTE = 0.34      # in for the colour-key note at the bottom
    BOT = 0.07       # in bottom margin
    SIDE = 0.06      # in outer L/R margin
    LAB_W = 1.20     # in y-label gutter per column
    COLGAP = 0.32    # in between the two columns

    plot_w = (FIG_W - 2 * SIDE - 2 * LAB_W - COLGAP) / 2
    col_x0 = [SIDE + LAB_W, SIDE + LAB_W + plot_w + COLGAP + LAB_W]  # axes-left, inches

    fig_h = (SUPT + NOTE + BOT + sum(row_max) * BAR
             + len(ROWS) * (TITLE + XLAB) + (len(ROWS) - 1) * ROWGAP)
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fig.patch.set_facecolor(SURFACE)

    cursor = SUPT  # inches consumed from the top
    for r, (a, b) in enumerate(ROWS):
        cursor += TITLE
        h = row_max[r] * BAR
        bottom_frac = (fig_h - (cursor + h)) / fig_h
        for c, idx in enumerate((a, b)):
            col, title, blank, nu, cg = PANELS[idx]
            ax = fig.add_axes([col_x0[c] / FIG_W, bottom_frac,
                               plot_w / FIG_W, h / fig_h])
            _panel(ax, corp[col], title, blank, nu, top_n, cg, n_slots=row_max[r])
        cursor += h + XLAB + ROWGAP

    fig.suptitle(f"Label distributions — {len(corp):,} texts",
                 x=SIDE / FIG_W, ha="left", y=1 - (0.13 / fig_h),
                 fontsize=11, color=INK)

    # colour key (one row, bottom): blue = task class, light blue = smaller task
    # classes aggregated, grey = excluded from the task (no label / uncertain /
    # merged-rare). Widths are figure-fraction estimates for the ~7 pt text.
    key = [("task class", SERIES), ("smaller task classes (aggregated)", FOLD),
           ("excluded from task", UNUSED)]
    sw_w, sw_h = 0.10 / FIG_W, 0.09 / fig_h       # swatch ~square in inches
    char_w, item_gap = 0.052 / FIG_W, 0.14 / FIG_W
    ykey = (BOT + 0.10) / fig_h
    x = SIDE / FIG_W
    for text, colour in key:
        fig.patches.append(plt.Rectangle((x, ykey - sw_h / 2), sw_w, sw_h,
                                         transform=fig.transFigure, facecolor=colour,
                                         edgecolor="none", clip_on=False))
        fig.text(x + sw_w + 0.006, ykey, text, transform=fig.transFigure,
                 fontsize=7, color=INK2, va="center")
        x += sw_w + 0.006 + char_w * len(text) + item_gap

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"label_figure_{tag}.png"
    fig.savefig(png, dpi=300, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(png.with_suffix(".pdf"), facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--break-t", type=float, default=lm.CHOSEN_BREAK_T)
    ap.add_argument("-r", "--min-real-tokens", type=int, default=lm.CHOSEN_MIN_REAL_TOKENS)
    ap.add_argument("--top-n", type=int, default=12,
                    help="classes shown per panel before folding into Other")
    args = ap.parse_args()

    corp = lm.add_normalized_labels(lm.load_corpus(args.break_t, args.min_real_tokens))
    tag = f"b{args.break_t:.1f}_r{args.min_real_tokens}_norm"
    png = make_figure(corp, tag, args.top_n)
    print(f"Wrote {png}")
    print(f"Wrote {png.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
