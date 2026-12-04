"""
Test scores of every model per task and word level (paper figure; worklog §9.4).

One panel per task; word levels on the x axis; within each level, every model has a
fixed slot (baselines left, then the five transformers). Transformers: mean over the 3
seeds at the selected LR, whiskers ±1 sd; NB / LR: one deterministic run (hollow grey
markers). Identity is carried by slot + marker shape + colour, never colour alone.

Reads results/results_all.csv (written by scripts/analysis/results_table.py).
Output: results/figures/results_<metric>_<unit>.png/.pdf, and the PDF also to
docs/figures/ for LaTeX.

    PYTHONUTF8=1 python scripts/analysis/results_figure.py                  # accuracy, per text
    PYTHONUTF8=1 python scripts/analysis/results_figure.py --metric f1_macro --unit chunk
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
SRC = REPO_ROOT / "results" / "results_all.csv"
OUT_DIRS = [REPO_ROOT / "results" / "figures", REPO_ROOT / "docs" / "figures"]

# --- palette (dataviz reference, light surface; matches chunking_figure.py) ---
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
# categorical slots 1-5 in fixed order (validated light: worst adjacent CVD ΔE 11.8,
# normal 20.5; contrast WARN on 4 hues -> relieved by marker shape + slot + Table)
MODELS = [  # key, label, colour, marker, filled
    ("nb",        "NB",        MUTED,     "s", False),
    ("lr",        "LR",        INK2,      "o", False),
    ("mmbert",    "mmBERT",    "#257de0", "o", True),
    ("camelbert", "CAMeLBERT", "#f47230", "s", True),
    ("mdeberta",  "mDeBERTa",  "#00b894", "D", True),
    ("canine",    "CANINE",    "#f2a600", "^", True),
    ("byt5",      "ByT5",      "#ee7fac", "p", True),
]
LEVELS = [("transliteration", "Translit."), ("lemmatization", "Lemma."),
          ("normalization", "Normal."), ("unseg_unicode", "Unicode")]
TASKS = [("genre", "Genre (11)"), ("provenance", "Provenience (28)"), ("period", "Period (9)")]
METRIC_LABEL = {"accuracy": "Accuracy", "f1_macro": "Macro-F1"}
UNIT_LABEL = {"text": "per text", "chunk": "per chunk"}

FIG_W, FIG_H = 6.6, 2.55     # in, ACL double column
SLOT = 0.105                 # x offset between models within a level


def panel(ax: plt.Axes, d: pd.DataFrame, metric: str, title: str) -> None:
    n = len(MODELS)
    for i, (key, _, col, mk, filled) in enumerate(MODELS):
        off = (i - (n - 1) / 2) * SLOT
        sub = d[d["model"] == key].set_index("level")
        xs, ys, es = [], [], []
        for j, (lv, _) in enumerate(LEVELS):
            if lv in sub.index:
                xs.append(j + off)
                ys.append(sub.loc[lv, metric])
                sd = sub.loc[lv, f"{metric}_sd"]
                es.append(0 if pd.isna(sd) else sd)
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=col, elinewidth=0.9,
                    capsize=0, zorder=2)
        ax.scatter(xs, ys, s=17 if filled else 15, marker=mk, zorder=3,
                   facecolors=col if filled else "none",
                   edgecolors=SURFACE if filled else col,
                   linewidths=0.5 if filled else 1.0)
    for j in range(1, len(LEVELS)):           # faint separators between level groups
        ax.axvline(j - 0.5, color=GRID, linewidth=0.5, zorder=0)
    ax.set_xlim(-0.5, len(LEVELS) - 0.5)
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels([lab for _, lab in LEVELS], fontsize=6.6, color=INK2)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", labelsize=6.5, colors=MUTED, length=2, pad=1)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_title(title, fontsize=8.2, color=INK, loc="left", pad=4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=list(METRIC_LABEL), default="accuracy")
    ap.add_argument("--unit", choices=list(UNIT_LABEL), default="text")
    args = ap.parse_args()

    df = pd.read_csv(SRC)
    df = df[df["unit"] == args.unit]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, len(TASKS), figsize=(FIG_W, FIG_H), facecolor=SURFACE)
    for ax, (task, title) in zip(axes, TASKS):
        ax.set_facecolor(SURFACE)
        panel(ax, df[df["task"] == task], args.metric, title)
    axes[0].set_ylabel(f"{METRIC_LABEL[args.metric]} ({UNIT_LABEL[args.unit]})",
                       fontsize=7, color=INK2)

    handles = [Line2D([], [], linestyle="none", marker=mk, markersize=4.6,
                      markerfacecolor=col if filled else "none",
                      markeredgecolor=SURFACE if filled else col,
                      markeredgewidth=0.5 if filled else 1.0, label=lab)
               for _, lab, col, mk, filled in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=len(MODELS), frameon=False,
               fontsize=7, labelcolor=INK2, handletextpad=0.2, columnspacing=1.2,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)

    stem = f"results_{args.metric}_{args.unit}"
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIRS[0] / f"{stem}.png", dpi=200, facecolor=SURFACE)
    for d in OUT_DIRS:
        fig.savefig(d / f"{stem}.pdf", facecolor=SURFACE)
    print(f"Wrote {stem}.png/.pdf in {OUT_DIRS[0].relative_to(REPO_ROOT)} "
          f"and {stem}.pdf in {OUT_DIRS[1].relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
