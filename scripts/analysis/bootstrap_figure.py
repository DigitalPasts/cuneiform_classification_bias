"""
Which differences hold: figure of the paired-bootstrap model comparisons
(results/bootstrap/paired.csv, from scripts/analysis/bootstrap_ci.py).

Output: docs/figures/boot_pairs.pdf (+ results/figures/boot_pairs.{png,pdf})
    3x4 grid (task x level) of lower-triangle matrices over all seven systems (the two
    n-gram baselines and the five transformers): macro-F1 per text of the row model
    minus the column model, in points. Coloured (blue = row better, red = column
    better) only where the 95% paired interval excludes zero. A dark line separates
    the baseline comparisons from the encoder-encoder block.

    PYTHONUTF8=1 python scripts/analysis/bootstrap_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_style as fs  # noqa: E402

PAIRED = fs.REPO_ROOT / "results" / "bootstrap" / "paired.csv"
MODELS = [k for k, *_ in fs.MODELS]  # nb, lr, then the five transformers
N_BASE = 2
LABEL = {k: fs.STYLE[k]["label"] for k in fs.STYLE}
VMAX = 20.0  # points; colour saturates beyond this

# Diverging blue <-> red with a neutral grey midpoint (dataviz skill's diverging pair).
CMAP = LinearSegmentedColormap.from_list(
    "div", ["#b8272c", "#ec4647", "#efefef", "#257de0", "#1757ac"])
MIN_ARM = 0.25  # a significant difference starts a quarter of the way along its arm


def cell_colour(d: float):
    """Colour of a significant difference of d points; small ones stay visibly coloured."""
    x = np.sign(d) * (MIN_ARM + (1 - MIN_ARM) * min(abs(d), VMAX) / VMAX)
    return CMAP(0.5 + 0.5 * x)


def model_diff(p: pd.DataFrame, task: str, level: str, a: str, b: str) -> tuple[float, bool]:
    """Macro-F1 of a minus b, in points, and whether the 95% interval excludes zero."""
    s = p[(p.kind == "model") & (p.task == task) & (p.level == level)]
    r = s[(s.a == a) & (s.b == b)]
    sign = 1.0
    if r.empty:
        r, sign = s[(s.a == b) & (s.b == a)], -1.0
    assert len(r) == 1, (task, level, a, b)
    r = r.iloc[0]
    return sign * 100 * r["diff"], bool(r["excludes_zero"])


def figure(p: pd.DataFrame) -> None:
    fs.setup()
    import matplotlib.pyplot as plt

    rows, cols = MODELS[1:], MODELS[:-1]
    n = len(rows)
    fig, axes = plt.subplots(len(fs.TASKS), len(fs.LEVELS), figsize=(6.3, 5.4),
                             gridspec_kw=dict(wspace=0.05, hspace=0.06))
    norm = Normalize(-VMAX, VMAX)
    for ti, (task, tname) in enumerate(fs.TASKS):
        for li, (lev, lname) in enumerate(fs.LEVELS):
            ax = axes[ti, li]
            ax.grid(False)
            for i, ra in enumerate(rows):
                for j, cb in enumerate(cols):
                    if j > i:
                        continue
                    d, sig = model_diff(p, task, lev, ra, cb)
                    if sig:
                        face = cell_colour(d)
                        lum = 0.299 * face[0] + 0.587 * face[1] + 0.114 * face[2]
                        tc, fw = ("white" if lum < 0.55 else "black"), "bold"
                    else:
                        face, tc, fw = "white", "#8a8a8a", "normal"
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face,
                                               edgecolor="#b0b0b0", linewidth=0.4))
                    ax.text(j + 0.5, i + 0.5, f"{d:+.1f}".replace("-", "−"),
                            ha="center", va="center", fontsize=5.4, color=tc, fontweight=fw)
            # separate the baseline comparisons (first row, first two columns)
            # from the encoder-encoder block
            ax.plot([N_BASE, N_BASE, n], [n, N_BASE - 1, N_BASE - 1], color="black",
                    linewidth=0.9, solid_capstyle="butt", zorder=4)
            ax.set_xlim(0, n)
            ax.set_ylim(n, 0)
            ax.set_aspect("equal")
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0, pad=1.5)
            ax.set_xticks(np.arange(n) + 0.5)
            ax.set_yticks(np.arange(n) + 0.5)
            if ti == len(fs.TASKS) - 1:
                ax.set_xticklabels([LABEL[c] for c in cols], rotation=45, ha="right",
                                   rotation_mode="anchor", fontsize=6.5)
            else:
                ax.set_xticklabels([])
            if li == 0:
                ax.set_yticklabels([LABEL[r] for r in rows], fontsize=6.5)
                ax.set_ylabel(tname, fontsize=8.5, labelpad=3)
            else:
                ax.set_yticklabels([])
            if ti == 0:
                ax.set_title(fs.LEVEL_NAMES[lev], fontsize=8.5, pad=3)

    bar = ListedColormap([cell_colour(v) for v in np.linspace(-VMAX, VMAX, 512)])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=bar)
    cax = fig.add_axes([0.30, 0.0, 0.40, 0.014])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-20, -10, 0, 10, 20])
    cb.set_ticklabels(["−20", "−10", "0", "+10", "+20"])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("row minus column, macro-F1 points (white: 95% interval includes zero)",
                 fontsize=7)
    fs.save(fig, "boot_pairs")


def main() -> None:
    figure(pd.read_csv(PAIRED))


if __name__ == "__main__":
    main()
