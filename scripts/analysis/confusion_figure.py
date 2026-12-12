"""
Confusions of the hard test texts (paper Figure fig:confusions, Appendix app:errors).

For every task, a heatmap of the hard texts (misclassified by >= 21 of the 28 model x level
systems): rows = gold label, columns = the text's modal wrong label (the wrong label the
erring systems predict most often); cell = number of hard texts. Only classes that occur
among the hard texts (as gold or modal wrong label) are shown, in the same order on both
axes, sorted by class size in the task. Provenience on the left; genre over period on the
right.

Reads results/errors/text_errors.csv (written by error_analysis.py) and the frozen corpus
(class sizes). Output: results/figures/hard_confusions.png/.pdf (+ docs/figures/), and prints
the most frequent confusions.

    PYTHONUTF8=1 python scripts/analysis/confusion_figure.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

import fig_style as S

ERR = S.REPO_ROOT / "results" / "errors" / "text_errors.csv"
FROZEN = S.REPO_ROOT / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
CMAP = ListedColormap(plt.cm.Blues(np.linspace(0.15, 0.95, 256)))   # one hue, light -> dark


def matrix(h: pd.DataFrame, size: pd.Series) -> pd.DataFrame:
    """Rows: gold labels with at least one hard text; columns: labels that occur as a modal
    wrong label; both sorted by class size."""
    m = pd.crosstab(h["gold"], h["modal_wrong"])
    rows = [k for k in size.index if k in set(h["gold"])]
    cols = [k for k in size.index if k in set(h["modal_wrong"])]
    return m.reindex(index=rows, columns=cols, fill_value=0)


def panel(ax, m: pd.DataFrame, title: str, fs: float) -> None:
    v = m.to_numpy().astype(float)
    shown = np.ma.masked_where(v == 0, v)
    ax.imshow(shown, cmap=CMAP, vmin=1, vmax=max(2, v.max()), aspect="equal",
              interpolation="none")
    nr, nc = m.shape
    for i in range(nr):
        for j in range(nc):
            if v[i, j] > 0:
                dark = v[i, j] > 0.55 * v.max()
                ax.text(j, i, f"{int(v[i, j])}", ha="center", va="center", fontsize=fs,
                        color="white" if dark else "black")
    ax.set_xticks(range(nc))
    ax.set_yticks(range(nr))
    ax.set_xticklabels(m.columns, rotation=90, fontsize=fs + 0.8)
    ax.set_yticklabels(m.index, fontsize=fs + 0.8)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax.grid(which="minor", color="#e3e3e3", linestyle="-", linewidth=0.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Modal wrong label", fontsize=7.5)
    ax.set_ylabel("Gold label", fontsize=7.5)
    ax.set_title(title)


def main() -> None:
    S.setup()
    d = pd.read_csv(ERR, keep_default_na=False)
    d = d[d["hard"].astype(str) == "True"]
    c = pd.read_parquet(FROZEN)
    mats = {}
    for task, title in S.TASKS:
        h = d[d["task"] == task]
        size = c[c[f"split_{task}"].isin(["train", "val", "test"])][f"{task}_norm"].value_counts()
        mats[task] = (matrix(h, size), f"{title} ({len(h)} hard texts)")
        top = h.groupby(["gold", "modal_wrong"]).size().sort_values(ascending=False).head(8)
        print(task, "; ".join(f"{g} -> {p} ({n})" for (g, p), n in top.items()))

    fig = plt.figure(figsize=(6.8, 5.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], height_ratios=[9, 7], left=0.15,
                          right=0.99, top=0.95, bottom=0.15, wspace=0.75, hspace=0.95)
    panel(fig.add_subplot(gs[:, 0]), *mats["provenance"], fs=5.2)
    panel(fig.add_subplot(gs[0, 1]), *mats["genre"], fs=5.8)
    panel(fig.add_subplot(gs[1, 1]), *mats["period"], fs=5.8)
    S.save(fig, "hard_confusions")


if __name__ == "__main__":
    main()
