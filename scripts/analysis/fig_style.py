"""
Shared style for the paper's results figures: a plain computer-vision-paper look (white
background, closed black axes, inward ticks, light dashed grid, Times to match the
paper's TeX Gyre Termes), and one fixed colour + marker per model.

Palette: Okabe-Ito hues in an order validated with the dataviz skill's
validate_palette.js on a white surface (all checks PASS; worst adjacent CVD dE 11.0,
normal-vision dE 16.4). Identity is carried by colour AND marker shape, never colour
alone; baselines are hollow grey/black.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT_DIRS = [REPO_ROOT / "results" / "figures", REPO_ROOT / "docs" / "figures"]

# key, label, colour, marker, filled
MODELS = [
    ("nb",        "NB",        "#7f7f7f", "s", False),
    ("lr",        "LR",        "#000000", "o", False),
    ("mmbert",    "mmBERT",    "#0072B2", "o", True),
    ("camelbert", "CAMeLBERT", "#E69F00", "s", True),
    ("mdeberta",  "mDeBERTa",  "#009E73", "D", True),
    ("canine",    "CANINE",    "#D55E00", "^", True),
    ("byt5",      "ByT5",      "#CC79A7", "v", True),
]
TRANSFORMERS = [m for m in MODELS if m[0] not in ("nb", "lr")]
STYLE = {k: dict(label=lab, color=col, marker=mk, filled=f) for k, lab, col, mk, f in MODELS}

LEVELS = [("transliteration", "Translit."), ("lemmatization", "Lemma."),
          ("normalization", "Normal."), ("unseg_unicode", "Unicode")]
LEVEL_NAMES = {"transliteration": "Transliteration", "lemmatization": "Lemmatization",
               "normalization": "Normalization", "unseg_unicode": "Unicode"}
TASKS = [("genre", "Genre"), ("provenance", "Provenience"), ("period", "Period")]
METRIC_LABEL = {"accuracy": "Accuracy", "f1_macro": "Macro-F1"}


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "black",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.grid": True,
        "grid.color": "#d0d0d0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": True,
        "legend.edgecolor": "#b0b0b0",
        "legend.framealpha": 1.0,
        "legend.fancybox": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def marker_kw(key: str, size: float = 22) -> dict:
    s = STYLE[key]
    return dict(marker=s["marker"], s=size, zorder=3, linewidths=0.9 if not s["filled"] else 0.4,
                facecolors=s["color"] if s["filled"] else "white",
                edgecolors="black" if s["filled"] else s["color"])


def legend_handles(keys: list[str], size: float = 4.6):
    from matplotlib.lines import Line2D
    out = []
    for k in keys:
        s = STYLE[k]
        out.append(Line2D([], [], linestyle="none", marker=s["marker"], markersize=size,
                          markerfacecolor=s["color"] if s["filled"] else "white",
                          markeredgecolor="black" if s["filled"] else s["color"],
                          markeredgewidth=0.4 if s["filled"] else 0.9, label=s["label"]))
    return out


def save(fig, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIRS[0] / f"{stem}.png", dpi=220, bbox_inches="tight")
    for d in OUT_DIRS:
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
    print(f"Wrote {stem}.png/.pdf in {OUT_DIRS[0].relative_to(REPO_ROOT)} "
          f"and {stem}.pdf in {OUT_DIRS[1].relative_to(REPO_ROOT)}")
