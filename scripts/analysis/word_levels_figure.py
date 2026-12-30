"""
Paper Table 1 as an image: one phrase at the four word levels, with the cuneiform row
set in a cuneiform font (default: Assurbanipal, Neo-Assyrian, by Sylvie Vanséveren;
credit required: "Fonts created by Sylvie Vanséveren, available on the Hethitologie
Portal Mainz"). Rendering it as an image avoids needing a cuneiform font in LaTeX.

The phrase is a real line from the corpus (rinap-rinap2_Q006488, line 99, a Neo-Assyrian
royal inscription), chosen because its transliteration shows the editorial marks: a
determinative in braces, a sign index, and damaged and restored signs in brackets.

    python scripts/analysis/word_levels_figure.py --cuneiform-font path/to/Assurbanipal.ttf

Output: docs/figures/word_levels.pdf (+ .png preview). Text font: Times New Roman
(close to the paper's TeX Gyre Termes); override with --text-font / --text-font-italic.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # embed TrueType, keep glyphs as text
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.font_manager import FontProperties

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT = REPO_ROOT / "docs" / "figures" / "word_levels.pdf"

# From oracc_data/oracc_csvs/rinap-rinap2/Q006488.csv, line 99 (no masked words).
ROWS = [
    ("Translit.", ["it-ti", "{lu₂}qu-ra-di-ia", "ša₂", "a-⸢šar⸣", "[sa]-al-me"]),
    ("Norm.", ["itti", "qurādīya", "ša", "ašar", "salmē"]),
    ("Lemma", ["itti", "qurādu", "ša", "ašru", "salmu"]),
    ("Unicode", ["𒀉𒋾", "𒇽𒄣𒊏𒁲𒅀", "𒃻", "𒀀𒊬", "𒊓𒀠𒈨"]),
]
GLOSS = "with my warriors, who (even) in friendly territory ..."
TAGS = {"GN", "NUM"}

WIDTH = 3.03          # in: one ACL column
SIZE = 8.5            # pt
CUN_SIZE = 10.0       # pt: Assurbanipal glyphs read small at the text size
ROW_H = 0.205         # in
LABEL_W = 0.55        # in
PAD = 0.03            # in, outer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuneiform-font", required=True, type=Path)
    ap.add_argument("--text-font", type=Path, default=Path("C:/Windows/Fonts/times.ttf"))
    ap.add_argument("--text-font-italic", type=Path, default=Path("C:/Windows/Fonts/timesi.ttf"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--cuneiform-size", type=float, default=CUN_SIZE)
    args = ap.parse_args()

    # ⸢ ⸣ are missing from Times New Roman: fall back to a font that has them
    fm.fontManager.addfont(args.text_font)
    txt = FontProperties(family=[FontProperties(fname=args.text_font).get_name(),
                                 "Cambria Math", "Segoe UI Symbol", "DejaVu Sans"], size=SIZE)
    ital = FontProperties(fname=args.text_font_italic, size=SIZE)
    tag = FontProperties(fname=args.text_font, size=SIZE - 1)
    cun = FontProperties(fname=args.cuneiform_font, size=args.cuneiform_size)

    GAP = 0.025       # in, between a rule and the text next to it
    height = 2 * PAD + 3 * GAP + (len(ROWS) + 1) * ROW_H
    fig = plt.figure(figsize=(WIDTH, height))
    tr = fig.dpi_scale_trans
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    def font_for(label: str, cell: str) -> FontProperties:
        if cell in TAGS:
            return tag
        if label == "Unicode":
            return cun
        return ital if label in ("Norm.", "Lemma") else txt

    # column widths from the widest cell, then spread the slack evenly
    n_cols = len(ROWS[0][1])
    widths = []
    for j in range(n_cols):
        w = 0.0
        for label, cells in ROWS:
            t = fig.text(0, 0, cells[j], fontproperties=font_for(label, cells[j]))
            w = max(w, t.get_window_extent(rend).width / fig.dpi)
            t.remove()
        widths.append(w)
    slack = (WIDTH - 2 * PAD - LABEL_W - sum(widths)) / n_cols
    if slack < 0:
        raise SystemExit("table too wide for one column; reduce SIZE")
    x_centers, x = [], PAD + LABEL_W
    for w in widths:
        x_centers.append(x + (w + slack) / 2)
        x += w + slack

    def rule(y: float, lw: float) -> None:
        fig.add_artist(plt.Line2D([PAD, WIDTH - PAD], [y, y], transform=tr,
                                  color="black", linewidth=lw))

    top = height - PAD - 0.004      # nudged down so the line isn't clipped at the edge
    rule(top, 0.8)
    y = top - GAP
    for label, cells in ROWS:
        yc = y - ROW_H / 2
        fig.text(PAD, yc, label, fontproperties=txt, ha="left", va="center", transform=tr)
        for xc, cell in zip(x_centers, cells):
            fig.text(xc, yc, cell, fontproperties=font_for(label, cell),
                     ha="center", va="center", transform=tr)
        y -= ROW_H
    rule(y, 0.5)
    y -= GAP
    fig.text(PAD, y - ROW_H / 2, GLOSS, fontproperties=ital, ha="left",
             va="center", transform=tr)
    rule(PAD + 0.004, 0.8)          # nudged up so the line isn't clipped at the edge

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=300)
    print(f"Wrote {args.out} (+ .png)")


if __name__ == "__main__":
    main()
