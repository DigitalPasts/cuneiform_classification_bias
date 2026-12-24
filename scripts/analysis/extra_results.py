"""
Additional results for the appendix (app:results): scores by text length and per class.

1. Length bands (Figure fig:bands). Test texts are grouped by their number of real tokens
   (10-14, 15-19, 20-24, 25+; the bands named in the paper's Evaluation paragraph), and
   every run's per-text predictions are scored within each band. Macro-F1 within a band is
   averaged over the classes present among that band's gold labels (a class absent from the
   band would otherwise count as F1 = 0 whenever it is predicted). Transformers: mean over
   the 3 seeds at the selected LR; then mean over the 4 word levels.
2. Per-class F1 (Figure fig:perclass), from results/perclass/perclass_text.csv (written by
   perclass_text.py): F1 per class, mean over the 4 word levels (and seeds), for the two
   leading encoders and the two baselines; classes sorted by size, small classes (< 5% of
   the task's texts) shaded.

Reads results/models/runs/*_test_text_preds.csv, results/baselines/chunked/preds/,
results/models/selected_lr.csv, results/perclass/perclass_text.csv and the frozen corpus.
Writes results/extra/length_bands.csv and the two figures (fig_style.save), and prints the
numbers quoted in the appendix.

    PYTHONUTF8=1 python scripts/analysis/extra_results.py
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import fig_style as S
import unicode_init as U  # Unicode subword runs: readings init (see unicode_init.py)

REPO = S.REPO_ROOT
RUN_DIR = REPO / "results" / "models" / "runs"
BASE_DIR = REPO / "results" / "baselines" / "chunked" / "preds"
SEL = REPO / "results" / "models" / "selected_lr.csv"
PERCLASS = REPO / "results" / "perclass" / "perclass_text.csv"
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT = REPO / "results" / "extra" / "length_bands.csv"
BANDS = [("10-14", 10, 14), ("15-19", 15, 19), ("20-24", 20, 24), ("25+", 25, 10 ** 9)]
MODELS = [m[0] for m in S.MODELS]
LEVELS = [lv for lv, _ in S.LEVELS]


def run_preds(model: str, task: str, level: str, sel: pd.Series) -> list[pd.DataFrame]:
    if model in ("nb", "lr"):
        return [pd.read_csv(BASE_DIR / f"{model}_{task}_{level}_test_text_preds.csv",
                            keep_default_na=False)]
    lr = sel[(model, task, level)]
    files = sorted(U.run_dir(model, level, RUN_DIR).glob(f"{model}_{task}_{level}_lr{lr:.0e}_s*_test_text_preds.csv"))
    if len(files) != 3:
        sys.exit(f"{model} {task} {level}: expected 3 seeds, found {len(files)}")
    return [pd.read_csv(f, keep_default_na=False) for f in files]


def band_f1(p: pd.DataFrame) -> float:
    labels = sorted(p["gold"].unique())
    return f1_score(p["gold"], p["pred"], labels=labels, average="macro", zero_division=0)


def length_bands(real_tokens: pd.Series) -> pd.DataFrame:
    sel = pd.read_csv(SEL).set_index(["model", "task", "level"])["selected_lr"]
    rows = []
    for task, _ in S.TASKS:
        for m in MODELS:
            for lv in LEVELS:
                for p in run_preds(m, task, lv, sel):
                    p = p.assign(rt=p["id"].map(real_tokens))
                    assert p["rt"].notna().all()
                    for b, lo, hi in BANDS:
                        q = p[(p["rt"] >= lo) & (p["rt"] <= hi)]
                        rows.append({"task": task, "model": m, "level": lv, "band": b,
                                     "n_texts": len(q), "n_classes": q["gold"].nunique(),
                                     "f1_macro": band_f1(q)})
    d = pd.DataFrame(rows)
    # seeds -> mean per (task, model, level, band)
    return d.groupby(["task", "model", "level", "band"], as_index=False).agg(
        n_texts=("n_texts", "first"), n_classes=("n_classes", "first"),
        f1_macro=("f1_macro", "mean"))


def fig_bands(d: pd.DataFrame) -> None:
    S.setup()
    fig, axes = plt.subplots(1, len(S.TASKS), figsize=(6.8, 2.35))
    x = np.arange(len(BANDS))
    for ax, (task, title) in zip(axes, S.TASKS):
        t = d[d["task"] == task]
        for key, _, col, _, filled in S.MODELS:
            y = [t[(t["model"] == key) & (t["band"] == b)]["f1_macro"].mean() for b, _, _ in BANDS]
            ax.plot(x, y, color=col, linewidth=1.0, zorder=2,
                    linestyle="-" if filled else "--")
            ax.scatter(x, y, **S.marker_kw(key, 16))
        n = [int(t[t["band"] == b]["n_texts"].iloc[0]) for b, _, _ in BANDS]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}\n({k:,})" for (b, _, _), k in zip(BANDS, n)])
        ax.set_xlim(-0.35, len(BANDS) - 0.65)
        ax.set_title(title)
        ax.set_xlabel("Real tokens (test texts)")
    axes[0].set_ylabel("Macro-F1 (per text)")
    fig.legend(handles=S.legend_handles(MODELS), loc="upper center", ncol=len(MODELS),
               bbox_to_anchor=(0.5, 1.04), handletextpad=0.2, columnspacing=1.1,
               borderpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    S.save(fig, "length_bands_text")


def fig_perclass(pc: pd.DataFrame, sizes: dict[str, pd.Series]) -> None:
    S.setup()
    show = ["nb", "lr", "mmbert", "byt5"]
    n_g, n_p = len(sizes["genre"]), len(sizes["period"])
    fig = plt.figure(figsize=(6.8, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[n_g + 2.2, n_p + 2.2], left=0.17, right=0.985,
                          top=0.9, bottom=0.07, wspace=0.62, hspace=0.32)
    axes = {"provenance": fig.add_subplot(gs[:, 0]), "genre": fig.add_subplot(gs[0, 1]),
            "period": fig.add_subplot(gs[1, 1])}
    for task, title in S.TASKS:
        ax = axes[task]
        sz = sizes[task]
        order = list(sz.index)
        y = {c: i for i, c in enumerate(order)}
        for c in order:
            if sz[c] < 0.05:
                ax.axhspan(y[c] - 0.5, y[c] + 0.5, color="#f0f0f0", zorder=0, linewidth=0)
        t = pc[pc["task"] == task]
        for key in show:
            f = t[t["model"] == key].groupby("class")["f1"].mean().reindex(order)
            ax.scatter(f.values, [y[c] for c in order], **S.marker_kw(key, 15))
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=7)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(title)
        if task != "genre":
            ax.set_xlabel("F1 per class (per text)")
    fig.legend(handles=S.legend_handles(show), loc="upper center", ncol=len(show),
               bbox_to_anchor=(0.5, 0.995), handletextpad=0.2, columnspacing=1.2,
               borderpad=0.4)
    S.save(fig, "perclass_f1")


def main() -> None:
    c = pd.read_parquet(FROZEN).set_index("id")
    d = length_bands(c["real_tokens"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False, encoding="utf-8")
    fig_bands(d)

    sizes = {}
    for task, _ in S.TASKS:
        s = c[c[f"split_{task}"].isin(["train", "val", "test"])][f"{task}_norm"]
        sizes[task] = s.value_counts(normalize=True)
    pc = pd.read_csv(PERCLASS, keep_default_na=False)
    fig_perclass(pc, sizes)

    # numbers for the text
    m = d.groupby(["task", "model", "band"])["f1_macro"].mean().unstack()[[b for b, _, _ in BANDS]]
    print("macro-F1 by band (mean over levels):\n", m.round(3).to_string())
    print("band sizes:", d.groupby(["task", "band"])["n_texts"].first().unstack().to_dict("index"))
    print("classes per band:", d.groupby(["task", "band"])["n_classes"].first().unstack().to_dict("index"))
    gap = (m["25+"] - m["10-14"]).unstack(0).round(3)
    print("gap 25+ minus 10-14 per model:\n", gap.to_string())
    best = pc[pc["model"].isin(["mmbert", "byt5", "lr", "nb"])].groupby(["task", "model", "class"])["f1"].mean()
    for task, _ in S.TASKS:
        small = set(sizes[task][sizes[task] < 0.05].index)
        b = best.loc[task].unstack(0)
        for mm in ["mmbert", "lr"]:
            print(f"{task} {mm}: mean F1 small {b.loc[list(small), mm].mean():.3f}, "
                  f"large {b.loc[[k for k in b.index if k not in small], mm].mean():.3f}; "
                  f"classes with F1 < 0.2: {int((b[mm] < 0.2).sum())}")


if __name__ == "__main__":
    main()
