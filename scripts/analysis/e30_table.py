"""
LaTeX tables for the 30-epoch re-sweep appendix (worklog §9.5).

Reads results/models/e30_p5/{summary,selected_lr,runs}.csv (30 epochs, patience 5, LR
range widened downward by 5e-6) and results/results_all.csv (the 10-epoch grid of the
main tables), and writes results/models/e30_p5/e30_tables.tex with
  (1) test macro-F1 per text at 30 epochs, with the change from 10 epochs, for the four
      encoders re-run (ByT5 was not re-run), and the median best epoch per model and task;
  (2) the selected learning rates at 10 and 30 epochs.
Also prints the numbers quoted in the appendix text.

    PYTHONUTF8=1 python scripts/analysis/e30_table.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
E30 = REPO / "results" / "models" / "e30_p5"
# The 30-epoch re-sweep ran on the labels before the 2026-12-13 relabel (worklog §12). Until
# 2026-12-24 it was compared with the 10-epoch grid on the same labels (results_all.csv as of
# commit 684b181, results/models/archive/grid_e10_p3_labels_2026-12-12/). By the user's decision
# (2026-12-24) it is now compared with the 10-epoch grid of the main table (current labels), so
# the genre and provenience changes include the effect of the relabel.
MAIN = REPO / "results" / "results_all.csv"
# The 30-epoch runs initialize the Unicode signs to the mean, so the subword models' Unicode
# cells are compared with the 10-epoch mean-init runs (Appendix app:init), not the readings-init
# runs of the main table.
MAIN_UNICODE_MEAN = REPO / "results" / "archive" / "unicode_meaninit_2026-12-24" / "results_all.csv"
SUBWORD_UNICODE = {("unseg_unicode", m) for m in ("mmbert", "camelbert", "mdeberta")}
MODELS = [("mmbert", "mmBERT"), ("camelbert", "CAMeLBERT"), ("mdeberta", "mDeBERTa"),
          ("canine", "CANINE")]
LEVELS = [("transliteration", "Translit."), ("lemmatization", "Lemma."),
          ("normalization", "Normal."), ("unseg_unicode", "Unicode")]
TASKS = [("genre", "Genre"), ("provenance", "Provenience"), ("period", "Period")]


def fmt_lr(x: float) -> str:
    return f"{x:.0e}".replace("e-0", "e-")


def main() -> None:
    s = pd.read_csv(E30 / "summary.csv").set_index(["task", "level", "model"])
    m = pd.read_csv(MAIN)
    m = m[m.unit == "text"].set_index(["task", "level", "model"])
    mu = pd.read_csv(MAIN_UNICODE_MEAN)
    mu = mu[mu.unit == "text"].set_index(["task", "level", "model"])
    runs = pd.read_csv(E30 / "runs.csv")
    sel30 = s.reset_index()[["model", "task", "level", "lr"]]
    sel = sel30.merge(runs[["model", "task", "level", "lr", "seed", "best_epoch"]],
                      on=["model", "task", "level", "lr"])
    best = sel.groupby(["model", "task"]).best_epoch.median()

    out = []
    out.append(r"\begin{table*}[t]")
    out.append(r"\centering")
    out.append(r"\small")
    out.append(r"\setlength{\tabcolsep}{4pt}")
    out.append(r"\begin{tabular}{@{}ll" + "r" * len(MODELS) + "@{}}")
    out.append(r"\toprule")
    out.append("Task & Level & " + " & ".join(n for _, n in MODELS) + r" \\")
    out.append(r"\midrule")
    deltas = []
    for t, tn in TASKS:
        for i, (lv, ln) in enumerate(LEVELS):
            cells = []
            for mk, _ in MODELS:
                v30 = s.loc[(t, lv, mk), "test_text_f1_macro_mean"]
                v10 = (mu if (lv, mk) in SUBWORD_UNICODE else m).loc[(t, lv, mk), "f1_macro"]
                deltas.append({"task": t, "level": lv, "model": mk, "e30": v30, "e10": v10,
                               "delta": v30 - v10})
                cells.append(f"{v30:.3f} ({v30 - v10:+.3f})".replace("0.", ".", 1).replace("(+0.", "(+.").replace("(-0.", "($-$."))
            out.append((tn if i == 0 else "") + f" & {ln} & " + " & ".join(cells) + r" \\")
        out.append(r"\addlinespace")
    out.append(r"\midrule")
    for t, tn in TASKS:
        out.append(f"{tn} & best epoch & " + " & ".join(f"{best[(mk, t)]:g}" for mk, _ in MODELS) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\caption{The 30-epoch re-sweep (patience 5, learning rate re-selected on genre "
               r"validation with 5e-6 added to each sweep). Test macro-F1 per text, mean over "
               r"three seeds at the re-selected rate; in parentheses, the change from the 10-epoch "
               r"grid of Table~\ref{tab:main}. Bottom: median best epoch over the 12 runs of each "
               r"model and task. ByT5 was not re-run.}")
    out.append(r"\label{tab:e30}")
    out.append(r"\end{table*}")

    # selected learning rates
    s10 = pd.read_csv(REPO / "results" / "models" / "selected_lr.csv")
    s10 = s10[s10.task == "genre"].set_index(["model", "level"])["selected_lr"]
    s30 = pd.read_csv(E30 / "selected_lr.csv")
    s30 = s30[s30.task == "genre"].set_index(["model", "level"])["selected_lr"]
    out.append("")
    out.append(r"\begin{table}[t]")
    out.append(r"\centering")
    out.append(r"\small")
    out.append(r"\setlength{\tabcolsep}{3pt}")
    out.append(r"\begin{tabular}{@{}lcccc@{}}")
    out.append(r"\toprule")
    out.append("Model & " + " & ".join(ln for _, ln in LEVELS) + r" \\")
    out.append(r"\midrule")
    for mk, mn in MODELS:
        cells = []
        for lv, _ in LEVELS:
            a, b = s10[(mk, lv)], s30[(mk, lv)]
            cells.append(fmt_lr(a) if a == b else f"{fmt_lr(a)}$\\to${fmt_lr(b)}")
        out.append(f"{mn} & " + " & ".join(cells) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\caption{Selected learning rates at 10 and 30 epochs (genre validation "
               r"macro-F1, seed 42). One value: unchanged.}")
    out.append(r"\label{tab:e30-lr}")
    out.append(r"\end{table}")
    (E30 / "e30_tables.tex").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:40]))

    d = pd.DataFrame(deltas)
    print("\nmean change 30-10 per model x task:")
    print(d.pivot_table(index="model", columns="task", values="delta").round(3))
    best4 = d.groupby(["task", "level"]).apply(lambda g: g.e30.max() - g.e10.max())
    print("best-of-four 30 minus best-of-four 10:\n", best4.round(3))
    w = d.pivot_table(index=["task", "model"], columns="level", values="e30")
    print("\nUnicode minus transliteration at 30 epochs:")
    print((w["unseg_unicode"] - w["transliteration"]).unstack("model").round(3))
    print("\nmmBERT best of four at 30 epochs in every cell:",
          bool((d.loc[d.groupby(["task", "level"]).e30.idxmax(), "model"] == "mmbert").all()))
    keys = [(mk, lv) for mk, _ in MODELS for lv, _ in LEVELS]
    changes = sum(s10[k] != s30[k] for k in keys)
    print(f"selected LR changed in {changes} of {len(keys)} cells; 5e-6 selected in",
          int((s30 == 5e-6).sum()))
    sd = s.reset_index()
    print("max seed sd at 30 epochs (text macro-F1):", sd.test_text_f1_macro_sd.max().round(3))


if __name__ == "__main__":
    main()
