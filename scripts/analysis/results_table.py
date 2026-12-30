"""
One results table for every model: the NB / LR baselines and the transformer grid,
test macro-F1 per task x level, scored per chunk and per text.

    python scripts/analysis/results_table.py

Reads results/baselines/chunked/summary.csv and results/models/runs/*.json (LR
selection exactly as run_grid.py does it; a cell appears once its sweep is complete).
Writes results/RESULTS.md (readable) and results/results_all.csv (long format).
Safe to run while the grid is training: it only reads finished runs.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO / "scripts" / "models"))
import config as C          # noqa: E402
import run_grid as G        # noqa: E402
import unicode_init as U     # noqa: E402  Unicode subword runs: readings init

OUT_MD = REPO / "results" / "RESULTS.md"
OUT_CSV = REPO / "results" / "results_all.csv"
OUT_TEX = REPO / "results" / "results_tables.tex"   # paper tables (table*), generated
BASELINES = REPO / "results" / "baselines" / "chunked" / "summary.csv"
# project-majority baseline (scripts/analysis/project_controls.py): reads no text, so one
# score per task, shown in the task's header row and not marked as best
PROJECT_MAJORITY = REPO / "results" / "information" / "project_majority_baseline.csv"
TRANSFORMERS = ["mmbert", "camelbert", "mdeberta", "canine", "byt5"]
NAMES = {"nb": "NB", "lr": "LR", "mmbert": "mmBERT", "camelbert": "CAMeLBERT",
         "mdeberta": "mDeBERTa", "canine": "CANINE", "byt5": "ByT5"}
LEVELS = list(C.LEVELS)
N_SEEDS = len(C.SEEDS)


def baseline_rows() -> pd.DataFrame:
    b = pd.read_csv(BASELINES)
    rows = []
    for _, r in b.iterrows():
        rows.append({"model": r["model"], "task": r["task"], "level": r["level"],
                     "unit": r["unit"], "accuracy": r["accuracy"],
                     "accuracy_sd": float("nan"), "f1_macro": r["f1_macro"],
                     "f1_macro_sd": float("nan"), "n_seeds": None, "lr": None,
                     "lr_at_sweep_edge": False})
    return pd.DataFrame(rows)


def transformer_rows(runs: pd.DataFrame) -> pd.DataFrame:
    _, summ = G.summarize(runs)
    rows = []
    for _, r in summ.iterrows():
        edge = r["lr"] == max(C.MODELS[r["model"]]["lrs"])
        # the seed runs behind this cell (same selection as G.summarize), for min-max ranges
        at = runs[(runs["model"] == r["model"]) & (runs["task"] == r["task"])
                  & (runs["level"] == r["level"]) & (runs["lr"] == r["lr"])]
        for unit, pre in (("chunk", "test_"), ("text", "test_text_")):
            rows.append({"model": r["model"], "task": r["task"], "level": r["level"],
                         "unit": unit, "accuracy": r[f"{pre}accuracy_mean"],
                         "accuracy_sd": r[f"{pre}accuracy_sd"],
                         "accuracy_min": at[f"{pre}accuracy"].min(),
                         "accuracy_max": at[f"{pre}accuracy"].max(),
                         "f1_macro": r[f"{pre}f1_macro_mean"],
                         "f1_macro_sd": r[f"{pre}f1_macro_sd"],
                         "f1_macro_min": at[f"{pre}f1_macro"].min(),
                         "f1_macro_max": at[f"{pre}f1_macro"].max(),
                         "n_seeds": int(r["n_seeds"]),
                         "lr": r["lr"], "lr_at_sweep_edge": bool(edge)})
    return pd.DataFrame(rows)


def cell(r) -> str:
    if r is None:
        return "–"
    s = f"{r['f1_macro']:.3f}"
    if r["n_seeds"] is not None:
        if r["n_seeds"] > 1:
            s += f" ±{r['f1_macro_sd']:.3f}"
        if r["n_seeds"] < N_SEEDS:
            s += f" ({r['n_seeds']}/{N_SEEDS})"
        if r["lr_at_sweep_edge"]:
            s += " †"
    return s


def table(df: pd.DataFrame, task: str, unit: str) -> str:
    models = ["nb", "lr"] + TRANSFORMERS
    sub = df[(df["task"] == task) & (df["unit"] == unit)]
    head = "| level | " + " | ".join(NAMES[m] for m in models) + " |"
    lines = [head, "|" + "---|" * (len(models) + 1)]
    for lv in LEVELS:
        here = sub[sub["level"] == lv].set_index("model")
        best = here["f1_macro"].max() if len(here) else None
        cells = []
        for m in models:
            r = here.loc[m] if m in here.index else None
            c = cell(r)
            if r is not None and r["f1_macro"] == best:
                c = f"**{c}**"
            cells.append(c)
        lines.append(f"| {lv} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


TEX_LEVELS = {"transliteration": "Transliteration", "lemmatization": "Lemmatization",
              "normalization": "Normalization", "unseg_unicode": "Unicode"}
TEX_TASKS = {"genre": "Genre", "provenance": "Provenience", "period": "Period"}


def latex_table(df: pd.DataFrame, unit: str, metric: str, caption: str, label: str) -> str:
    """A table* for the paper: rows task x level, columns NB, LR, the transformers;
    transformer cells mean with the seed sd as a small subscript; best (3 decimals) bold."""
    models = ["nb", "lr"] + TRANSFORMERS
    sub = df[df["unit"] == unit]
    fmt = lambda v: f"{v:.3f}".lstrip("0") if v >= 0 else f"{v:.3f}"   # .851, not 0.851
    out = [r"\begin{table*}[t]", r"\centering", r"\small",
           r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}l" + "c" * len(models) + "@{}}", r"\toprule",
           " & ".join(["Level"] + [NAMES[m] for m in models]) + r" \\"]
    for task in C.TASKS:
        out += [r"\midrule", rf"\multicolumn{{{len(models) + 1}}}{{@{{}}l}}"
                rf"{{\textit{{{TEX_TASKS[task]}}}}} \\"]
        for lv in LEVELS:
            here = sub[(sub["task"] == task) & (sub["level"] == lv)].set_index("model")
            best = round(here[metric].max(), 3)
            cells = []
            for m in models:
                if m not in here.index:
                    cells.append("--")
                    continue
                r = here.loc[m]
                c = fmt(r[metric])
                if round(r[metric], 3) == best:
                    c = rf"\textbf{{{c}}}"
                sd = r.get(f"{metric}_sd")
                if pd.notna(sd):
                    c += rf"{{\scriptsize$\pm${fmt(sd)}}}"
                cells.append(c)
            out.append(" & ".join([TEX_LEVELS[lv]] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
            rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(out)


def latex_table_pair(df: pd.DataFrame, unit: str, caption: str, label: str) -> str:
    """A table* with accuracy and macro-F1 side by side for every model (means only; the
    seed ranges are in the figure). Rows task x level; best per row and metric in bold."""
    models = ["nb", "lr"] + TRANSFORMERS
    metrics = [("accuracy", "Acc"), ("f1_macro", "F1")]
    sub = df[df["unit"] == unit]
    fmt = lambda v: f"{v:.3f}".lstrip("0")
    ncol = 1 + 2 * len(models)
    out = [r"\begin{table*}[t]", r"\centering", r"\small",
           r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}l" + r"@{\hspace{6pt}}cc" * len(models) + "@{}}", r"\toprule",
           " & ".join(["Level"] + [rf"\multicolumn{{2}}{{c}}{{{NAMES[m]}}}" for m in models]) + r" \\",
           "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(models))),
           " & ".join([""] + [lab for _ in models for _, lab in metrics]) + r" \\"]
    for task in C.TASKS:
        out += [r"\midrule", rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{TEX_TASKS[task]}}}}} \\"]
        for lv in LEVELS:
            here = sub[(sub["task"] == task) & (sub["level"] == lv)].set_index("model")
            best = {k: round(here[k].max(), 3) for k, _ in metrics}
            cells = []
            for m in models:
                for k, _ in metrics:
                    if m not in here.index:
                        cells.append("--")
                        continue
                    v = here.loc[m, k]
                    c = fmt(v)
                    cells.append(rf"\textbf{{{c}}}" if round(v, 3) == best[k] else c)
            out.append(" & ".join([TEX_LEVELS[lv]] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
            rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(out)


TEX_LEVELS_SHORT = {"transliteration": "Translit.", "lemmatization": "Lemma.",
                    "normalization": "Normal.", "unseg_unicode": "Unicode"}


def latex_table_split(df: pd.DataFrame, unit: str, caption: str, label: str) -> str:
    """A table* with two tabulars side by side, accuracy (left) and macro-F1 (right); means
    only (the seed ranges are in the figure). Model names are rotated to keep each half
    narrow. Bold: best model per word level (row); bold and underlined: best in the task
    (all levels and models). Ties at three decimals are all marked."""
    models = ["nb", "lr"] + TRANSFORMERS
    sub = df[df["unit"] == unit]
    fmt = lambda v: f"{v:.3f}".lstrip("0")
    ncol = 1 + len(models)

    def half(metric: str, title: str) -> list[str]:
        out = [r"\begin{tabular}{@{}l" + "c" * len(models) + "@{}}", r"\toprule",
               rf"& \multicolumn{{{len(models)}}}{{c}}{{{title}}} \\",
               rf"\cmidrule(l){{2-{ncol}}}",
               " & ".join(["Level"] + [rf"\rotatebox{{90}}{{{NAMES[m]}}}" for m in models])
               + r" \\"]
        for task in C.TASKS:
            t = sub[sub["task"] == task]
            task_best = round(t[metric].max(), 3)
            out += [r"\midrule", rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{TEX_TASKS[task]}}}}} \\"]
            for lv in LEVELS:
                here = t[t["level"] == lv].set_index("model")
                row_best = round(here[metric].max(), 3)
                cells = []
                for m in models:
                    if m not in here.index:
                        cells.append("--")
                        continue
                    v = round(here.loc[m, metric], 3)
                    c = fmt(here.loc[m, metric])
                    if v == task_best:
                        c = rf"\underline{{\textbf{{{c}}}}}"
                    elif v == row_best:
                        c = rf"\textbf{{{c}}}"
                    cells.append(c)
                out.append(" & ".join([TEX_LEVELS_SHORT[lv]] + cells) + r" \\")
        return out + [r"\bottomrule", r"\end{tabular}"]

    return "\n".join([r"\begin{table*}[t]", r"\centering", r"\small",
                      r"\setlength{\tabcolsep}{3pt}"]
                     + half("accuracy", "Accuracy") + [r"\hfill"]
                     + half("f1_macro", "Macro-F1")
                     + [rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table*}"])


def project_majority(unit: str) -> dict[str, float]:
    """task -> macro-F1 of the project-majority baseline, scored per `unit` (text/chunk)."""
    if not PROJECT_MAJORITY.exists():
        return {}
    pm = pd.read_csv(PROJECT_MAJORITY)
    pm = pm[(pm["unit"] == "project") & (pm["scored"] == unit)]
    return dict(zip(pm["task"], pm["f1_macro"]))


def latex_table_f1(df: pd.DataFrame, unit: str, caption: str, label: str) -> str:
    """A one-column table of macro-F1 (means only; the seed ranges are in the figure). Rows
    task x level, columns NB, LR, the transformers; model names rotated and level names
    shortened to fit the column. Bold: best model per word level (row); bold and
    underlined: best in the task (all levels and models). Ties at three decimals are all
    marked."""
    models = ["nb", "lr"] + TRANSFORMERS
    sub = df[df["unit"] == unit]
    fmt = lambda v: f"{v:.3f}".lstrip("0")
    ncol = 1 + len(models)
    pm = project_majority(unit)
    out = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
           r"\begin{tabular}{@{}l" + "c" * len(models) + "@{}}", r"\toprule",
           " & ".join(["Level"] + [rf"\rotatebox{{90}}{{{NAMES[m]}}}" for m in models])
           + r" \\"]
    for task in C.TASKS:
        t = sub[sub["task"] == task]
        task_best = round(t["f1_macro"].max(), 3)
        head = rf"\textit{{{TEX_TASKS[task]}}}"
        if task in pm:
            head += rf" \quad (project majority: {fmt(pm[task])})"
        out += [r"\midrule", rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{{head}}} \\"]
        for lv in LEVELS:
            here = t[t["level"] == lv].set_index("model")
            row_best = round(here["f1_macro"].max(), 3)
            cells = []
            for m in models:
                if m not in here.index:
                    cells.append("--")
                    continue
                v = round(here.loc[m, "f1_macro"], 3)
                c = fmt(here.loc[m, "f1_macro"])
                if v == task_best:
                    c = rf"\underline{{\textbf{{{c}}}}}"
                elif v == row_best:
                    c = rf"\textbf{{{c}}}"
                cells.append(c)
            out.append(" & ".join([TEX_LEVELS_SHORT[lv]] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
            rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(out)


def main() -> None:
    runs = U.swap_runs(G.load_runs())
    df = pd.concat([baseline_rows(), transformer_rows(runs)], ignore_index=True)
    df.sort_values(["task", "level", "unit", "model"]).to_csv(OUT_CSV, index=False,
                                                               encoding="utf-8")
    per_model = runs.groupby("model").size() if not runs.empty else pd.Series(dtype=int)
    counts = ", ".join(f"{NAMES[m]} {int(per_model.get(m, 0))}" for m in TRANSFORMERS)
    md = [
        "# Results: test macro-F1, all models",
        "",
        f"Updated {datetime.now():%Y-%m-%d %H:%M} by `scripts/analysis/results_table.py`. "
        f"Transformer runs read: {len(runs)} ({counts}). These are the runs in "
        "`results/models/runs/` (with the Unicode runs of the subword models taken from "
        "`results/models/init_readings/`); the genre and provenience learning-rate sweeps "
        "of the 220-run grid were run before the label fixes of 2026-12-13 and are archived "
        "in `results/models/archive/`.",
        "",
        "- Transformers: mean ± sd over seeds at the LR selected on genre VAL macro-F1 "
        f"(`SWEEP_SCOPE = {C.SWEEP_SCOPE!r}`). `(n/{N_SEEDS})` = number of seeds.",
        "- † = the selected LR is the largest one swept (a higher LR might do better).",
        "- NB / LR: character n-gram baselines (one deterministic run), trained on the same "
        "chunks.",
        "- **Bold** = best in the row.",
        "",
    ]
    for unit, title in (("chunk", "per chunk"), ("text", "per text (chunk probabilities averaged)")):
        md.append(f"## Scored {title}")
        md.append("")
        pm = project_majority(unit)
        for task in C.TASKS:
            md += [f"### {task}", "", table(df, task, unit), ""]
            if task in pm:
                md += [f"Project majority (reads no text): {pm[task]:.3f}", ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    seeds = (r"Transformers: mean over three seeds at the selected learning rate (the range "
             r"over seeds is shown in Figure~\ref{fig:results}); NB and LR: one deterministic "
             r"run. Bold: the best model for each word level; bold and underlined: the best "
             r"score in the task. Project majority: the majority training label of the text's project, "
             r"which reads no text (\S\ref{sec:overlap}); not marked as best.")
    tex = [f"% Generated {datetime.now():%Y-%m-%d %H:%M} by scripts/analysis/results_table.py "
           "-- paste into docs/ACL_article.tex; do not edit by hand.", "",
           latex_table_f1(df, "text",
                          r"Test macro-F1 per text (chunk probabilities averaged over each "
                          r"text). " + seeds, "tab:main"), "",
           latex_table_f1(df, "chunk", r"Test macro-F1 per chunk. " + seeds, "tab:chunk")]
    OUT_TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD.relative_to(REPO)}, {OUT_CSV.relative_to(REPO)} and "
          f"{OUT_TEX.relative_to(REPO)} ({len(runs)} transformer runs)")


if __name__ == "__main__":
    main()
