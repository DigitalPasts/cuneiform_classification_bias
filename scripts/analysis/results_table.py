"""
One results table for every model: the NB / LR baselines and the transformer grid,
test macro-F1 per task x level, scored per chunk and per text (worklog §2b, §6, §9).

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

OUT_MD = REPO / "results" / "RESULTS.md"
OUT_CSV = REPO / "results" / "results_all.csv"
BASELINES = REPO / "results" / "baselines" / "chunked" / "summary.csv"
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
                     "unit": r["unit"], "accuracy": r["accuracy"], "f1_macro": r["f1_macro"],
                     "f1_macro_sd": float("nan"), "n_seeds": None, "lr": None,
                     "lr_at_sweep_edge": False})
    return pd.DataFrame(rows)


def transformer_rows(runs: pd.DataFrame) -> pd.DataFrame:
    _, summ = G.summarize(runs)
    rows = []
    for _, r in summ.iterrows():
        edge = r["lr"] == max(C.MODELS[r["model"]]["lrs"])
        for unit, pre in (("chunk", "test_"), ("text", "test_text_")):
            rows.append({"model": r["model"], "task": r["task"], "level": r["level"],
                         "unit": unit, "accuracy": r[f"{pre}accuracy_mean"],
                         "f1_macro": r[f"{pre}f1_macro_mean"],
                         "f1_macro_sd": r[f"{pre}f1_macro_sd"], "n_seeds": int(r["n_seeds"]),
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


def main() -> None:
    runs = G.load_runs()
    df = pd.concat([baseline_rows(), transformer_rows(runs)], ignore_index=True)
    df.sort_values(["task", "level", "unit", "model"]).to_csv(OUT_CSV, index=False,
                                                               encoding="utf-8")
    per_model = runs.groupby("model").size() if not runs.empty else pd.Series(dtype=int)
    total = G.full_grid_size(TRANSFORMERS, C.TASKS, LEVELS)["total_runs"]
    progress = ", ".join(f"{NAMES[m]} {int(per_model.get(m, 0))}" for m in TRANSFORMERS)
    md = [
        "# Results: test macro-F1, all models",
        "",
        f"Updated {datetime.now():%Y-%m-%d %H:%M} by `scripts/analysis/results_table.py`. "
        f"Transformer grid: {len(runs)} / {total} runs ({progress}).",
        "",
        "- Transformers: mean ± sd over seeds at the LR selected on genre VAL macro-F1 "
        f"(`SWEEP_SCOPE = {C.SWEEP_SCOPE!r}`). `(n/{N_SEEDS})` = seeds finished so far; a "
        "cell appears once its LR sweep is complete.",
        "- † = the selected LR is the largest one swept (a higher LR might do better).",
        "- NB / LR: bag-of-words baselines (one deterministic run), trained on the same "
        "chunks.",
        "- **Bold** = best in the row.",
        "",
    ]
    for unit, title in (("chunk", "per chunk"), ("text", "per text (chunk probabilities averaged)")):
        md.append(f"## Scored {title}")
        md.append("")
        for task in C.TASKS:
            md += [f"### {task}", "", table(df, task, unit), ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {OUT_MD.relative_to(REPO)} and {OUT_CSV.relative_to(REPO)} "
          f"({len(runs)} transformer runs)")


if __name__ == "__main__":
    main()
