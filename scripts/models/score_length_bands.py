"""
Per-length-band TEST scores for every grid run (worklog §9.1; continues §6b).

Scores accuracy / macro-F1 within real-token bands (default 10–14, 15–19, 20–24, 25+),
for both units (worklog §2b):
  unit="chunk": `<tag>_test_preds.csv`, banded by the CHUNK's own real tokens
  unit="text" : `<tag>_test_text_preds.csv` (chunk probabilities averaged per text),
                banded by the whole text's real tokens (frozen corpus)
No training: it only reads saved predictions.

Outputs in results/models/:
  length_bands_runs.csv     one row per (run, unit, band)
  length_bands_summary.csv  per (model, task, level, unit, band) at the SELECTED LR,
                            mean ± sd over seeds — the paper table

    python scripts/models/score_length_bands.py
    python scripts/models/score_length_bands.py --edges 10 15 20 25 40
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C
import data as D
from run_grid import load_runs, select_lr

DEFAULT_EDGES = [10, 15, 20, 25]   # band i = [edges[i], edges[i+1]); the last is open


def band_labels(edges: list[int]) -> list[str]:
    return [f"{a}-{b - 1}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]}+"]


def assign_bands(real_tokens: pd.Series, edges: list[int]) -> pd.Series:
    bins = list(edges) + [np.inf]
    return pd.cut(real_tokens, bins, right=False, labels=band_labels(edges)).astype(str)


def score_run(preds: pd.DataFrame, real_tokens: pd.Series, edges: list[int]) -> list[dict]:
    d = preds.assign(real_tokens=preds["id"].map(real_tokens))
    if d["real_tokens"].isna().any():
        missing = int(d["real_tokens"].isna().sum())
        raise ValueError(f"{missing} test ids have no real_tokens")
    d["band"] = assign_bands(d["real_tokens"], edges)
    rows = []
    for band, g in [("all", d)] + list(d.groupby("band", sort=False)):
        rows.append({"band": band, "n": len(g),
                     "accuracy": accuracy_score(g["gold"], g["pred"]),
                     "f1_macro": f1_score(g["gold"], g["pred"], average="macro", zero_division=0),
                     "n_classes_present": g["gold"].nunique()})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edges", type=int, nargs="+", default=DEFAULT_EDGES)
    args = ap.parse_args()
    edges = sorted(args.edges)

    frozen = D.load_frozen()
    if "real_tokens" not in frozen.columns:
        sys.exit("The frozen corpus has no `real_tokens` column — re-freeze with "
                 "scripts/corpus/freeze_dataset.py.")
    real = {"chunk": D.load_dataset().set_index("id")["real_tokens"],
            "text": frozen.set_index("id")["real_tokens"]}
    files = {"chunk": "_test_preds.csv", "text": "_test_text_preds.csv"}

    runs = load_runs()
    if runs.empty:
        sys.exit("No runs in results/models/runs/ yet.")

    rows = []
    for _, r in runs.iterrows():
        for unit, suffix in files.items():
            p = C.RUNS_DIR / f"{r['tag']}{suffix}"
            if not p.exists():
                print(f"  !! no {unit}-level predictions for {r['tag']}, skipped")
                continue
            preds = pd.read_csv(p, dtype=str, keep_default_na=False)
            for row in score_run(preds, real[unit], edges):
                rows.append({"tag": r["tag"], "model": r["model"], "task": r["task"],
                             "level": r["level"], "lr": r["lr"], "seed": r["seed"],
                             "unit": unit, **row})
    per_run = pd.DataFrame(rows)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(C.OUT_DIR / "length_bands_runs.csv", index=False, encoding="utf-8")

    # selected-LR cells only, mean ± sd over seeds
    keep = []
    for (m, t, l), g in per_run.groupby(["model", "task", "level"]):  # both units
        lr, _ = select_lr(runs, m, t, l)
        if lr is not None:
            keep.append(g[g["lr"] == lr])
    if not keep:
        print("No cell has a complete LR sweep yet; wrote per-run bands only.")
        return
    sel = pd.concat(keep)
    summ = (sel.groupby(["model", "task", "level", "unit", "band"], sort=False)
               .agg(n_texts=("n", "first"), n_seeds=("seed", "nunique"),
                    accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                    f1_macro_mean=("f1_macro", "mean"), f1_macro_sd=("f1_macro", "std"))
               .reset_index())
    order = ["all"] + band_labels(edges)
    summ["band"] = pd.Categorical(summ["band"], categories=order, ordered=True)
    summ = summ.sort_values(["task", "level", "model", "unit", "band"])
    summ.to_csv(C.OUT_DIR / "length_bands_summary.csv", index=False, encoding="utf-8")

    piv = summ.pivot_table(index=["task", "model", "level", "unit"], columns="band",
                           values="accuracy_mean", observed=True).round(3)
    with pd.option_context("display.width", 200):
        print("Test accuracy by real-token band (mean over seeds, selected LR):\n")
        print(piv.to_string())
    print(f"\nWrote length_bands_runs.csv and length_bands_summary.csv in {C.OUT_DIR}")


if __name__ == "__main__":
    main()
