"""
Which Unicode runs of the subword models the paper reports.

The main grid (results/models/runs/) initialized every added token to the mean of the
pretrained embeddings. On the Unicode level, the paper now reports the subword models
(mmBERT, CAMeLBERT, mDeBERTa) with each cuneiform sign initialized from its readings
(results/models/init_readings/runs/, run_grid.py --init readings), at the learning rate
selected under mean initialization (same LR, same seeds, same file names). The mean-init
runs are discussed in an appendix.

Set UNICODE_INIT=mean in the environment to reproduce the earlier (mean-init) outputs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
INIT = os.environ.get("UNICODE_INIT", "readings")
assert INIT in ("readings", "mean"), INIT
SUBWORD = ("mmbert", "camelbert", "mdeberta")
LEVEL = "unseg_unicode"
READINGS_RUNS = REPO / "results" / "models" / "init_readings" / "runs"


def swapped(model: str, level: str) -> bool:
    """True if this cell is reported from the readings-init runs."""
    return INIT == "readings" and model in SUBWORD and level == LEVEL


def run_dir(model: str, level: str, default: Path) -> Path:
    """Folder holding the reported runs (json, *_test_text_preds.csv) of a cell."""
    return READINGS_RUNS if swapped(model, level) else default


def readings_runs() -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(READINGS_RUNS.glob("*.json"))]
    return pd.DataFrame(rows)


def swap_runs(runs: pd.DataFrame, keep_sweep: bool = False) -> pd.DataFrame:
    """Main-grid runs with the subword Unicode cells replaced by the readings runs.

    The mean-init runs at the LR the readings runs use are dropped. keep_sweep=False also
    drops the mean-init runs at the other LRs of the genre sweep, so that LR selection on
    the result can only return the readings LR; keep_sweep=True keeps them (cost totals:
    the sweep was spent under mean init and set the rate the readings runs reuse).
    """
    if INIT != "readings":
        return runs
    rd = readings_runs()
    rd = rd[[c for c in rd.columns if c in runs.columns]]
    cell = runs["model"].isin(SUBWORD) & (runs["level"] == LEVEL)
    if keep_sweep:
        lrs = rd.groupby("model")["lr"].first()
        drop = cell & (runs["lr"] == runs["model"].map(lrs))
    else:
        drop = cell
    return pd.concat([runs[~drop], rd], ignore_index=True)
