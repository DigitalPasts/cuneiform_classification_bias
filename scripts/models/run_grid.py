"""
Run the full grid (model × word-level × task) and collect one summary table.

Resumable: a cell whose `results/models/<tag>.json` already exists is skipped, so you
can stop/restart, or split the grid across machines/sessions. Optional models (XLM-R)
are skipped unless `--include-optional`.

    # everything (default models × 4 levels × 3 tasks):
    PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/models/run_grid.py
    # a slice (e.g. just CANINE + ByT5 on genre):
    python scripts/models/run_grid.py --models canine byt5 --tasks genre
    # rebuild the summary from existing per-cell JSONs without training:
    python scripts/models/run_grid.py --summary-only

Order matters for laptop sanity: subword models first (fastest, validate the pipeline),
then CANINE, then ByT5 (heaviest). Run tokenizer_audit.py first.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C


def collect_summary() -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(C.OUT_DIR.glob("*.json")) if p.name != "summary.json"]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    front = [c for c in ("model", "family", "task", "level", "test_accuracy",
                         "test_f1_macro", "test_f1_weighted") if c in df.columns]
    return df[front + [c for c in df.columns if c not in front]].sort_values(
        ["task", "level", "model"])


def write_summary() -> None:
    df = collect_summary()
    if df.empty:
        print("No per-cell results yet.")
        return
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT_DIR / "summary.csv", index=False, encoding="utf-8")
    show = [c for c in ("model", "task", "level", "test_accuracy", "test_f1_macro") if c in df]
    with pd.option_context("display.width", 200):
        print(df[show].to_string(index=False))
    print(f"\nWrote {C.OUT_DIR / 'summary.csv'}  ({len(df)} cells)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=C.TASKS)
    ap.add_argument("--levels", nargs="*", default=list(C.LEVELS))
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    if args.summary_only:
        write_summary()
        return

    models = args.models or [m for m, s in C.MODELS.items()
                             if args.include_optional or not s.get("optional")]
    from train import train_one   # imported here so --summary-only needs no torch

    todo = [(m, t, l) for m in models for t in args.tasks for l in args.levels]
    print(f"Grid: {len(todo)} cells ({len(models)} models × {len(args.tasks)} tasks × "
          f"{len(args.levels)} levels). Device: {C.get_device()}\n")
    for m, t, l in todo:
        tag = f"{m}_{t}_{l}"
        if (C.OUT_DIR / f"{tag}.json").exists():
            print(f"skip (done): {tag}")
            continue
        print(f"---- {tag} ----")
        try:
            train_one(m, t, l)
        except Exception:
            print(f"!! FAILED {tag}:\n{traceback.format_exc()}")
        write_summary()   # refresh after each cell so partial progress is saved

    write_summary()


if __name__ == "__main__":
    main()
