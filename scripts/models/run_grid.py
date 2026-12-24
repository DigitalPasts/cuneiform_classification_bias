"""
Run the transformer grid with a learning-rate sweep + seeds, and collect the results.

Protocol (worklog §9.1; switches in config.py):
  1. SWEEP  — for each cell (SWEEP_SCOPE="per_cell") or each (model, level) on SWEEP_TASK
              ("per_level"), train once per LR in the model's `lrs`, with seed SEEDS[0].
  2. SELECT — pick the LR with the highest **VAL** macro-F1 (ties -> the earlier LR in
              `lrs`). TEST is never used for selection.
  3. SEEDS  — at the selected LR, run SEEDS[1:] (on every cell, or only SEED_CELLS).
              For "per_level", the other tasks also get a SEEDS[0] run at the chosen LR.
  4. REPORT — summary.csv = per cell at the selected LR, mean ± sd over seeds.

Resumable: a run whose `results/models/runs/<tag>.json` exists is skipped, so you can
stop/restart at any point. Models run one at a time (sweep then seeds), in the order
given; subword first is fastest and validates the pipeline.

    python scripts/models/run_grid.py --plan                       # count runs, no training
    python scripts/models/run_grid.py --models mdeberta mmbert camelbert
    python scripts/models/run_grid.py --models byt5 --phase sweep  # sweep only
    python scripts/models/run_grid.py --summary-only               # rebuild the CSVs

Epoch budget (worklog §9.5): `--epochs N --patience P` trains with a different epoch cap /
early-stopping patience and keeps everything (runs/, runs.csv, selected_lr.csv,
summary.csv, checkpoints) in results/models/e<N>_p<P>/, apart from the 10-epoch grid.
`--fixed-lrs CSV` (columns model, task, level, lr) skips the sweep and trains exactly
those cells at those LRs, for `--seeds` (default SEEDS[0]) - e.g. the epoch-budget pilot:

    python scripts/models/run_grid.py --epochs 30 --patience 5         --fixed-lrs results/models/e30_p5/pilot_lrs.csv --models mmbert

Outputs in results/models/: runs.csv (every run), selected_lr.csv, summary.csv.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C

# config.SWEEP_SCOPE as written in config.py; summaries always use it, even when
# --sweep-scope overrides the scope for planning a run (a per_cell override used to leak
# into summary.csv / selected_lr.csv and drop every cell without a per-cell sweep).
CONFIG_SCOPE = C.SWEEP_SCOPE


# ---------------------------------------------------------------------------
# Run bookkeeping (no torch needed)
# ---------------------------------------------------------------------------

def load_runs(runs_dir: Path | None = None) -> pd.DataFrame:
    runs_dir = runs_dir or C.RUNS_DIR
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs_dir.glob("*.json"))]
    return pd.DataFrame(rows)


def done(runs: pd.DataFrame, model: str, task: str, level: str, lr: float, seed: int) -> bool:
    return C.run_tag(model, task, level, lr, seed) in set(runs.get("tag", []))


def sweep_task_for(task: str) -> str:
    return task if C.SWEEP_SCOPE == "per_cell" else C.SWEEP_TASK


def _fixed_lrs() -> dict[tuple[str, str, str], tuple[float, float | None]]:
    """(model, task, level) -> (LR, old sweep val F1) from OUT_DIR/FIXED_LRS_NAME, if present."""
    p = C.OUT_DIR / C.FIXED_LRS_NAME
    if not p.exists():
        return {}
    t = pd.read_csv(p)
    return {(r.model, r.task, r.level): (float(r.lr), float(r.sweep_val_f1_macro))
            for r in t.itertuples()}


def select_lr(runs: pd.DataFrame, model: str, task: str, level: str) -> tuple[float | None, float | None]:
    """(selected LR, its val macro-F1) for a cell, or (None, None) if the sweep for it
    isn't complete. Selection uses VAL macro-F1 of the SEEDS[0] sweep runs only."""
    if C.SWEEP_SCOPE not in ("per_cell", "per_level"):
        raise ValueError(f"SWEEP_SCOPE must be per_cell or per_level, not {C.SWEEP_SCOPE!r}")
    fixed = _fixed_lrs()
    if (model, task, level) in fixed:          # frozen selection (config.FIXED_LRS_NAME)
        return fixed[(model, task, level)]
    lrs = C.MODELS[model]["lrs"]
    st = sweep_task_for(task)
    if runs.empty:
        return None, None
    by_tag = runs.set_index("tag")
    scores = []
    for lr in lrs:
        tag = C.run_tag(model, st, level, lr, C.SEEDS[0])
        if tag not in by_tag.index:
            return None, None
        scores.append(float(by_tag.loc[tag, "val_f1_macro"]))
    best = max(range(len(lrs)), key=lambda i: (scores[i], -i))   # ties -> earlier LR
    return lrs[best], scores[best]


def wants_seeds(model: str, task: str, level: str) -> bool:
    return C.SEED_CELLS is None or (model, task, level) in set(C.SEED_CELLS)


def planned_runs(models, tasks, levels, runs: pd.DataFrame) -> dict[str, list[tuple]]:
    """Runs still to do, by phase. Seed runs are listed only where the LR is known."""
    sweep, seeds, blocked = [], [], 0
    for m in models:
        lrs = C.MODELS[m]["lrs"]
        sweep_tasks = tasks if C.SWEEP_SCOPE == "per_cell" else [C.SWEEP_TASK]
        for t in sweep_tasks:
            for l in levels:
                for lr in lrs:
                    if not done(runs, m, t, l, lr, C.SEEDS[0]):
                        sweep.append((m, t, l, lr, C.SEEDS[0]))
        for t in tasks:
            for l in levels:
                lr, _ = select_lr(runs, m, t, l)
                if lr is None:
                    blocked += 1
                    continue
                need = [C.SEEDS[0]] + (C.SEEDS[1:] if wants_seeds(m, t, l) else [])
                for s in need:
                    if not done(runs, m, t, l, lr, s):
                        seeds.append((m, t, l, lr, s))
    return {"sweep": sweep, "seeds": seeds, "blocked_cells": blocked}


def full_grid_size(models, tasks, levels) -> dict[str, int]:
    """Total runs the protocol needs from scratch (for budgeting)."""
    n_sweep = n_seed = 0
    for m in models:
        nl = len(C.MODELS[m]["lrs"])
        sweep_tasks = len(tasks) if C.SWEEP_SCOPE == "per_cell" else 1
        n_sweep += sweep_tasks * len(levels) * nl
        for t in tasks:
            for l in levels:
                extra = len(C.SEEDS) - 1 if wants_seeds(m, t, l) else 0
                # per_level: non-sweep tasks need their own SEEDS[0] run at the chosen LR
                if C.SWEEP_SCOPE == "per_level" and t != C.SWEEP_TASK:
                    extra += 1
                n_seed += extra
    return {"sweep_runs": n_sweep, "seed_runs": n_seed, "total_runs": n_sweep + n_seed}


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

# unit (chunk)-level, then text-level (chunk probabilities averaged per text, §2b)
METRICS = ["test_accuracy", "test_f1_macro", "test_f1_weighted", "val_f1_macro",
           "test_text_accuracy", "test_text_f1_macro", "test_text_f1_weighted",
           "val_text_f1_macro"]


def summarize(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(selected_lr table, per-cell summary at the selected LR, mean ± sd over seeds)."""
    if runs.empty:
        return pd.DataFrame(), pd.DataFrame()
    sel_rows, summ_rows = [], []
    for (m, t, l), cell in runs.groupby(["model", "task", "level"]):
        lr, val = select_lr(runs, m, t, l)
        sel_rows.append({"model": m, "task": t, "level": l, "selected_lr": lr,
                         "sweep_val_f1_macro": val, "sweep_scope": C.SWEEP_SCOPE,
                         "sweep_task": sweep_task_for(t)})
        if lr is None:
            continue
        at = cell[cell["lr"] == lr]
        if at.empty:
            # the LR is chosen but this cell has runs only at other LRs so far (e.g. pilot
            # runs at a different LR in a budget folder): nothing to summarise yet
            continue
        row = {"model": m, "family": at["family"].iloc[0], "task": t, "level": l,
               "lr": lr, "n_seeds": len(at), "seeds": " ".join(map(str, sorted(at["seed"])))}
        for k in METRICS:
            if k in at:
                row[f"{k}_mean"] = at[k].mean()
                row[f"{k}_sd"] = at[k].std(ddof=1) if len(at) > 1 else float("nan")
        # cost: the seed runs at the chosen LR, and everything spent on this cell
        for k in ("wall_clock_s", "gpu_energy_wh"):
            if k in cell:
                row[f"{k}_selected_runs"] = at[k].sum(min_count=1)
                row[f"{k}_all_runs"] = cell[k].sum(min_count=1)
        row["n_runs_all"] = len(cell)
        summ_rows.append(row)
    sel = pd.DataFrame(sel_rows).sort_values(["model", "task", "level"])
    summ = pd.DataFrame(summ_rows)
    if not summ.empty:
        summ = summ.sort_values(["task", "level", "model"])
    return sel, summ


def write_summary() -> None:
    planning_scope, C.SWEEP_SCOPE = C.SWEEP_SCOPE, CONFIG_SCOPE
    try:
        _write_summary()
    finally:
        C.SWEEP_SCOPE = planning_scope


def _write_summary() -> None:
    runs = load_runs()
    if runs.empty:
        print("No runs yet.")
        return
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs.sort_values("tag").to_csv(C.OUT_DIR / "runs.csv", index=False, encoding="utf-8")
    sel, summ = summarize(runs)
    sel.to_csv(C.OUT_DIR / "selected_lr.csv", index=False, encoding="utf-8")
    summ.to_csv(C.OUT_DIR / "summary.csv", index=False, encoding="utf-8")
    if not summ.empty:
        show = ["model", "task", "level", "lr", "n_seeds",
                "test_accuracy_mean", "test_f1_macro_mean", "test_f1_macro_sd",
                "test_text_accuracy_mean", "test_text_f1_macro_mean"]
        view = summ[[c for c in show if c in summ]].copy()
        view["lr"] = view["lr"].map("{:.0e}".format)   # 2e-05, not 0.000
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(view.to_string(index=False))
    print(f"\nWrote runs.csv ({len(runs)} runs), selected_lr.csv, summary.csv "
          f"({len(summ)} cells) in {C.OUT_DIR}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _run(model, task, level, lr, seed) -> None:
    from train import train_one   # imported lazily so --plan/--summary-only need no torch
    tag = C.run_tag(model, task, level, lr, seed)
    print(f"---- {tag} ----", flush=True)
    try:
        train_one(model, task, level, lr, seed)
    except Exception:
        print(f"!! FAILED {tag}:\n{traceback.format_exc()}", flush=True)
    finally:
        # Release this run's GPU memory before the next one: CANINE's second grid run
        # started on top of the first's leftovers and spilled past 24 GB (2026-11-29).
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def set_budget(epochs: int | None, patience: int | None,
               extra_lrs: list[float] | None = None) -> None:
    """Override the epoch cap / patience and move all outputs to their own folder
    (results/models/e<N>_p<P>/), so the 10-epoch grid's files are never touched.
    `extra_lrs` widen every model's sweep for this budget only; they are stored in the
    folder's budget.json, so later calls (--summary-only, resumes) select over the same
    LRs without repeating the flag."""
    if epochs is None and patience is None:
        if extra_lrs:
            sys.exit("--extra-lrs needs --epochs/--patience: it would change the LR "
                     "selection of the 10-epoch grid in results/models/")
        return
    base = C.OUT_DIR
    C.EPOCHS = epochs if epochs is not None else C.EPOCHS
    C.EARLY_STOP_PATIENCE = patience if patience is not None else C.EARLY_STOP_PATIENCE
    C.OUT_DIR = base / f"e{C.EPOCHS}_p{C.EARLY_STOP_PATIENCE}"
    C.RUNS_DIR = C.OUT_DIR / "runs"
    assert C.OUT_DIR != base and C.RUNS_DIR.parent != base
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = C.OUT_DIR / "budget.json"
    meta = (json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists()
            else {"epochs": C.EPOCHS, "patience": C.EARLY_STOP_PATIENCE, "extra_lrs": []})
    if extra_lrs:
        meta["extra_lrs"] = sorted(set(meta["extra_lrs"]) | set(extra_lrs))
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for spec in C.MODELS.values():   # ascending, so ties still go to the lower LR
        spec["lrs"] = sorted(set(spec["lrs"]) | set(meta["extra_lrs"]))


def set_init(init: str | None) -> None:
    """Embedding-initialization follow-up (2026-12-23): set config.EMB_INIT, save the
    embeddings (config.SAVE_EMB), and move all outputs to results/models/init_<init>/,
    so the main grid's files are never touched. The frozen LR table is copied there, so
    summaries select the same LRs as the main grid."""
    if init is None:
        return
    base = C.OUT_DIR
    C.EMB_INIT, C.SAVE_EMB = init, True
    C.OUT_DIR = base / f"init_{init}"
    C.RUNS_DIR = C.OUT_DIR / "runs"
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    src, dst = base / C.FIXED_LRS_NAME, C.OUT_DIR / C.FIXED_LRS_NAME
    if src.exists() and not dst.exists():
        shutil.copyfile(src, dst)


def fixed_lr_runs(csv: Path, models, tasks, levels, seeds) -> list[tuple]:
    """Runs still to do for a fixed (model, task, level) -> LR list (no sweep)."""
    want = pd.read_csv(csv)
    runs = load_runs()
    todo = []
    for _, r in want.iterrows():
        if r["model"] in models and r["task"] in tasks and r["level"] in levels:
            for s in seeds:
                if not done(runs, r["model"], r["task"], r["level"], float(r["lr"]), s):
                    todo.append((r["model"], r["task"], r["level"], float(r["lr"]), s))
    return todo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=C.TASKS)
    ap.add_argument("--levels", nargs="*", default=list(C.LEVELS))
    ap.add_argument("--phase", choices=["all", "sweep", "seeds"], default="all")
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--plan", action="store_true", help="print what would run; no training")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--sweep-scope", choices=["per_cell", "per_level"], default=None,
                    help="override config.SWEEP_SCOPE for this invocation, e.g. a per-cell "
                         "follow-up sweep on one model/task after a per_level grid "
                         "(existing runs are reused; summaries always use config.SWEEP_SCOPE)")
    ap.add_argument("--epochs", type=int, default=None,
                    help=f"epoch cap (default config.EPOCHS={C.EPOCHS}); with --patience, "
                         "outputs go to results/models/e<N>_p<P>/")
    ap.add_argument("--patience", type=int, default=None,
                    help=f"early-stopping patience (default {C.EARLY_STOP_PATIENCE})")
    ap.add_argument("--fixed-lrs", type=Path, default=None,
                    help="CSV model,task,level,lr: train exactly these cells, no sweep")
    ap.add_argument("--seeds", nargs="*", type=int, default=None,
                    help="seeds for --fixed-lrs (default: SEEDS[0] only)")
    ap.add_argument("--extra-lrs", nargs="*", type=float, default=None,
                    help="add these LRs to every model's sweep, for the --epochs/--patience "
                         "budget only (remembered in its budget.json)")
    ap.add_argument("--init", choices=["mean", "readings"], default=None,
                    help="embedding initialization of the added tokens (config.EMB_INIT); "
                         "saves the embeddings and writes to results/models/init_<init>/")
    args = ap.parse_args()
    if args.sweep_scope:
        C.SWEEP_SCOPE = args.sweep_scope
    if args.init and (args.epochs is not None or args.patience is not None):
        sys.exit("--init cannot be combined with --epochs/--patience (both move OUT_DIR)")
    set_budget(args.epochs, args.patience, args.extra_lrs)
    set_init(args.init)

    if args.summary_only:
        write_summary()
        return

    models = args.models or [m for m, s in C.MODELS.items()
                             if args.include_optional or not s.get("optional")]
    unknown = [m for m in models if m not in C.MODELS]
    if unknown:
        sys.exit(f"Unknown model(s) {unknown}; choose from {list(C.MODELS)}")

    if args.fixed_lrs is not None:
        todo = fixed_lr_runs(args.fixed_lrs, models, args.tasks, args.levels,
                             args.seeds or [C.SEEDS[0]])
        print(f"Fixed-LR runs from {args.fixed_lrs}: {len(todo)} to do; epochs {C.EPOCHS}, "
              f"patience {C.EARLY_STOP_PATIENCE}; out {C.OUT_DIR}", flush=True)
        if args.plan:
            print("\n".join(C.run_tag(*t) for t in todo))
            return
        for run in todo:
            _run(*run)
            write_summary()
        return

    if args.plan:
        size = full_grid_size(models, args.tasks, args.levels)
        todo = planned_runs(models, args.tasks, args.levels, load_runs())
        print(f"Protocol: SWEEP_SCOPE={C.SWEEP_SCOPE}"
              + (f" (on {C.SWEEP_TASK})" if C.SWEEP_SCOPE == "per_level" else "")
              + f", seeds={C.SEEDS}, extra seeds on "
              + ("every cell" if C.SEED_CELLS is None else f"{len(C.SEED_CELLS)} cells"))
        print(f"Full grid from scratch: {size['sweep_runs']} sweep + {size['seed_runs']} "
              f"seed runs = {size['total_runs']} runs")
        for m in models:
            n = full_grid_size([m], args.tasks, args.levels)["total_runs"]
            print(f"  {m:10} {n:4} runs  (lrs={C.MODELS[m]['lrs']})")
        print(f"Still to do now: {len(todo['sweep'])} sweep runs, {len(todo['seeds'])} seed "
              f"runs; {todo['blocked_cells']} cell(s) wait for their sweep to finish")
        return

    print(f"Models {models} × tasks {args.tasks} × levels {args.levels}; "
          f"device {C.get_device()}; phase {args.phase}; epochs {C.EPOCHS}, "
          f"patience {C.EARLY_STOP_PATIENCE}; out {C.OUT_DIR}\n", flush=True)
    from importlib.metadata import version as _pkg_version
    from train import _version_ok
    tf_version = _pkg_version("transformers")
    for m in models:
        need = C.MODELS[m].get("transformers")
        if need and not _version_ok(tf_version, need):
            print(f"## SKIPPING {m}: needs transformers {need}, this env has {tf_version} "
                  f"— run it from its own env (MODEL_GRID_GUIDE.md).", flush=True)
            continue
        if args.phase in ("all", "sweep"):
            for run in planned_runs([m], args.tasks, args.levels, load_runs())["sweep"]:
                _run(*run)
                write_summary()
        if args.phase in ("all", "seeds"):
            for run in planned_runs([m], args.tasks, args.levels, load_runs())["seeds"]:
                _run(*run)
                write_summary()
    write_summary()


if __name__ == "__main__":
    main()
