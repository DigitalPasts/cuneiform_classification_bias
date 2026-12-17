"""
Per-cell LR selection for a follow-up sweep (e.g. mDeBERTa on provenance, worklog §9.4).

The main grid freezes every cell's LR in results/models/fixed_lrs.csv (selected on genre).
After `run_grid.py --models M --tasks T --sweep-scope per_cell --phase sweep` has trained
seed 42 at every LR of M on task T, this script selects each level's LR on T's own
validation macro-F1 (ties -> lower LR, as in run_grid.select_lr) and writes a CSV that
`run_grid.py --fixed-lrs <csv> --seeds 43 44` can train. The main summary is unchanged.

    PYTHONUTF8=1 python scripts/models/percell_select.py --model mdeberta --task provenance
"""
from __future__ import annotations

import argparse

import pandas as pd

import config as C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    args = ap.parse_args()
    runs = pd.read_csv(C.OUT_DIR / "runs.csv")
    fixed = pd.read_csv(C.OUT_DIR / C.FIXED_LRS_NAME).set_index(["model", "task", "level"])["lr"]
    lrs = C.MODELS[args.model]["lrs"]
    rows = []
    for level in C.LEVELS:
        r = runs[(runs.model == args.model) & (runs.task == args.task) & (runs.level == level)
                 & (runs.seed == C.SEEDS[0])]
        scores = []
        for lr in lrs:
            hit = r[pd.Series(r["lr"]).map(lambda x: abs(x - lr) < 1e-12)]
            if hit.empty:
                raise SystemExit(f"missing sweep run {args.model} {args.task} {level} lr={lr}")
            scores.append(float(hit["val_f1_macro"].iloc[0]))
        best = max(range(len(lrs)), key=lambda i: (scores[i], -i))
        old = float(fixed[(args.model, args.task, level)])
        print(f"{level:16} " + " / ".join(f"{lr:.0e}:{s:.3f}" for lr, s in zip(lrs, scores))
              + f"  -> {lrs[best]:.0e} (genre-selected {old:.0e})")
        rows.append({"model": args.model, "task": args.task, "level": level,
                     "lr": lrs[best], "sweep_val_f1_macro": scores[best], "genre_lr": old})
    out = C.OUT_DIR / f"percell_lrs_{args.model}_{args.task}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
