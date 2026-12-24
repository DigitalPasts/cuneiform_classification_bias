"""
Unicode level, subword models: readings init vs mean init (appendix app:init).

For mmBERT, CAMeLBERT, and mDeBERTa on the Unicode level, compares the main grid's mean-init
runs (results/models/runs/) with the readings-init runs (results/models/init_readings/runs/),
both at the rate selected under mean init and with seeds 42-44: macro-F1 per text (mean and
sd over seeds), the paired bootstrap interval of readings minus mean (same resampling as
bootstrap_ci.py: 2,000 resamples of the test texts, seed 0, mean over seeds inside each
resample), the per-seed best epoch, and how long each seed's validation macro-F1 stayed low
(epochs before it first reached half of its best value).

Writes results/models/init_followup/compare.csv and prints it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import bootstrap_ci as B
import unicode_init as U

OUT = U.REPO / "results" / "models" / "init_followup" / "compare.csv"
LEVEL = U.LEVEL


def load(task: str, model: str, folder) -> tuple[list[pd.DataFrame], list[dict]]:
    sel = pd.read_csv(B.SEL).set_index(["model", "task", "level"])["selected_lr"]
    lr = sel[(model, task, LEVEL)]
    fs = sorted(folder.glob(f"{model}_{task}_{LEVEL}_lr{lr:.0e}_s*_test_text_preds.csv"))
    js = sorted(folder.glob(f"{model}_{task}_{LEVEL}_lr{lr:.0e}_s*.json"))
    assert len(fs) == 3 and len(js) == 3, (task, model, folder)
    return ([pd.read_csv(f, keep_default_na=False).set_index("id") for f in fs],
            [json.loads(j.read_text(encoding="utf-8")) for j in js])


def slow_epochs(curve) -> int:
    """Epochs before validation macro-F1 first reached half of its best value."""
    v = [c["val_f1_macro"] if isinstance(c, dict) else c for c in curve]
    best = max(v)
    return next(i for i, x in enumerate(v) if x >= best / 2)


def main() -> None:
    rng = np.random.default_rng(B.SEED)
    rows = []
    for task in B.TASKS:
        preds = {m: {"mean": load(task, m, B.RUN_DIR), "readings": load(task, m, U.READINGS_RUNS)}
                 for m in U.SUBWORD}
        ids = preds[U.SUBWORD[0]]["mean"][0][0].index
        gold_s = preds[U.SUBWORD[0]]["mean"][0][0]["gold"]
        labels = sorted(set(gold_s) | {p for d in preds.values() for v in d.values()
                                       for x in v[0] for p in x["pred"]})
        code = {l: i for i, l in enumerate(labels)}
        k, gold = len(labels), gold_s.map(code).to_numpy()
        idx = rng.integers(0, len(gold), size=(2000, len(gold)))
        for m in U.SUBWORD:
            res = {}
            for init in ("mean", "readings"):
                dfs, js = preds[m][init]
                arrs = [d.loc[ids, "pred"].map(code).to_numpy() for d in dfs]
                pts = [B.macro_f1(gold, a, k) for a in arrs]
                boot = sum(np.array([B.macro_f1(gold[i], a[i], k) for i in idx]) for a in arrs) / 3
                res[init] = (pts, boot, js)
            d = res["readings"][1] - res["mean"][1]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row = {"task": task, "model": m}
            for init in ("mean", "readings"):
                pts, _, js = res[init]
                row |= {f"{init}_f1": np.mean(pts), f"{init}_sd": np.std(pts, ddof=1),
                        f"{init}_min": min(pts), f"{init}_max": max(pts),
                        f"{init}_best_epochs": " ".join(str(j.get("best_epoch")) for j in js),
                        f"{init}_slow_epochs": " ".join((str(slow_epochs(j["val_curve"])) if j.get("val_curve") else "-") for j in js)}
            row |= {"diff": row["readings_f1"] - row["mean_f1"], "ci_lo": lo, "ci_hi": hi,
                    "excludes_zero": bool(lo > 0 or hi < 0)}
            rows.append(row)
        print(f"{task} done", flush=True)
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.round(3).to_string())
    print(f"Wrote {OUT.relative_to(U.REPO)}")


if __name__ == "__main__":
    main()
