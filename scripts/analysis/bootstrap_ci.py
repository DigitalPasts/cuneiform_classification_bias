"""
Test-sampling uncertainty of the main results: paired bootstrap over test texts.

For every task, the test texts are resampled with replacement (B times; the SAME
resamples for every system, so comparisons are paired). For each resample we compute
macro-F1 per text (sklearn semantics: averaged over the labels present in gold or
predictions) of every system:
  - transformers: each of the three seeds at the selected learning rate, then the mean
    over seeds (the number reported in the main table);
  - NB / LR: their single deterministic run.

Outputs (results/bootstrap/):
  model_ci.csv   one row per (task, level, model): point estimate (= main table),
                 95% percentile CI, CI width, and the range over seeds, so test-sampling
                 uncertainty can be set against seed variance.
  paired.csv     paired differences for all model pairs within (task, level) and all
                 level pairs within (task, model): mean difference, 95% CI, and the share
                 of resamples in which the first is better.

    PYTHONUTF8=1 python scripts/analysis/bootstrap_ci.py [--B 2000]
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import unicode_init as U  # Unicode subword runs: readings init (see unicode_init.py)

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
RUN_DIR = REPO / "results" / "models" / "runs"
BASE_DIR = REPO / "results" / "baselines" / "chunked" / "preds"
SEL = REPO / "results" / "models" / "selected_lr.csv"
MAIN = REPO / "results" / "results_all.csv"
OUT = REPO / "results" / "bootstrap"
MODELS = ["nb", "lr", "mmbert", "camelbert", "mdeberta", "canine", "byt5"]
LEVELS = ["transliteration", "lemmatization", "normalization", "unseg_unicode"]
TASKS = ["genre", "provenance", "period"]
SEED = 0


def macro_f1(gold: np.ndarray, pred: np.ndarray, k: int) -> float:
    """Macro-F1 over labels present in gold or pred (sklearn default, zero_division=0)."""
    cm = np.bincount(gold * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    present = (cm.sum(0) + cm.sum(1)) > 0
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[present].mean())


def load_task(task: str) -> tuple[pd.Index, np.ndarray, dict[tuple[str, str], list[np.ndarray]], int]:
    sel = pd.read_csv(SEL).set_index(["model", "task", "level"])["selected_lr"]
    gold, systems, labels = None, {}, None
    raw = {}
    for m in MODELS:
        for lv in LEVELS:
            if m in ("nb", "lr"):
                fs = [BASE_DIR / f"{m}_{task}_{lv}_test_text_preds.csv"]
            else:
                lr = sel[(m, task, lv)]
                fs = sorted(U.run_dir(m, lv, RUN_DIR).glob(f"{m}_{task}_{lv}_lr{lr:.0e}_s*_test_text_preds.csv"))
                assert len(fs) == 3, (m, task, lv, fs)
            raw[(m, lv)] = [pd.read_csv(f, keep_default_na=False).set_index("id") for f in fs]
    first = raw[("lr", "transliteration")][0]
    ids = first.index
    gold_s = first["gold"]
    labels = sorted(set(gold_s) | {p for v in raw.values() for d in v for p in d["pred"]})
    code = {l: i for i, l in enumerate(labels)}
    gold = gold_s.map(code).to_numpy()
    for key, dfs in raw.items():
        arrs = []
        for d in dfs:
            assert set(d.index) == set(ids), key
            assert (d.loc[ids, "gold"] == gold_s).all(), key
            arrs.append(d.loc[ids, "pred"].map(code).to_numpy())
        systems[key] = arrs
    return ids, gold, systems, len(labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    main_tab = pd.read_csv(MAIN)
    main_tab = main_tab[main_tab.unit == "text"].set_index(["task", "level", "model"])["f1_macro"]
    rng = np.random.default_rng(SEED)
    ci_rows, pair_rows = [], []
    for task in TASKS:
        ids, gold, systems, k = load_task(task)
        n = len(gold)
        idx = rng.integers(0, n, size=(a.B, n))
        # F1 matrix: system -> (B,) array of mean-over-seeds macro-F1
        boot, point, seeds = {}, {}, {}
        for key, arrs in systems.items():
            per_seed_point = [macro_f1(gold, p, k) for p in arrs]
            point[key] = float(np.mean(per_seed_point))
            seeds[key] = per_seed_point
            b = np.zeros(a.B)
            for p in arrs:
                b += np.array([macro_f1(gold[i], p[i], k) for i in idx])
            boot[key] = b / len(arrs)
        for (m, lv), b in boot.items():
            lo, hi = np.percentile(b, [2.5, 97.5])
            ref = main_tab.get((task, lv, m), np.nan)
            ci_rows.append({"task": task, "level": lv, "model": m, "n_test": n,
                            "f1_macro": point[(m, lv)], "main_table": ref,
                            "ci_lo": lo, "ci_hi": hi, "ci_width": hi - lo,
                            "seed_min": min(seeds[(m, lv)]), "seed_max": max(seeds[(m, lv)]),
                            "seed_range": max(seeds[(m, lv)]) - min(seeds[(m, lv)]),
                            "n_seeds": len(seeds[(m, lv)])})
        def add(kind, a_key, b_key, group):
            d = boot[a_key] - boot[b_key]
            lo, hi = np.percentile(d, [2.5, 97.5])
            pair_rows.append({"task": task, "kind": kind, **group,
                              "a": a_key[0] if kind == "model" else a_key[1],
                              "b": b_key[0] if kind == "model" else b_key[1],
                              "diff": point[a_key] - point[b_key], "ci_lo": lo, "ci_hi": hi,
                              "p_a_better": float((d > 0).mean()),
                              "excludes_zero": bool(lo > 0 or hi < 0)})
        for lv in LEVELS:
            for ma, mb in itertools.combinations(MODELS, 2):
                add("model", (ma, lv), (mb, lv), {"level": lv, "model": ""})
        for m in MODELS:
            for la, lb in itertools.combinations(LEVELS, 2):
                add("level", (m, la), (m, lb), {"level": "", "model": m})
        print(f"{task}: n={n}, {len(systems)} systems", flush=True)
    ci = pd.DataFrame(ci_rows)
    pr = pd.DataFrame(pair_rows)
    ci.to_csv(OUT / "model_ci.csv", index=False)
    pr.to_csv(OUT / "paired.csv", index=False)
    chk = (ci.f1_macro - ci.main_table).abs().max()
    print(f"max |point - main table| = {chk:.2e}")
    enc = ci[~ci.model.isin(["nb", "lr"])]
    print("median CI width (transformers):", enc.groupby("task").ci_width.median().round(3).to_dict())
    print("median seed range (transformers):", enc.groupby("task").seed_range.median().round(3).to_dict())


if __name__ == "__main__":
    main()
