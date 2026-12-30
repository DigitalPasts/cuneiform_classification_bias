"""
Checks on the saved test predictions (no training):

1. accuracy_vs_majority.csv   the best model of each task, and LR at the same level, against
   the project-majority baselines: accuracy on all test texts and on the texts whose label
   differs from their project's majority label (the sub-project baseline scores 0 there), and
   the paired difference from the sub-project and umbrella baselines in macro-F1 and accuracy.
2. unicode_lead.csv           how much of each encoder's macro-F1 lead over LR on the
   transliteration is lost on Unicode: (enc - LR on translit.) - (enc - LR on Unicode).
3. missing_classes.csv        how often a bootstrap resample of the test texts lacks a class.

95% intervals: 2,000 bootstrap resamples of the test texts, mean over seeds (as in
bootstrap_ci.py). Outputs in results/bootstrap/.

    PYTHONUTF8=1 python scripts/analysis/prediction_checks.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import bootstrap_ci as BC
from project_controls import BEST, LI

B = 2000
ENC = BC.MODELS[2:]


def run_task(task: str) -> tuple[list[dict], list[dict], dict]:
    ids, gold, systems, k = BC.load_task(task)
    d = pd.read_parquet(LI.FROZEN, columns=["id", "project", "umbrella", LI.TASKS[task],
                                            f"split_{task}"]).set_index("id")
    col = LI.TASKS[task]
    tr = d[d[f"split_{task}"] == "train"]
    code = dict(zip(d.loc[ids, col], gold))
    base = {}
    for unit in ("project", "umbrella"):
        maj = tr.groupby(unit)[col].agg(lambda x: x.value_counts().idxmax())
        lab = d.loc[ids, unit].map(maj).fillna(tr[col].value_counts().idxmax())
        base[unit] = lab.map(code).fillna(k).astype(int).to_numpy()     # k: label not in the test set
    differs = base["project"] != gold
    n = len(gold)
    idx = np.random.default_rng(BC.SEED).integers(0, n, size=(B, n))
    f1 = lambda p, i: BC.macro_f1(gold[i], p[i], k + 1)
    acc = lambda p, i: (p[i] == gold[i]).mean()
    everything = np.arange(n)

    def row(name, unit_model, fn):
        boot = np.array([fn(i) for i in idx])
        return {"task": task, **unit_model, "measure": name, "value": fn(everything),
                "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5)}

    rows = []
    best_model, level = BEST[task]
    for m in (best_model, "lr"):
        P, who = systems[(m, level)], {"model": m, "level": level}
        mean = lambda fn: (lambda i: np.mean([fn(p, i) for p in P]))
        rows.append(row("accuracy", who, mean(acc)))
        rows.append(row("accuracy_label_differs_from_project_majority", who,
                        mean(lambda p, i: (p[i] == gold[i])[differs[i]].mean())))
        for unit, b in base.items():
            rows.append(row(f"f1_macro_minus_{unit}_majority", who,
                            lambda i, b=b: mean(f1)(i) - f1(b, i)))
            rows.append(row(f"accuracy_minus_{unit}_majority", who,
                            lambda i, b=b: mean(acc)(i) - acc(b, i)))
    best_acc = max((np.mean([acc(p, everything) for p in P]), *key) for key, P in systems.items())
    rows.append({"task": task, "model": best_acc[1], "level": best_acc[2],
                 "measure": "highest_accuracy_of_all_systems", "value": best_acc[0]})

    tr_lv, un_lv = "transliteration", "unseg_unicode"
    drop = {m: np.array([np.mean([f1(p, i) for p in systems[(m, tr_lv)]])
                         - np.mean([f1(p, i) for p in systems[(m, un_lv)]])
                         for i in [everything, *idx]]) for m in ["lr", *ENC]}
    lead = {m: drop[m] - drop["lr"] for m in ENC}
    lead["mean_of_encoders"] = np.mean([lead[m] for m in ENC], axis=0)
    lead_rows = [{"task": task, "model": m, "lead_lost_on_unicode": v[0],
                  "ci_lo": np.percentile(v[1:], 2.5), "ci_hi": np.percentile(v[1:], 97.5)}
                 for m, v in lead.items()]

    n_cls = len(set(gold))
    missing = np.array([n_cls - len(set(gold[i])) for i in idx])
    size = np.bincount(gold)
    miss = {"task": task, "n_classes": n_cls, "smallest_class_test_texts": size[size > 0].min(),
            "share_of_resamples_missing_a_class": (missing > 0).mean(),
            "mean_classes_missing": missing.mean()}
    return rows, lead_rows, miss


def main() -> None:
    res = Parallel(n_jobs=3)(delayed(run_task)(t) for t in BC.TASKS)
    for name, rows in (("accuracy_vs_majority", [r for x in res for r in x[0]]),
                       ("unicode_lead", [r for x in res for r in x[1]]),
                       ("missing_classes", [x[2] for x in res])):
        t = pd.DataFrame(rows)
        t.to_csv(BC.OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n" + t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
