"""
Label information per word, estimated on unseen texts (check of Table tab:mi and Table
tab:project-controls; Appendix app:heldout-information).

level_information.py uses plug-in estimates minus a permutation mean. This script
estimates the same quantities without a permutation: the label distribution of each word
is learned from the task's TRAINING texts and scored on the words of its TEST texts, so
memorized rare words earn nothing. With CE = cross-entropy in bits per word,
    I(Y; W_l)          ~ CE(y) - CE(y | w_l)
    I(Y; W_b | W_a)    ~ CE(y | w_a) - CE(y | w_a, w_b)
and the same with the project first in the chain. Each distribution backs off to the one
before it in the chain, p(y|ctx) = (n(ctx,y) + alpha * p_prev(y)) / (n(ctx) + alpha), where
n counts training TEXTS, and alpha is chosen on the validation texts. The estimates are
lower bounds that depend on this estimator. 95% intervals: bootstrap over test texts.

    PYTHONUTF8=1 python scripts/analysis/heldout_information.py

Output: results/information/heldout_information.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
import level_information as LI

ALPHAS = (.03, .1, .3, 1, 3, 10, 30, 100)
PAIRS = [("tr", "norm"), ("norm", "tr"), ("uni", "tr"), ("uni", "norm"), ("lem", "norm")]
B = 1000


def run_task(task: str, pos: pd.DataFrame, df: pd.DataFrame) -> list[dict]:
    split = df[f"split_{task}"]
    d = df[split.isin(["train", "val", "test"])].reset_index(drop=True)
    p = pos[pos["id"].isin(set(d["id"]))]
    text = pd.Series(np.arange(len(d)), index=d["id"].values).loc[p["id"].values].values
    y_text = pd.factorize(d[LI.TASKS[task]])[0]
    K = y_text.max() + 1
    part = d[f"split_{task}"].values[text]
    train, val, test = (np.flatnonzero(part == s) for s in ("train", "val", "test"))
    ev = np.concatenate([val, test])
    y = y_text[text]
    prior = np.bincount(y[train], minlength=K) / len(train)

    def losses(contexts: list[np.ndarray]) -> np.ndarray:
        """-log2 p(y | contexts) of every test word, backing off along `contexts`."""
        prob = np.tile(prior, (len(ev), 1)).astype(np.float32)
        for ctx in contexts:
            c = np.unique(ctx, return_inverse=True)[1].astype(np.int64)
            seen = np.unique(c[train] * len(d) + text[train])      # one count per text
            n = np.bincount((seen // len(d)) * K + y_text[seen % len(d)],
                            minlength=(c.max() + 1) * K).reshape(-1, K).astype(np.float32)
            n = n[c[ev]]
            tot = n.sum(1, keepdims=True)
            cands = ((n + a * prob) / (tot + a) for a in ALPHAS)
            prob = min(cands, key=lambda q: -np.log2(q[np.arange(len(val)), y[val]]).mean())
        return -np.log2(prob[np.arange(len(val), len(ev)), y[test]])

    W = {LI.SHORT[lv]: p[lv].values for lv in LI.LEVELS}
    P = pd.factorize(d["project"])[0][text].astype(np.int64)
    J = LI._joint
    ce = {"": losses([]), "P": losses([P])}
    for a in W:
        ce[a] = losses([W[a]])
        ce["P," + a] = losses([P, J(P, W[a])])
    q = {f"I(Y;{a})": ce[""] - ce[a] for a in W}
    q["I(Y;norm)-I(Y;tr)"] = ce["tr"] - ce["norm"]
    q["I(Y;uni)-I(Y;tr)"] = ce["tr"] - ce["uni"]
    for a, b in PAIRS:
        q[f"I(Y;{b}|{a})"] = ce[a] - losses([W[a], J(W[a], W[b])])
    q |= {f"I(Y;{a}|P)": ce["P"] - ce["P," + a] for a in W}
    for a, b in PAIRS[:2]:
        q[f"I(Y;{b}|{a},P)"] = ce["P," + a] - losses([P, J(P, W[a]), J(P, W[a], W[b])])

    texts, inv = np.unique(text[test], return_inverse=True)
    size = np.bincount(inv)
    draws = np.random.default_rng(0).multinomial(len(texts), np.full(len(texts), 1 / len(texts)), B)
    rows = []
    for k, v in q.items():
        boot = (draws @ np.bincount(inv, weights=v)) / (draws @ size)
        rows.append({"task": task, "quantity": k, "bits": v.mean(),
                     "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                     "n_tokens": len(test), "n_texts": len(texts), "B": B})
    return rows


def main() -> None:
    df = pd.read_parquet(LI.FROZEN)
    pos, _ = LI.aligned_positions(df)
    out = Parallel(n_jobs=3)(delayed(run_task)(t, pos, df) for t in LI.TASKS)
    r = pd.DataFrame([x for rows in out for x in rows])
    r.to_csv(LI.OUT_DIR / "heldout_information.csv", index=False, encoding="utf-8")
    r["s"] = [f"{b:.3f} [{lo:.3f}, {hi:.3f}]" for b, lo, hi in zip(r.bits, r.ci_lo, r.ci_hi)]
    print(r.pivot(index="quantity", columns="task", values="s").to_string())


if __name__ == "__main__":
    main()
