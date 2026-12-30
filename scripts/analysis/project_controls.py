"""
Project controls for the label measurements (reviewer requests, paper §4.1-4.2).

1. Permutation-corrected class-project dependence. project_overlap.py reports the
   plug-in I(P;Y)/H(Y) over texts; with ~120 projects and up to 28 classes the plug-in
   is biased upward. Here labels are shuffled across texts (K times) and the mean
   I(P;Y) under shuffling is subtracted.

2. Label information beyond the project, per word (aligned positions of the task's
   train texts, as in level_information.py):
     I(Y; W_l | P)          label information in one word that the project does not give
     I(Y; W_b | W_a, P)     label information level b adds beyond level a and the project
   The permutation baseline of I(Y; W_l | P) shuffles labels WITHIN each project (keeps
   the P-Y dependence and the vocabulary; breaks only the link between words and labels
   beyond the project). That of I(Y; W_b | W_a, P) shuffles them among the texts of a
   project that share the word w_a (level_information.local_cmi). P = ORACC sub-project (`project`), and the umbrella.

3. Project-majority baseline: each test text gets the majority label of its project's
   training texts (the overall training majority if the project has no training texts).
   Text-level accuracy and macro-F1 on each task's test split, the texts of Table 2,
   and a paired bootstrap of the best model of each task against it.

    PYTHONUTF8=1 python scripts/analysis/project_controls.py [--perms 20]

Outputs in results/information/: project_label_dependence_perm.csv,
label_information_given_project.csv, project_majority_baseline.csv,
project_majority_vs_best.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
import level_information as LI

H, LEVELS, SHORT, TASKS, OUT_DIR = LI.H, LI.LEVELS, LI.SHORT, LI.TASKS, LI.OUT_DIR
UNITS = ("project", "umbrella")


def _codes(x) -> np.ndarray:
    return pd.factorize(pd.Series(x))[0].astype(np.int64)


def dependence_perm(df: pd.DataFrame, perms: int) -> pd.DataFrame:
    rng = np.random.default_rng(LI.SEED)
    rows = []
    for task, col in TASKS.items():
        d = df[df[f"split_{task}"].isin(["train", "val", "test"])]
        y = _codes(d[col])
        hy = H(y)
        for unit in UNITS:
            p = _codes(d[unit])
            hp = H(p)
            mi = lambda yy: hy + hp - H(yy, p)
            obs = mi(y)
            null = np.array([mi(rng.permutation(y)) for _ in range(perms)])
            exc = obs - null.mean()
            rows.append({"task": task, "unit": unit, "n_texts": len(d), "H_Y": hy,
                         "I_PY": obs, "I_over_H_Y": obs / hy, "perm_mean": null.mean(),
                         "perm_sd": null.std(ddof=1), "excess": exc,
                         "excess_over_H_Y": exc / hy, "perms": perms})
    return pd.DataFrame(rows)


def label_info_given_project(pos: pd.DataFrame, df: pd.DataFrame, perms: int) -> pd.DataFrame:
    rng = np.random.default_rng(LI.SEED)
    rows = []
    pairs = [(a, b) for a in LEVELS for b in LEVELS if a != b]
    for task, col in TASKS.items():
        tr = df[df[f"split_{task}"] == "train"][["id", col, *UNITS]].reset_index(drop=True)
        y_text = _codes(tr[col])
        p = pos[pos["id"].isin(set(tr["id"]))]
        idx = pd.Series(np.arange(len(tr)), index=tr["id"].values).loc[p["id"].values].values
        W = {lv: p[lv].values for lv in LEVELS}
        for unit in UNITS:
            u_text = _codes(tr[unit])
            P = u_text[idx]
            groups = [np.flatnonzero(u_text == k) for k in np.unique(u_text)]
            # Y-independent terms
            hP = H(P)
            hWP = {lv: H(W[lv], P) for lv in LEVELS}

            def stats(y: np.ndarray) -> dict:
                hYP = H(y, P)
                hYWP = {lv: H(y, W[lv], P) for lv in LEVELS}
                out = {"H(Y|P)": hYP - hP}
                for lv in LEVELS:
                    out[f"I(Y;{SHORT[lv]}|P)"] = hYP + hWP[lv] - hP - hYWP[lv]
                return out

            def permute_within() -> np.ndarray:
                out = y_text.copy()
                for g in groups:
                    out[g] = y_text[rng.permutation(g)]
                return out

            y = y_text[idx]
            hY = H(y)
            obs = stats(y)
            draws = [stats(permute_within()[idx]) for _ in range(perms)]
            null = {k: np.array([n[k] for n in draws]) for k in obs if k != "H(Y|P)"}
            for a, b in pairs:
                k = f"I(Y;{SHORT[b]}|{SHORT[a]},P)"
                obs[k], null[k] = LI.local_cmi(y_text, idx, LI._joint(W[a], P), W[b], rng, perms)
            for k, vals in null.items():
                exc = obs[k] - vals.mean()
                rows.append({"task": task, "unit": unit, "quantity": k, "observed": obs[k],
                             "perm_mean": vals.mean(), "perm_sd": vals.std(ddof=1),
                             "excess": exc, "excess_share_of_H_Y": exc / hY,
                             "excess_share_of_H_Y_given_P": exc / obs["H(Y|P)"],
                             "H_Y": hY, "H_Y_given_P": obs["H(Y|P)"],
                             "n_tokens": len(p), "perms": perms})
            print(f"  {task} / {unit}: done", flush=True)
    return pd.DataFrame(rows)


CHUNKED = REPO_ROOT / "data" / "dataset" / "chunked" / "corpus_chunked.parquet"


def project_majority(df: pd.DataFrame) -> pd.DataFrame:
    """Majority label of the project's training TEXTS, scored per test text and per test
    chunk (each chunk of the chunked corpus inherits its text's prediction), as the models
    are scored in Table 2 (text) and the per-chunk appendix table (chunk)."""
    chunks = pd.read_parquet(CHUNKED)
    rows = []
    for task, col in TASKS.items():
        s = f"split_{task}"
        tr = df[df[s] == "train"]
        overall = tr[col].value_counts().idxmax()
        tests = {"text": df[df[s] == "test"], "chunk": chunks[chunks[s] == "test"]}
        for unit in UNITS:
            maj = tr.groupby(unit)[col].agg(lambda x: x.value_counts().idxmax())
            for scored, te in tests.items():
                pred = te[unit].map(maj)
                unseen = pred.isna()
                pred = pred.fillna(overall)
                rows.append({"task": task, "unit": unit, "scored": scored, "n_test": len(te),
                             "n_test_project_unseen": int(unseen.sum()),
                             "accuracy": accuracy_score(te[col], pred),
                             "f1_macro": f1_score(te[col], pred, average="macro",
                                                  zero_division=0),
                             "gold_differs_from_project_majority":
                                 float((te[col] != pred).mean())})
        for scored, te in tests.items():
            rows.append({"task": task, "unit": "overall_majority", "scored": scored,
                         "n_test": len(te), "accuracy": float((te[col] == overall).mean()),
                         "f1_macro": f1_score(te[col], [overall] * len(te), average="macro",
                                              zero_division=0)})
    return pd.DataFrame(rows)


BEST = {"genre": ("mmbert", "normalization"), "provenance": ("mmbert", "normalization"),
        "period": ("mmbert", "transliteration")}   # best model per task in Table 2


def majority_vs_best(df: pd.DataFrame, B: int = 2000) -> pd.DataFrame:
    """Paired bootstrap over test texts: best model (mean over its 3 seeds) minus the
    sub-project majority baseline, in macro-F1 (protocol of bootstrap_ci.py)."""
    from bootstrap_ci import macro_f1
    rng = np.random.default_rng(0)
    d = df.set_index("id")
    rows = []
    for task, (m, lv) in BEST.items():
        col, s = TASKS[task], f"split_{task}"
        tr = d[d[s] == "train"]
        maj = tr.groupby("project")[col].agg(lambda x: x.value_counts().idxmax())
        fs = sorted((REPO_ROOT / "results" / "models" / "runs").glob(
            f"{m}_{task}_{lv}_lr*_s4?_test_text_preds.csv"))
        ps = [pd.read_csv(f, keep_default_na=False).set_index("id") for f in fs]
        ids, gold = ps[0].index, ps[0]["gold"]
        base = d.loc[ids, "project"].map(maj).fillna(tr[col].value_counts().idxmax())
        classes = pd.Index(sorted(set(gold) | set(base) | set().union(*[set(p["pred"]) for p in ps])))
        enc = lambda x: classes.get_indexer(x.loc[ids].values)
        g, b, P, k = enc(gold), enc(base), [enc(p["pred"]) for p in ps], len(classes)
        pt = np.mean([macro_f1(g, p, k) for p in P]) - macro_f1(g, b, k)
        diff = []
        for _ in range(B):
            i = rng.integers(0, len(g), len(g))
            diff.append(np.mean([macro_f1(g[i], p[i], k) for p in P]) - macro_f1(g[i], b[i], k))
        rows.append({"task": task, "model": m, "level": lv, "n_seeds": len(P),
                     "model_minus_majority": pt, "ci_lo": np.percentile(diff, 2.5),
                     "ci_hi": np.percentile(diff, 97.5), "B": B})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=20)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(LI.FROZEN)
    fmt = {"display.width": 220, "display.float_format": "{:.4f}".format}

    maj = project_majority(df)
    maj.to_csv(OUT_DIR / "project_majority_baseline.csv", index=False)
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        print("Project-majority baseline:\n" + maj.to_string(index=False) + "\n")
    vs = majority_vs_best(df)
    vs.to_csv(OUT_DIR / "project_majority_vs_best.csv", index=False)
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        print("Best model minus project majority (macro-F1):\n" + vs.to_string(index=False) + "\n")

    dep = dependence_perm(df, max(args.perms, 200))
    dep.to_csv(OUT_DIR / "project_label_dependence_perm.csv", index=False)
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        print("Class-project dependence, permutation-corrected:\n" + dep.to_string(index=False) + "\n")

    print(f"Label information beyond the project ({args.perms} within-project permutations) ...",
          flush=True)
    pos, _ = LI.aligned_positions(df)
    info = label_info_given_project(pos, df, args.perms)
    info.to_csv(OUT_DIR / "label_information_given_project.csv", index=False, encoding="utf-8")
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        print(info.pivot_table(index=["unit", "quantity"], columns="task",
                               values="excess").to_string())
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
