"""
Overlap between classes and ORACC projects (paper §3.1.2; worklog §10).

An ORACC (sub)project is an editorial unit. If projects are confounded with the labels,
an editorial fingerprint can stand in for the label. Four measurements:

1. Class-project dependence (texts of each task, all splits):
   H(Y), H(P), I(P;Y), I(P;Y)/H(Y) = share of the label's uncertainty resolved by the
   project; per class: number of projects, largest project and its share.
   Computed for sub-projects (`project`, e.g. saao-saa01) and umbrellas (`umbrella`).
2. Project identification: logistic regression (TF-IDF, the NB/LR baselines' vectorizer)
   predicts the sub-project from each word level. Texts of the genre task (largest),
   its train/test split, projects with >= MIN_PROJECT_TEXTS texts.
3. Within-class project identification: the same probe trained and tested inside each
   class, among that class's projects with >= MIN_CLASS_PROJECT_TEXTS texts (classes with
   >= 2 such projects and >= MIN_TEST test texts). Pooled accuracy vs the pooled
   within-class majority baseline. Small per-class samples, so min_df = 2 here.
4. I(P; W_l | Y): token-level project information beyond the label, per level
   (aligned real word positions of the task's train texts, as in level_information.py),
   with a permutation baseline that shuffles projects WITHIN each class (keeps the
   P-Y dependence and the vocabulary; breaks only the project-word link).

    PYTHONUTF8=1 python scripts/analysis/project_overlap.py [--perms 20]

Outputs in results/information/: project_label_dependence.csv,
project_label_by_class.csv, project_probe.csv, project_probe_within_class.csv,
project_probe_within_class_detail.csv, project_information.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "corpus"))
import level_information as LI
from baseline_clf import LEVELS as BASE_LEVELS, _vec

OUT_DIR = LI.OUT_DIR
TASKS = LI.TASKS
MIN_PROJECT_TEXTS = 20
MIN_CLASS_PROJECT_TEXTS = 10
MIN_TEST = 5


def _H(x) -> float:
    return LI.H(pd.factorize(pd.Series(x))[0].astype(np.int64))


def dependence(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, cls_rows = [], []
    for task, col in TASKS.items():
        d = df[df[f"split_{task}"].isin(["train", "val", "test"])]
        for unit in ("project", "umbrella"):
            hy, hp = _H(d[col]), _H(d[unit])
            hpy = LI.H(pd.factorize(d[col])[0].astype(np.int64),
                       pd.factorize(d[unit])[0].astype(np.int64))
            mi = hy + hp - hpy
            rows.append({"task": task, "unit": unit, "n_texts": len(d),
                         "n_classes": d[col].nunique(), "n_projects": d[unit].nunique(),
                         "H_Y": hy, "H_P": hp, "I_PY": mi, "I_over_H_Y": mi / hy,
                         "H_Y_given_P": hy - mi})
        for c, g in d.groupby(col):
            vc = g["project"].value_counts()
            cls_rows.append({"task": task, "class": c, "n_texts": len(g),
                             "n_projects": len(vc), "top_project": vc.index[0],
                             "top_share": vc.iloc[0] / len(g),
                             "n_projects_for_90pct": int((vc.cumsum() / len(g) < 0.9).sum() + 1),
                             "n_umbrellas": g["umbrella"].nunique()})
    return pd.DataFrame(rows), pd.DataFrame(cls_rows)


def _texts(d: pd.DataFrame, level: str) -> pd.Series:
    src, fn = BASE_LEVELS[level]
    return d[src].fillna("").astype(str).map(fn)


def project_probe(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["split_genre"].isin(["train", "test"])]
    keep = d["project"].value_counts()
    d = d[d["project"].isin(keep[keep >= MIN_PROJECT_TEXTS].index)]
    tr, te = d[d["split_genre"] == "train"], d[d["split_genre"] == "test"]
    maj = tr["project"].value_counts().idxmax()
    rows = []
    for level in BASE_LEVELS:
        vec = _vec(True, level)
        Xtr, Xte = vec.fit_transform(_texts(tr, level)), vec.transform(_texts(te, level))
        pred = LogisticRegression(max_iter=5000).fit(Xtr, tr["project"]).predict(Xte)
        rows.append({"level": level, "n_projects": tr["project"].nunique(),
                     "n_train": len(tr), "n_test": len(te),
                     "majority_acc": float((te["project"] == maj).mean()),
                     "accuracy": accuracy_score(te["project"], pred),
                     "f1_macro": f1_score(te["project"], pred, average="macro",
                                          zero_division=0)})
        print(f"  project probe {level:16} acc={rows[-1]['accuracy']:.3f} "
              f"f1M={rows[-1]['f1_macro']:.3f} (majority {rows[-1]['majority_acc']:.3f}, "
              f"{rows[-1]['n_projects']} projects)", flush=True)
    return pd.DataFrame(rows)


def within_class_probe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail = []
    for task, col in TASKS.items():
        s = f"split_{task}"
        d = df[df[s].isin(["train", "test"])]
        for c, g in d.groupby(col):
            vc = g["project"].value_counts()
            projs = vc[vc >= MIN_CLASS_PROJECT_TEXTS].index
            g = g[g["project"].isin(projs)]
            tr, te = g[g[s] == "train"], g[g[s] == "test"]
            if len(projs) < 2 or len(te) < MIN_TEST or tr["project"].nunique() < 2:
                continue
            maj = tr["project"].value_counts().idxmax()
            for level in BASE_LEVELS:
                vec = _vec(True, level, min_df=2, max_df=1.0)
                Xtr = vec.fit_transform(_texts(tr, level))
                pred = LogisticRegression(max_iter=5000).fit(Xtr, tr["project"]).predict(
                    vec.transform(_texts(te, level)))
                detail.append({"task": task, "class": c, "level": level,
                               "n_projects": len(projs), "n_train": len(tr),
                               "n_test": len(te),
                               "correct": int((pred == te["project"].values).sum()),
                               "majority_correct": int((te["project"] == maj).sum())})
    det = pd.DataFrame(detail)
    pooled = (det.groupby(["task", "level"])
                 .agg(n_classes=("class", "nunique"), n_test=("n_test", "sum"),
                      correct=("correct", "sum"), majority_correct=("majority_correct", "sum"))
                 .reset_index())
    pooled["accuracy"] = pooled["correct"] / pooled["n_test"]
    pooled["majority_acc"] = pooled["majority_correct"] / pooled["n_test"]
    pooled["gain_over_majority"] = pooled["accuracy"] - pooled["majority_acc"]
    return pooled, det


def project_information(pos: pd.DataFrame, df: pd.DataFrame, perms: int) -> pd.DataFrame:
    """I(P; W_l | Y) per task and level, with projects permuted within classes."""
    rng = np.random.default_rng(LI.SEED)
    rows = []
    for task, col in TASKS.items():
        tr = df[df[f"split_{task}"] == "train"][["id", col, "project"]].reset_index(drop=True)
        y_text = pd.factorize(tr[col])[0].astype(np.int64)
        p_text = pd.factorize(tr["project"])[0].astype(np.int64)
        p = pos[pos["id"].isin(set(tr["id"]))]
        idx = pd.Series(np.arange(len(tr)), index=tr["id"].values).loc[p["id"].values].values
        y = y_text[idx]
        hY = LI.H(y)
        groups = [np.flatnonzero(y_text == k) for k in np.unique(y_text)]

        def permute_within() -> np.ndarray:
            out = p_text.copy()
            for g in groups:
                out[g] = p_text[rng.permutation(g)]
            return out

        def cmi(p_tok: np.ndarray, w: np.ndarray, hYW: float) -> float:
            return LI.H(p_tok, y) + hYW - hY - LI.H(p_tok, w, y)

        hPY = LI.H(p_text[idx], y)
        for lv in LI.LEVELS:
            w = p[lv].values
            hYW = LI.H(w, y)
            obs = cmi(p_text[idx], w, hYW)
            null = np.array([cmi(permute_within()[idx], w, hYW) for _ in range(perms)])
            exc = obs - null.mean()
            rows.append({"task": task, "level": lv, "I(P;W|Y)": obs,
                         "perm_mean": null.mean(), "perm_sd": null.std(ddof=1),
                         "excess": exc, "H(P|Y)": hPY - hY,
                         "excess_share_of_H(P|Y)": exc / (hPY - hY),
                         "n_tokens": len(p), "perms": perms})
        print(f"  {task}: I(P;W|Y) done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--probes-only", action="store_true",
                    help="only the two project-identification probes (no dependence, no I(P;W|Y))")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(LI.FROZEN)

    if args.probes_only:
        print("Project identification ...", flush=True)
        project_probe(df).to_csv(OUT_DIR / "project_probe.csv", index=False)
        print("Within-class project identification ...", flush=True)
        pooled, det = within_class_probe(df)
        pooled.to_csv(OUT_DIR / "project_probe_within_class.csv", index=False)
        det.to_csv(OUT_DIR / "project_probe_within_class_detail.csv", index=False,
                   encoding="utf-8")
        print(pooled.to_string(index=False))
        return

    dep, by_class = dependence(df)
    dep.to_csv(OUT_DIR / "project_label_dependence.csv", index=False, encoding="utf-8")
    by_class.to_csv(OUT_DIR / "project_label_by_class.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("Class-project dependence:\n" + dep.to_string(index=False) + "\n")

    if not args.skip_probes:
        print("Project identification ...", flush=True)
        project_probe(df).to_csv(OUT_DIR / "project_probe.csv", index=False)
        print("Within-class project identification ...", flush=True)
        pooled, det = within_class_probe(df)
        pooled.to_csv(OUT_DIR / "project_probe_within_class.csv", index=False)
        det.to_csv(OUT_DIR / "project_probe_within_class_detail.csv", index=False,
                   encoding="utf-8")
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(pooled.to_string(index=False) + "\n")

    print(f"I(P;W|Y) ({args.perms} within-class permutations) ...", flush=True)
    pos, _ = LI.aligned_positions(df)
    info = project_information(pos, df, args.perms)
    info.to_csv(OUT_DIR / "project_information.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(info.to_string(index=False))
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
