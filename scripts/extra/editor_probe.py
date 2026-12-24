"""
Editor probe (design 2): can a classifier tell editors apart when the content labels are
held fixed, and in which layer is the editor visible?

Groups are content cells (same genre, period and provenience; results/projects via
editor_credits.load_texts) in which at least two editorial units have >= MIN_TEXTS texts.
Four contrasts:

- lemmatizer: same cell AND same print source, different ORACC lemmatizer (person sets
              disjoint). The transliteration comes from the same book, so the editor should
              show in lemma/normalization, not (much) in transliteration/Unicode.
- source:     same cell AND same lemmatizer, different print source (transliteration from
              different books). The editor should show in transliteration more than in Unicode.
- umbrella:   same cell, different umbrella project (both layers may differ).
- team:       same cell, different editorial team (team_broad of project_label_shares).

Within each group: stratified 5-fold CV over texts, chunk-level training, text prediction
= mean chunk probability; NB on counts and LR on TF-IDF with the baselines' features
(character n-grams 2-5 within words; sign 1-3-grams on Unicode), but min_df = 2 since the
groups are small, and with balanced classes (NB fit_prior=False, LR class_weight=
"balanced"): units are often very unequal in size, and the probe asks whether the editor
is identifiable, not how often the majority editor is right. Score: balanced accuracy
(chance = 1/k). Null: the same pipeline with
the unit labels permuted within the group (N_PERM times, same folds and features);
p = (1 + #null >= observed) / (1 + N_PERM).

Differences between editors within a cell are not only editorial: different editors often
edited different archives or volumes. Read the contrasts by the profile ACROSS LEVELS, which
share the same texts and content.

    PYTHONUTF8=1 python scripts/extra/editor_probe.py [--perms 20]

Writes results/editors/probe_groups.csv (per group x level x model), probe_summary.csv,
probe_units.csv (the groups and their units) and probe.pdf/png.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))  # baseline_clf
import baseline_clf as B
import editor_credits as E

REPO = B.REPO_ROOT
OUT = REPO / "results" / "editors"
MIN_TEXTS = 10
K = 5
SEED = 42
MIN_DF = 2
CONTRASTS = ["lemmatizer", "source", "umbrella", "team"]


def persons(unit: str) -> set[str]:
    return set(unit.split("+"))


def make_groups(t: pd.DataFrame) -> pd.DataFrame:
    """Rows: contrast, group, id, unit."""
    t = t[t.cell != ""]
    out = []
    specs = {"lemmatizer": (["cell", "source"], "lemmatizer", True),
             "source": (["cell", "lemmatizer"], "source", True),
             "umbrella": (["cell"], "umbrella", False),
             "team": (["cell"], "team_broad", False)}
    for contrast, (keys, unit, need_credits) in specs.items():
        s = t[t.has_credits] if need_credits else t
        for key, g in s.groupby(keys):
            n = g[unit].value_counts()
            n = n[n >= MIN_TEXTS]
            if contrast == "lemmatizer":  # keep units with disjoint person sets, largest first
                kept, seen = [], set()
                for u in n.index:
                    if not persons(u) & seen:
                        kept.append(u)
                        seen |= persons(u)
                n = n[kept]
            if len(n) < 2:
                continue
            gg = g[g[unit].isin(n.index)]
            name = " || ".join(key) if isinstance(key, tuple) else key
            out.append(pd.DataFrame({"contrast": contrast, "group": name, "id": gg.id,
                                     "unit": gg[unit]}))
    return pd.concat(out, ignore_index=True)


def text_proba(clf, X, parent: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    p = pd.DataFrame(clf.predict_proba(X), columns=clf.classes_)
    return p.groupby(parent).mean().loc[ids]


def run_group(g: pd.DataFrame, chunks: pd.DataFrame, level: str, perms: int,
              rng: np.random.Generator) -> list[dict]:
    src, transform = B.LEVELS[level]
    units = g.set_index("id").unit
    ids = units.index.to_numpy()
    y = units.to_numpy()
    c = chunks[chunks.parent_id.isin(ids)]
    text = c[src].fillna("").astype(str).map(transform).to_numpy()
    parent = c.parent_id.to_numpy()
    k = min(K, int(pd.Series(y).value_counts().min()))
    folds = list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(ids, y))
    labelings = [y] + [rng.permutation(y) for _ in range(perms)]
    preds = {m: [dict() for _ in labelings] for m in ("nb", "lr")}
    for tr_i, te_i in folds:
        tr_ids, te_ids = set(ids[tr_i]), ids[te_i]
        trm, tem = np.isin(parent, list(tr_ids)), np.isin(parent, te_ids)
        vec = B._vec(False, level, min_df=MIN_DF)
        try:
            Xtr = vec.fit_transform(text[trm])
        except ValueError:  # empty vocabulary
            return []
        Xte = vec.transform(text[tem])
        tf = TfidfTransformer().fit(Xtr)
        Ttr, Tte = tf.transform(Xtr), tf.transform(Xte)
        for li, lab in enumerate(labelings):
            lab_t = pd.Series(lab, index=ids)
            ytr = lab_t.loc[parent[trm]].to_numpy()
            for m, clf, A, Bm in (("nb", MultinomialNB(fit_prior=False), Xtr, Xte),
                                  ("lr", LogisticRegression(max_iter=3000, class_weight="balanced"),
                                   Ttr, Tte)):
                clf.fit(A, ytr)
                pr = text_proba(clf, Bm, parent[tem], te_ids)
                preds[m][li].update(pr.idxmax(axis=1).to_dict())
    rows = []
    for m in ("nb", "lr"):
        scores = []
        for li, lab in enumerate(labelings):
            pr = pd.Series(preds[m][li]).loc[ids].to_numpy()
            scores.append(balanced_accuracy_score(lab, pr))
            if li == 0:
                f1 = f1_score(lab, pr, average="macro")
        null = np.array(scores[1:])
        rows.append({"level": level, "model": m, "n_texts": len(ids), "n_units": len(set(y)),
                     "chance": 1 / len(set(y)), "bal_acc": scores[0], "f1_macro": f1,
                     "null_mean": float(null.mean()) if perms else np.nan,
                     "p_perm": float((1 + (null >= scores[0]).sum()) / (1 + perms)) if perms else np.nan})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--levels", nargs="*", default=list(B.LEVELS))
    ap.add_argument("--contrasts", nargs="*", default=CONTRASTS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = E.load_texts()
    groups = make_groups(t)
    groups = groups[groups.contrast.isin(a.contrasts)]
    gu = groups.groupby(["contrast", "group", "unit"]).size().rename("n").reset_index()
    gu.to_csv(OUT / "probe_units.csv", index=False)
    print(gu.groupby("contrast").agg(groups=("group", "nunique"), texts=("n", "sum")).to_string())
    chunks = pd.read_parquet(B.CHUNKED)
    rng = np.random.default_rng(SEED)
    rows = []
    for (contrast, name), g in groups.groupby(["contrast", "group"], sort=False):
        t0 = time.time()
        for level in a.levels:
            for r in run_group(g, chunks, level, a.perms, rng):
                rows.append({"contrast": contrast, "group": name, **r})
        last = [r for r in rows[-2 * len(a.levels):] if r["model"] == "lr"]
        print(f"{contrast:10} {name[:70]:70} n={len(g):4} k={g.unit.nunique()} "
              + " ".join(f"{r['level'][:5]} {r['bal_acc']:.2f}" for r in last)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "probe_groups.csv", index=False)
    summarize(res)


def summarize(res: pd.DataFrame) -> None:
    res = res.assign(gain=res.bal_acc - res.chance, null_gain=res.null_mean - res.chance,
                     sig=res.p_perm <= 0.05)
    w = res.n_texts
    s = (res.assign(wg=res.gain * w, wn=res.null_gain * w, wb=res.bal_acc * w, wc=res.chance * w)
         .groupby(["contrast", "model", "level"])
         .agg(groups=("group", "nunique"), texts=("n_texts", "sum"), wb=("wb", "sum"),
              wc=("wc", "sum"), wg=("wg", "sum"), wn=("wn", "sum"), sig=("sig", "sum"))
         .reset_index())
    for col, src in (("bal_acc", "wb"), ("chance", "wc"), ("gain", "wg"), ("null_gain", "wn")):
        s[col] = s[src] / s.texts
    s = s.drop(columns=["wb", "wc", "wg", "wn"]).rename(columns={"sig": "groups_p05"})
    s.to_csv(OUT / "probe_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    figure(s)


def figure(s: pd.DataFrame) -> None:
    import fig_style as S
    S.setup()
    plt = S.plt
    levels = [l for l, _ in S.LEVELS if l in set(s.level)]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=True)
    titles = {"lemmatizer": "Lemmatizer differs\n(same cell, same print source)",
              "source": "Print source differs\n(same cell, same lemmatizer)",
              "umbrella": "Umbrella differs\n(same cell)", "team": "Team differs\n(same cell)"}
    for ax, c in zip(axes, CONTRASTS):
        for m in ("nb", "lr"):
            st = S.STYLE[m]
            r = s[(s.contrast == c) & (s.model == m)].set_index("level").reindex(levels)
            ax.plot(range(len(levels)), r.gain, marker=st["marker"], color=st["color"],
                    mfc="none", lw=1, label=st["label"])
            ax.plot(range(len(levels)), r.null_gain, ls=":", color=st["color"], lw=0.8)
        n = s[(s.contrast == c)][["groups", "texts"]].max()
        ax.set_title(f"{titles[c]}\n{int(n.groups)} cells, {int(n.texts)} texts", fontsize=7)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xticks(range(len(levels)), [dict(S.LEVELS)[l] for l in levels], rotation=40, ha="right")
    axes[0].set_ylabel("balanced acc. − chance")
    axes[0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"probe.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
