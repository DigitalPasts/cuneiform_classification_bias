"""
Error patterns across models and word levels (paper Appendix app:errors).

A *system* is one model at one word level: 7 models x 4 levels = 28 systems per task.
For the transformers, a system's prediction for a text is the majority over its three
seeds at the selected learning rate (if all three seeds differ, seed 42's prediction);
NB and LR are deterministic. Predictions are per text (chunk probabilities averaged).

Per test text: how many of the 28 systems get it wrong, the most frequent wrong label
(the "modal" wrong label) and its share of the wrong predictions, in how many systems
and levels that label is predicted, and how the text's ORACC project is labelled in
the training split (the share of the project's training texts that carry the gold
label and the modal wrong label).

Reads results/models/runs/*_test_text_preds.csv (transformers), results/baselines/chunked/
preds/ (NB/LR; written by perclass_text.py), results/models/selected_lr.csv and the
frozen corpus (projects, real tokens, broken words, splits).
Writes results/errors/text_errors.csv (one row per task x test text) and prints the
numbers quoted in the appendix.

    PYTHONUTF8=1 python scripts/analysis/error_analysis.py
"""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pandas as pd

import fig_style as S
import unicode_init as U  # Unicode subword runs: readings init (see unicode_init.py)

REPO = S.REPO_ROOT
RUN_DIR = REPO / "results" / "models" / "runs"
BASE_DIR = REPO / "results" / "baselines" / "chunked" / "preds"
SEL = REPO / "results" / "models" / "selected_lr.csv"
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT = REPO / "results" / "errors" / "text_errors.csv"
MODELS = ["nb", "lr", "mmbert", "camelbert", "mdeberta", "canine", "byt5"]
LEVELS = [lv for lv, _ in S.LEVELS]
TASKS = [t for t, _ in S.TASKS]
HARD = 0.75          # a text is "hard" if at least this share of the 28 systems err on it
CONSISTENT = 0.75    # ... and "consistent" if one wrong label is at least this share of them


def system_preds(task: str) -> pd.DataFrame:
    """Wide frame: index = text id, one column per (model, level) system, plus 'gold'."""
    sel = pd.read_csv(SEL).set_index(["model", "task", "level"])["selected_lr"]
    cols, gold = {}, None
    for m in MODELS:
        for lv in LEVELS:
            if m in ("nb", "lr"):
                p = pd.read_csv(BASE_DIR / f"{m}_{task}_{lv}_test_text_preds.csv",
                                keep_default_na=False).set_index("id")
                pred = p["pred"]
            else:
                lr = sel[(m, task, lv)]
                seeds = sorted(U.run_dir(m, lv, RUN_DIR).glob(f"{m}_{task}_{lv}_lr{lr:.0e}_s*_test_text_preds.csv"))
                if len(seeds) != 3:
                    sys.exit(f"{m} {task} {lv}: expected 3 seeds, found {len(seeds)}")
                ps = [pd.read_csv(f, keep_default_na=False).set_index("id") for f in seeds]
                p = ps[0]
                stack = pd.concat([q["pred"] for q in ps], axis=1)
                pred = stack.apply(lambda r: Counter(r).most_common(1)[0][0]
                                   if Counter(r).most_common(1)[0][1] > 1 else r.iloc[0], axis=1)
            g = p["gold"]
            gold = g if gold is None else gold
            assert set(g.index) == set(gold.index) and (g.loc[gold.index] == gold).all(), \
                f"{m} {task} {lv}: test texts or gold labels differ"
            cols[(m, lv)] = pred.loc[gold.index]
    out = pd.DataFrame(cols)
    out.columns = [f"{m}|{lv}" for m, lv in out.columns]
    out["gold"] = gold
    return out


def analyse(task: str, corpus: pd.DataFrame) -> pd.DataFrame:
    w = system_preds(task)
    syscols = [c for c in w.columns if c != "gold"]
    train = corpus[corpus[f"split_{task}"] == "train"]
    proj_lab = train.groupby("project")[f"{task}_norm"].value_counts(normalize=True)
    rows = []
    for tid, r in w.iterrows():
        gold = r["gold"]
        wrong = {c: r[c] for c in syscols if r[c] != gold}
        cnt = Counter(wrong.values())
        modal, n_modal = cnt.most_common(1)[0] if cnt else ("", 0)
        sys_modal = [c for c, v in wrong.items() if v == modal]
        proj = corpus.at[tid, "project"]
        pl = proj_lab.loc[proj] if proj in proj_lab.index.get_level_values(0) else pd.Series(dtype=float)
        rows.append({
            "task": task, "id": tid, "project": proj, "gold": gold,
            "n_systems": len(syscols), "n_wrong": len(wrong),
            "n_wrong_transformer": sum(1 for c in wrong if c.split("|")[0] not in ("nb", "lr")),
            "modal_wrong": modal, "n_modal": n_modal,
            "modal_share": n_modal / len(wrong) if wrong else np.nan,
            "modal_levels": len({c.split("|")[1] for c in sys_modal}),
            "modal_models": len({c.split("|")[0] for c in sys_modal}),
            "project_train_texts": int((train["project"] == proj).sum()),
            "project_share_gold": float(pl.get(gold, 0.0)),
            "project_share_modal": float(pl.get(modal, 0.0)) if modal else np.nan,
            "project_majority": pl.idxmax() if len(pl) else "",
            "real_tokens": int(corpus.at[tid, "real_tokens"]),
            "broken_share": corpus.at[tid, "broken_share"],
        })
    d = pd.DataFrame(rows)
    d["err_frac"] = d["n_wrong"] / d["n_systems"]
    d["hard"] = d["err_frac"] >= HARD
    d["consistent"] = d["hard"] & (d["modal_share"] >= CONSISTENT)
    return d


def figure(allt: pd.DataFrame) -> None:
    """Share of test texts misclassified by at least k of the 28 systems (log y)."""
    import matplotlib.pyplot as plt
    S.setup()
    style = {"genre": ("#0072B2", "o"), "provenance": ("#E69F00", "s"), "period": ("#009E73", "D")}
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    for t, title in S.TASKS:
        d = allt[allt["task"] == t]
        n = int(d["n_systems"].iloc[0])
        ks = np.arange(1, n + 1)
        surv = [(d["n_wrong"] >= k).mean() * 100 for k in ks]
        col, mk = style[t]
        ax.plot(ks, surv, color=col, linewidth=1.1, marker=mk, markersize=2.6,
                markeredgewidth=0.3, markeredgecolor="black", label=title)
    k_hard = int(np.ceil(HARD * n))
    ax.axvline(k_hard - 0.5, color="black", linestyle="--", linewidth=0.7)
    ax.text(k_hard - 0.2, 55, f"hard: $\\geq${k_hard}", fontsize=7, ha="left", va="top")
    ax.set_yscale("log")
    ax.set_ylim(0.4, 100)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlim(0.5, n + 0.5)
    ax.set_xticks([1, 7, 14, 21, 28])
    ax.set_xlabel(f"Systems wrong (of {n})")
    ax.set_ylabel(r"Test texts wrong in $\geq k$ systems (%)")
    ax.legend(loc="lower left", handlelength=1.6)
    fig.tight_layout()
    S.save(fig, "error_agreement")


def main() -> None:
    c = pd.read_parquet(FROZEN).set_index("id")
    toks = c["normalization"].fillna("").str.split()
    c["broken_share"] = toks.map(lambda t: sum(w == "X" for w in t) / max(1, len(t)))
    allt = pd.concat([analyse(t, c) for t in TASKS], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    allt.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)} ({len(allt):,} rows)\n")
    figure(allt)

    for t in TASKS:
        d = allt[allt["task"] == t]
        h, k = d[d["hard"]], d[d["consistent"]]
        print(f"== {t}: {len(d)} test texts, 28 systems")
        print("  wrong in: 0 systems {:.1%} | all 28 {:.1%} | >=75% {} texts ({:.1%})".format(
            (d.n_wrong == 0).mean(), (d.n_wrong == 28).mean(), len(h), len(h) / len(d)))
        print(f"  hard: modal wrong share median {h.modal_share.median():.2f}; consistent "
              f"(>= {CONSISTENT:.0%}) {len(k)} ({len(k) / max(1, len(h)):.0%} of hard); "
              f"modal label in all 4 levels {(h.modal_levels == 4).mean():.0%}, in all 7 models "
              f"{(h.modal_models == 7).mean():.0%}")
        print(f"  hard vs all: median real tokens {h.real_tokens.median():.0f} vs "
              f"{d.real_tokens.median():.0f}; mean broken share {h.broken_share.mean():.2f} "
              f"vs {d.broken_share.mean():.2f}")
        print(f"  hard: project's training share of gold {h.project_share_gold.median():.2f} "
              f"(all texts {d.project_share_gold.median():.2f}); of modal wrong label "
              f"{h.project_share_modal.median():.2f}; modal wrong = project majority "
              f"{(h.modal_wrong == h.project_majority).mean():.0%}; project unseen in train "
              f"{(h.project_train_texts == 0).mean():.0%} (all {(d.project_train_texts == 0).mean():.0%})")
        # small vs large classes (as in the paper: < 5% of the task's texts)
        share = c[c[f"split_{t}"].isin(["train", "val", "test"])][f"{t}_norm"].value_counts(normalize=True)
        small = set(share[share < 0.05].index)
        print(f"  hard texts from small classes {h.gold.isin(small).mean():.0%} "
              f"(all test texts {d.gold.isin(small).mean():.0%})")
        pairs = k.groupby(["gold", "modal_wrong"]).size().sort_values(ascending=False)
        print("  top consistent confusions:", "; ".join(f"{g} -> {p} ({n})" for (g, p), n in pairs.head(6).items()))
        print("  top projects among consistent:", k.project.value_counts().head(5).to_dict())
        against = d["gold"] != d["project_majority"]
        print(f"  gold != project's majority training label: {against.mean():.1%} of test texts, "
              f"{against[d.hard].mean():.0%} of hard, {against[d.consistent].mean():.0%} of "
              f"consistent; hard rate {d.hard[against].mean():.1%} vs {d.hard[~against].mean():.1%}")
        print(f"  modal wrong label = project's majority label: {(h.modal_wrong == h.project_majority).mean():.0%} of hard")
        print(f"  unanimous (all wrong systems name the modal label): {(h.modal_share == 1).mean():.0%} "
              f"of hard; all 28 wrong with one label: {int(((h.n_wrong == 28) & (h.modal_share == 1)).sum())} texts")
        print(f"  hard texts wrong in every transformer system (20 of 20): "
              f"{(h.n_wrong_transformer == 20).mean():.0%}")
        print()


if __name__ == "__main__":
    main()
