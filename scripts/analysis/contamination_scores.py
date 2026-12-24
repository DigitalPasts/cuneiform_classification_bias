"""
Test scores on texts whose ORACC or CDLI page was captured by Common Crawl vs the rest
(paper Appendix app:contamination).

A crawled page could have reached the pretraining data of the web-trained encoders, so
contamination would show as an encoder doing better on crawled than on uncrawled test
texts, BEYOND what the n-gram baselines (trained only on our data) do. Crawled and
uncrawled texts differ in their class mix, so accuracy on the uncrawled texts is
reweighted to the class distribution of the crawled texts (direct standardization; classes
with no uncrawled test text are left out of both sides). Per system (model x word level;
transformers: mean over the three seeds at the selected LR), we report
  gap = accuracy(crawled) - standardized accuracy(uncrawled),
and per task the mean gap of each model over the four levels, with a paired bootstrap over
test texts (2,000 resamples) for the difference between each encoder's gap and logistic
regression's.

Reads results/contamination/crawled_texts.csv (cc_contamination.py), the per-text test
predictions (results/models/runs/, results/baselines/chunked/preds/) and
results/models/selected_lr.csv. Writes results/contamination/crawled_scores.csv.

    PYTHONUTF8=1 python scripts/analysis/contamination_scores.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import unicode_init as U  # Unicode subword runs: readings init (see unicode_init.py)

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
CRAWL = REPO / "results" / "contamination" / "crawled_texts.csv"
RUN_DIR = REPO / "results" / "models" / "runs"
BASE_DIR = REPO / "results" / "baselines" / "chunked" / "preds"
SEL = REPO / "results" / "models" / "selected_lr.csv"
OUT = REPO / "results" / "contamination" / "crawled_scores.csv"
MODELS = ["nb", "lr", "mmbert", "camelbert", "mdeberta", "canine", "byt5"]
LEVELS = ["transliteration", "lemmatization", "normalization", "unseg_unicode"]
TASKS = ["genre", "provenance", "period"]
B = 2000


def correct(task: str) -> tuple[pd.DataFrame, pd.Series]:
    """Per test text: 1/0 correctness of every system (seed mean for transformers), gold."""
    sel = pd.read_csv(SEL).set_index(["model", "task", "level"])["selected_lr"]
    cols, gold = {}, None
    for m in MODELS:
        for lv in LEVELS:
            if m in ("nb", "lr"):
                fs = [BASE_DIR / f"{m}_{task}_{lv}_test_text_preds.csv"]
            else:
                lr = sel[(m, task, lv)]
                fs = sorted(U.run_dir(m, lv, RUN_DIR).glob(f"{m}_{task}_{lv}_lr{lr:.0e}_s*_test_text_preds.csv"))
            ps = [pd.read_csv(f, keep_default_na=False).set_index("id") for f in fs]
            assert ps, (m, task, lv)
            cols[(m, lv)] = sum((p["pred"] == p["gold"]).astype(float) for p in ps) / len(ps)
            gold = ps[0]["gold"] if gold is None else gold
    return pd.DataFrame(cols), gold


def gaps(c: pd.DataFrame, gold: pd.Series, crawled: pd.Series) -> pd.Series:
    """accuracy(crawled) - accuracy(uncrawled reweighted to the crawled class mix)."""
    cr, un = crawled.to_numpy(), ~crawled.to_numpy()
    classes = sorted(set(gold[cr]) & set(gold[un]))
    keep = gold.isin(classes).to_numpy()
    w = gold[cr & keep].value_counts(normalize=True)
    acc_c = c[cr & keep].mean()
    acc_u = sum(w[k] * c[un & keep & (gold == k).to_numpy()].mean() for k in classes)
    return acc_c - acc_u


def main() -> None:
    cw = pd.read_csv(CRAWL).set_index("id")["crawled"]
    rng = np.random.default_rng(42)
    rows = []
    for task in TASKS:
        c, gold = correct(task)
        crawled = cw.reindex(c.index).fillna(False).astype(bool)
        g = gaps(c, gold, crawled)
        per_model = g.groupby(level=0).mean()
        # paired bootstrap (resample texts) of each model's mean gap minus LR's
        boot = []
        n = len(c)
        for _ in range(B):
            i = rng.integers(0, n, n)
            gb = gaps(c.iloc[i].reset_index(drop=True), gold.iloc[i].reset_index(drop=True),
                      crawled.iloc[i].reset_index(drop=True)).groupby(level=0).mean()
            boot.append(gb - gb["lr"])
        boot = pd.DataFrame(boot)
        for m in MODELS:
            rows.append({"task": task, "model": m, "n_crawled": int(crawled.sum()),
                         "n_test": n, "gap": per_model[m],
                         "gap_minus_lr": per_model[m] - per_model["lr"],
                         "ci_lo": boot[m].quantile(0.025), "ci_hi": boot[m].quantile(0.975)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8")
    with pd.option_context("display.width", 160):
        print(out.round(3).to_string(index=False))
    print(f"Wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
