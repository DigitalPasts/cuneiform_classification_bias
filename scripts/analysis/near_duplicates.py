"""
Near-duplicates across the splits (paper, Limitations).

The splits are stratified by label only, so copies of one composition can fall on both
sides. For each test text: the largest share of its lemma 6-grams found in one single
training text. 6-grams with more than one tag (broken, unannotated, or masked word) are
ignored. Shared formulas count as overlap too, so this is an upper estimate of copies.

    PYTHONUTF8=1 python scripts/analysis/near_duplicates.py

Output: results/information/near_duplicates.csv
"""
from __future__ import annotations

from collections import Counter, defaultdict

import pandas as pd

import level_information as LI

N = 6


def ngrams(text: str) -> set[tuple[str, ...]]:
    w = text.split()
    grams = {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}
    return {g for g in grams if sum(t in LI.TAGS for t in g) <= 1}


def main() -> None:
    df = pd.read_parquet(LI.FROZEN)
    grams = {i: ngrams(s) for i, s in zip(df["id"], df["lemmatization"].fillna(""))}
    texts_with = defaultdict(list)
    for i, gs in grams.items():
        for g in gs:
            texts_with[g].append(i)
    rows = []
    for task in LI.TASKS:
        split = dict(zip(df["id"], df[f"split_{task}"]))
        cover = []
        for i in (i for i in df["id"] if split[i] == "test"):
            c = Counter(j for g in grams[i] for j in texts_with[g] if split[j] == "train")
            cover.append(max(c.values()) / len(grams[i]) if c else 0.0)
        cover = pd.Series(cover)
        rows.append({"task": task, "n_test": len(cover), "share_covered_50": (cover >= .5).mean(),
                     "share_covered_80": (cover >= .8).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(LI.OUT_DIR / "near_duplicates.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
