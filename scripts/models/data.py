"""
Load the model dataset → per (task, level) train/val/test texts + integer labels.

Self-contained: reads `config.DATASET` (by default the chunked corpus,
`data/dataset/chunked/corpus_chunked.parquet`, derived from the frozen one). Each task
uses its own frozen 80/10/10 split (the `split_<task>` column; chunks inherit their
parent's); units excluded from a task have "" there and are skipped. Label ids are
assigned by sorting the task's class names, so they're stable across
models/levels/runs. `to_text_level` turns chunk predictions into text predictions.
"""
from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(_HERE))
import config as C


def unsegment(word_segmented: str) -> str:
    """Word-segmented unicode → one codepoint per token, ASCII tags (X/UNK/NUM/…) whole.
    'X 𒀀𒋙 NUM' → 'X 𒀀 𒋙 NUM'. (Same logic as scripts/corpus/unicode_masked.unsegment,
    duplicated here so this package stands alone.)"""
    out = []
    for tok in str(word_segmented).split():
        out.append(tok if tok.isascii() else " ".join(tok))
    return " ".join(out)


@functools.lru_cache(maxsize=1)
def load_frozen() -> pd.DataFrame:
    """The unchunked frozen corpus (one row per text)."""
    if not C.FROZEN.exists():
        raise FileNotFoundError(
            f"{C.FROZEN} missing — get it from the shared repo, or regenerate with "
            "`python scripts/corpus/freeze_dataset.py`.")
    return pd.read_parquet(C.FROZEN)


@functools.lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    """The corpus the models use (config.DATASET; by default the chunked one). Always
    has a `parent_id` column (= `id` for the unchunked corpus)."""
    if C.DATASET == C.FROZEN:
        df = load_frozen()
        return df.assign(parent_id=df["id"])
    if not C.DATASET.exists():
        raise FileNotFoundError(
            f"{C.DATASET} missing — regenerate with `python scripts/corpus/chunk_corpus.py`.")
    return pd.read_parquet(C.DATASET)


def parent_of() -> pd.Series:
    """unit id -> parent text id."""
    df = load_dataset()
    return pd.Series(df["parent_id"].values, index=df["id"].values)


def to_text_level(ids: list[str], probs, labels: list[int]):
    """Aggregate unit-level class probabilities to texts: mean probability over each
    parent's chunks, argmax. Returns (parent_ids, gold, pred, n_units) per text."""
    import numpy as np
    par = parent_of().loc[list(ids)].values
    df = pd.DataFrame(np.asarray(probs, dtype=float))
    df["_p"], df["_y"] = par, labels
    g = df.groupby("_p", sort=False)
    if (g["_y"].nunique() > 1).any():
        raise ValueError("chunks of one text carry different labels")
    mean = g[[c for c in df.columns if not str(c).startswith("_")]].mean()
    return (mean.index.tolist(), g["_y"].first().loc[mean.index].tolist(),
            mean.values.argmax(1).tolist(), g.size().loc[mean.index].tolist())


def get_task_level(task: str, level: str) -> tuple[dict[str, tuple[list[str], list[int], list[str]]], list[str]]:
    """Returns ({'train':(texts,labels,ids), 'val':…, 'test':…}, class_names).
    `ids` are the dataset's unit ids (chunk ids; `parent_of()` maps them to texts)."""
    df = load_dataset()
    col, needs_unseg = C.LEVELS[level]
    split_col, label_col = f"split_{task}", f"{task}_norm"

    d = df[df[split_col].isin(["train", "val", "test"])].copy()
    text = d[col].fillna("").astype(str)
    if needs_unseg:
        text = text.map(unsegment)
    classes = sorted(d[label_col].unique())
    lab2id = {c: i for i, c in enumerate(classes)}
    d = d.assign(_text=text.values, _label=d[label_col].map(lab2id).values)

    out = {}
    for s in ("train", "val", "test"):
        part = d[d[split_col] == s]
        out[s] = (part["_text"].tolist(), part["_label"].astype(int).tolist(),
                  part["id"].astype(str).tolist())
    return out, classes
