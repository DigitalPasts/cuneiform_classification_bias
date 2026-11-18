"""
Load the frozen dataset → per (task, level) train/val/test texts + integer labels.

Self-contained: reads only `data/dataset/frozen/corpus_frozen.parquet`. Each task uses
its own frozen 80/10/10 split (the `split_<task>` column); texts excluded from a task
have "" there and are skipped. Label ids are assigned by sorting the task's class names,
so they're stable across models/levels/runs.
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
    if not C.FROZEN.exists():
        raise FileNotFoundError(
            f"{C.FROZEN} missing — get it from the shared repo, or regenerate with "
            "`python scripts/corpus/freeze_dataset.py`.")
    return pd.read_parquet(C.FROZEN)


def get_task_level(task: str, level: str) -> tuple[dict[str, tuple[list[str], list[int], list[str]]], list[str]]:
    """Returns ({'train':(texts,labels,ids), 'val':…, 'test':…}, class_names).
    `ids` are the frozen-corpus text ids (for joining predictions to e.g. `real_tokens`)."""
    df = load_frozen()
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
