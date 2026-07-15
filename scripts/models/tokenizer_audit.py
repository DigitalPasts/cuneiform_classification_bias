"""
Tokenizer coverage audit — run this FIRST (CPU-only, no training, a few minutes).

Per (model, level), over the TRAIN split of each task's texts (deduped across tasks),
reports:
  - fertility     : subword/char/byte tokens per whitespace word (higher = the tokenizer
                    shatters cuneiform badly)
  - unk_rate      : fraction of tokens that are the UNK id (subword models on cuneiform
                    without vocab extension will spike here — that's the point)
  - seq p50/p95/max : token-length distribution per text
  - pct_truncated : fraction of texts longer than the model's max_len (truncation policy)

Writes `results/models/tokenizer_audit.csv`. This is the diagnostics table for the paper
and tells you whether vocab extension / a longer max_len is needed before the grid.

    python scripts/models/tokenizer_audit.py                    # all models × levels
    python scripts/models/tokenizer_audit.py --models canine byt5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C
import data as D


def audit_one(tokenizer, texts: list[str], max_len: int) -> dict:
    unk_id = getattr(tokenizer, "unk_token_id", None)
    n_tok = n_word = n_unk = 0
    lengths = []
    for t in texts:
        ids = tokenizer(t, add_special_tokens=True, truncation=False)["input_ids"]
        lengths.append(len(ids))
        n_tok += len(ids)
        n_word += max(1, len(t.split()))
        if unk_id is not None:
            n_unk += sum(1 for i in ids if i == unk_id)
    lengths = np.array(lengths) if lengths else np.array([0])
    return {
        "fertility": round(n_tok / max(1, n_word), 3),
        "unk_rate": round(n_unk / max(1, n_tok), 4),
        "seq_p50": int(np.percentile(lengths, 50)),
        "seq_p95": int(np.percentile(lengths, 95)),
        "seq_max": int(lengths.max()),
        "pct_truncated": round(float((lengths > max_len).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(C.MODELS))
    ap.add_argument("--levels", nargs="*", default=list(C.LEVELS))
    args = ap.parse_args()

    from transformers import AutoTokenizer

    # one representative text pool per level = union of the three tasks' TRAIN texts, deduped
    level_texts: dict[str, list[str]] = {}
    for level in args.levels:
        seen, pool = set(), []
        for task in C.TASKS:
            splits, _ = D.get_task_level(task, level)
            for t in splits["train"][0]:
                if t not in seen:
                    seen.add(t)
                    pool.append(t)
        level_texts[level] = pool

    rows = []
    for mkey in args.models:
        spec = C.MODELS[mkey]
        print(f"loading tokenizer: {mkey} ({spec['hf']})")
        tok = AutoTokenizer.from_pretrained(spec["hf"])
        for level in args.levels:
            r = audit_one(tok, level_texts[level], spec["max_len"])
            r.update(model=mkey, level=level, family=spec["family"], max_len=spec["max_len"])
            rows.append(r)
            print(f"  {level:16} fertility={r['fertility']:<6} unk={r['unk_rate']:<7} "
                  f"p95={r['seq_p95']:<5} max={r['seq_max']:<6} trunc={r['pct_truncated']}")

    out = pd.DataFrame(rows)[["model", "family", "level", "max_len", "fertility",
                              "unk_rate", "seq_p50", "seq_p95", "seq_max", "pct_truncated"]]
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.OUT_DIR / "tokenizer_audit.csv", index=False, encoding="utf-8")
    print(f"\nWrote {C.OUT_DIR / 'tokenizer_audit.csv'}")


if __name__ == "__main__":
    main()
