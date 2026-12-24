"""
Tokenizer audit AFTER vocabulary extension: what the subword models actually saw.

`tokenizer_audit.py` reports the native tokenizers. In training, the subword models
(mDeBERTa, mmBERT, CAMeLBERT) get `modeling.extend_tokenizer` applied to the TRAIN texts
of the run, which adds frequent shattered/UNK words (and UNK characters) as new tokens
whose embeddings start at the mean of the pretrained embeddings. This script repeats
that extension per (model, level) on the genre TRAIN split (the split the learning rate
was selected on) and reports, over the TRAIN texts:

  n_added        tokens added by the extension
  fertility      tokens per whitespace word (per sign at the Unicode level)
  unk_rate       share of tokens that are UNK
  new_tok_share  share of tokens that are ADDED tokens, i.e. start from the mean
                 embedding and have to be learned during fine-tuning
  types_new      share of distinct token types in the text that are added tokens
  seq_p95        95th-percentile unit length in tokens, special tokens included (as in
                 tokenizer_audit.py)
  pct_over       share of units longer than the model's max_len

For CANINE (hashed codepoints) and ByT5 (UTF-8 bytes) there is no extension; for ByT5
the script reports bytes per word and, at the Unicode level, how many distinct byte
prefixes the signs share (every sign in U+12000-U+1254F starts with the same 2 bytes).

    PYTHONUTF8=1 python scripts/models/tokenizer_audit_extended.py
Writes results/models/tokenizer_audit_extended.csv.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C  # noqa: E402
import data as D  # noqa: E402
import modeling as M  # noqa: E402


def main() -> None:
    import argparse
    import transformers
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(C.MODELS),
                    help="run only these; their rows replace any existing ones in the CSV. "
                         "Run mDeBERTa in the transformers-4 env (README.md, Environments), as trained.")
    a = ap.parse_args()
    rows = []
    for mkey in a.models:
        spec = C.MODELS[mkey]
        for level in C.LEVELS:
            splits, _ = D.get_task_level("genre", level)
            texts = splits["train"][0]
            tok = AutoTokenizer.from_pretrained(spec["hf"])
            old = len(tok)
            n_added = M.extend_tokenizer(tok, texts) if spec["family"] == "subword" else 0
            unk = getattr(tok, "unk_token_id", None)
            n_tok = n_word = n_unk = n_new = 0
            n_special = tok.num_special_tokens_to_add()
            lengths = []
            types, new_types = Counter(), set()
            for t in texts:
                ids = tok(t, add_special_tokens=False, truncation=False)["input_ids"]
                n_tok += len(ids)
                lengths.append(len(ids) + n_special)
                n_word += max(1, len(t.split()))
                n_unk += sum(1 for i in ids if unk is not None and i == unk)
                n_new += sum(1 for i in ids if i >= old)
                types.update(ids)
            new_types = {i for i in types if i >= old}
            r = {"model": mkey, "family": spec["family"], "level": level,
                 "transformers": transformers.__version__,
                 "n_train_units": len(texts), "n_added": n_added,
                 "fertility": round(n_tok / max(1, n_word), 3),
                 "unk_rate": round(n_unk / max(1, n_tok), 4),
                 "new_tok_share": round(n_new / max(1, n_tok), 4),
                 "types_new": round(len(new_types) / max(1, len(types)), 4),
                 "seq_p95": int(np.percentile(lengths, 95)),
                 "pct_over": round(float(np.mean(np.array(lengths) > spec["max_len"])), 4)}
            if level == "unseg_unicode":
                signs = Counter(ch for t in texts for ch in t if ord(ch) >= 0x12000)
                r["n_sign_types"] = len(signs)
                r["sign_prefixes_2byte"] = len({ch.encode("utf-8")[:2] for ch in signs})
            rows.append(r)
            print(r, flush=True)
    out = pd.DataFrame(rows)
    path = C.OUT_DIR / "tokenizer_audit_extended.csv"
    if path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old[~old.model.isin(a.models)], out], ignore_index=True)
        order = {m: i for i, m in enumerate(C.MODELS)}
        out = out.sort_values("model", key=lambda s: s.map(order), kind="stable")
    out.to_csv(path, index=False)
    print(f"wrote {C.OUT_DIR / 'tokenizer_audit_extended.csv'}")


if __name__ == "__main__":
    main()
