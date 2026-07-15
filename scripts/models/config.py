"""
Experimental design + config for the transformer grid. **Edit here, not in the scripts.**

The grid is `model × word-level × task` (see the paper plan in
`docs/fable_suggestions_130726.md`). Baselines (NB/LR) are already done elsewhere; this
package is the transformer/LLM half, meant to run **locally on Apple Silicon (MPS)**,
falling back to CUDA/CPU, and to Colab only as a last resort.

Only dependency on the rest of the repo is the frozen dataset parquet — this package is
otherwise self-contained (torch, transformers, datasets, scikit-learn, pandas).
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
FROZEN = REPO_ROOT / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT_DIR = REPO_ROOT / "results" / "models"

TASKS = ["genre", "provenance", "period"]

# level name -> (frozen-parquet column, needs_unsegment). "unseg_unicode" is stored
# word-segmented; the loader splits each cuneiform token into codepoints (ASCII tags
# like X/UNK/NUM kept whole) so every level shares one tokenization contract.
LEVELS = {
    "transliteration": ("transliteration", False),
    "lemmatization":   ("lemmatization", False),
    "normalization":   ("normalization", False),
    "unseg_unicode":   ("unicode_masked", True),
}

# Model grid. `family` drives tokenizer handling:
#   subword -> SentencePiece/BPE, no cuneiform in vocab -> optional vocab extension.
#   char    -> CANINE, operates on Unicode codepoints (cuneiform signs = 1 codepoint).
#   byte    -> ByT5 encoder, operates on UTF-8 bytes (cuneiform = 4 bytes/sign).
# `optional: True` models are skipped unless run_grid.py is given --include-optional.
MODELS = {
    "mdeberta":  dict(hf="microsoft/mdeberta-v3-base",              family="subword", max_len=512,  lr=2e-5, batch=16),
    "camelbert": dict(hf="CAMeL-Lab/bert-base-arabic-camelbert-mix", family="subword", max_len=512,  lr=2e-5, batch=16),
    "canine":    dict(hf="google/canine-c",                         family="char",    max_len=2048, lr=2e-5, batch=8),
    # ByT5-small by default (safe on a laptop). Bump to google/byt5-base if memory allows
    # — that's the model the survey found strongest, so -base is the paper-preferred run.
    "byt5":      dict(hf="google/byt5-small",                       family="byte",    max_len=1024, lr=3e-4, batch=8),
    "xlmr":      dict(hf="xlm-roberta-base",                        family="subword", max_len=512,  lr=2e-5, batch=16, optional=True),
}

# --- training hyperparameters (shared) ---
EPOCHS = 10
EARLY_STOP_PATIENCE = 3          # epochs w/o val macro-F1 improvement -> stop
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
SEED = 42
EVAL_BATCH = 32

# Tokenizer handling for the subword models (no cuneiform codepoints natively):
# add the most frequent whitespace tokens the tokenizer would otherwise shatter into
# many pieces, as new vocab items (randomly-initialised embeddings), per (model, level).
# This is the documented "vocab extension" condition; toggle off to see the UNK-collapse
# failure as the result instead.
EXTEND_VOCAB = True
MAX_NEW_TOKENS = 3000            # cap on added tokens per (model, level)
MIN_TOKEN_FREQ = 10              # only add tokens seen >= this many times in TRAIN

# Keep full model checkpoints on disk? (Each is 0.5–1 GB; default off — we keep metrics
# + test predictions only.) Set True if you want to reuse a fine-tuned model.
KEEP_CHECKPOINTS = False


def get_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
