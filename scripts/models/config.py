"""
Experimental design + config for the transformer grid. **Edit here, not in the scripts.**

The grid is `model × word-level × task`, each cell trained with a small learning-rate
sweep (LR selected on VAL macro-F1) and repeated over several seeds. Design and its
rationale: `docs/worklog.md` §9.1. Runs locally on CUDA (RTX 4090), falling back to
MPS/CPU.

Only dependency on the rest of the repo is the frozen dataset parquet — this package is
otherwise self-contained (torch, transformers, datasets, scikit-learn, pandas).
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
FROZEN = REPO_ROOT / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT_DIR = REPO_ROOT / "results" / "models"
RUNS_DIR = OUT_DIR / "runs"            # one JSON + one test-prediction CSV per run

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

# Model grid (worklog §9.1). `family` drives tokenizer handling:
#   subword -> SentencePiece/BPE, no cuneiform in vocab -> optional vocab extension.
#   char    -> CANINE, operates on Unicode codepoints (cuneiform signs = 1 codepoint).
#   byte    -> ByT5 encoder, operates on UTF-8 bytes (cuneiform = 4 bytes/sign).
# Per model:
#   lrs        learning rates swept (selected on VAL macro-F1; see SWEEP_SCOPE)
#   batch      per-device train batch; grad_accum multiplies it (effective batch)
#   grad_ckpt  gradient checkpointing (memory for speed; ByT5-base on 24 GB)
# `optional: True` models are skipped unless run_grid.py is given --include-optional.
MODELS = {
    "mdeberta":  dict(hf="microsoft/mdeberta-v3-base",              family="subword", max_len=512,
                      lrs=[1e-5, 2e-5, 5e-5], batch=16, grad_accum=1),
    # replaces XLM-R (worklog §9.1). Gemma-2 tokenizer; check its cuneiform handling in
    # the tokenizer audit. Needs transformers with ModernBERT support.
    "mmbert":    dict(hf="jhu-clsp/mmBERT-base",                    family="subword", max_len=512,
                      lrs=[1e-5, 3e-5, 5e-5], batch=16, grad_accum=1),
    "camelbert": dict(hf="CAMeL-Lab/bert-base-arabic-camelbert-mix", family="subword", max_len=512,
                      lrs=[1e-5, 2e-5, 5e-5], batch=16, grad_accum=1),
    "canine":    dict(hf="google/canine-c",                         family="char",    max_len=2048,
                      lrs=[1e-5, 2e-5, 5e-5], batch=8, grad_accum=2),
    # ByT5-base in the main grid; size scaling is future work (worklog §9.1).
    "byt5":      dict(hf="google/byt5-base",                        family="byte",    max_len=1024,
                      lrs=[1e-4, 3e-4, 1e-3], batch=4, grad_accum=4, grad_ckpt=True),
}

# --- learning-rate sweep + seeds (worklog §9.1) ---
SEEDS = [42, 43, 44]       # SEEDS[0] is the sweep seed; the others run at the selected LR
# Where the LR is selected (always on VAL macro-F1, using SEEDS[0]):
#   "per_cell"  - sweep every (model, task, level) cell separately (each configuration
#                 tuned on its own, as La Rosa et al. recommend; len(lrs)× the runs)
#   "per_level" - sweep (model, level) on SWEEP_TASK only, reuse that LR for the other
#                 tasks (cheaper: the sweep costs len(lrs)× on one task instead of three)
SWEEP_SCOPE = "per_cell"
SWEEP_TASK = "genre"       # used only when SWEEP_SCOPE == "per_level"
# Run the extra seeds (SEEDS[1:]) on every cell, or only on cells listed here
# (as (model, task, level) tuples). None = every cell.
SEED_CELLS: list[tuple[str, str, str]] | None = None

# --- training hyperparameters (shared) ---
EPOCHS = 10
EARLY_STOP_PATIENCE = 3          # epochs w/o val macro-F1 improvement -> stop
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
EVAL_BATCH = 32
BF16 = True                      # used only on CUDA devices that support bf16

# Tokenizer handling for the subword models (no cuneiform codepoints natively):
# add the most frequent whitespace tokens the tokenizer would otherwise shatter into
# many pieces, as new vocab items (randomly-initialised embeddings), per (model, level).
# This is the documented "vocab extension" condition; toggle off to see the UNK-collapse
# failure as the result instead.
EXTEND_VOCAB = True
MAX_NEW_TOKENS = 3000            # cap on added tokens per (model, level)
MIN_TOKEN_FREQ = 10              # only add tokens seen >= this many times in TRAIN

# Runtime + GPU energy per run (worklog §9.1). Energy comes from the NVML
# total-energy counter (needs `nvidia-ml-py`); it covers the WHOLE GPU, so don't run
# other GPU jobs alongside the grid. Ignored on non-NVIDIA devices.
LOG_ENERGY = True

# Keep full model checkpoints on disk? (Each is 0.5–2 GB; default off — we keep metrics
# + test predictions only.) Set True if you want to reuse a fine-tuned model.
KEEP_CHECKPOINTS = False


def get_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_tag(model: str, task: str, level: str, lr: float, seed: int) -> str:
    """File stem of one run, e.g. 'mdeberta_genre_normalization_lr2e-05_s42'."""
    return f"{model}_{task}_{level}_lr{lr:.0e}_s{seed}"
