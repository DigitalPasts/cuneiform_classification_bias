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
# The models train and evaluate on the CHUNKED corpus (worklog §2b): long texts cut at
# line boundaries into units that fit every model's input limit, each with its parent's
# labels and split. Scores are reported per chunk AND per text (chunk probabilities
# averaged over each parent text). Set DATASET = FROZEN for the unchunked texts.
CHUNKED = REPO_ROOT / "data" / "dataset" / "chunked" / "corpus_chunked.parquet"
DATASET = CHUNKED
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
#   eval_batch per-device eval/predict batch (default EVAL_BATCH); no effect on scores
#   grad_ckpt  gradient checkpointing (memory for speed; default off, and no model uses
#              it: it doesn't change training, only memory and runtime/energy)
#   transformers  required transformers major version ("<5" / ">=5"); train.py refuses
#                 to run the model otherwise (see transformers_why)
# `optional: True` models are skipped unless run_grid.py is given --include-optional.
MODELS = {
    # Runs in the transformers-4 env (`oracc_models_t4`, MODEL_GRID_GUIDE.md): under
    # transformers 5.23 its fp32 forward pass turns NaN after one optimizer step (also on
    # CPU, any data/vocab setting); identical setup under 4.57.6 trains normally.
    "mdeberta":  dict(hf="microsoft/mdeberta-v3-base",              family="subword", max_len=512,
                      lrs=[1e-5, 2e-5, 5e-5], batch=16, grad_accum=1,
                      transformers="<5",
                      transformers_why="DeBERTa-v2 under transformers 5 diverges to NaN "
                                       "(worklog §9.2)."),
    # replaces XLM-R (worklog §9.1). Gemma-2 tokenizer (byte fallback on cuneiform).
    # Needs transformers with ModernBERT support (the v5 env).
    "mmbert":    dict(hf="jhu-clsp/mmBERT-base",                    family="subword", max_len=512,
                      lrs=[1e-5, 3e-5, 5e-5], batch=16, grad_accum=1),
    "camelbert": dict(hf="CAMeL-Lab/bert-base-arabic-camelbert-mix", family="subword", max_len=512,
                      lrs=[1e-5, 2e-5, 5e-5], batch=16, grad_accum=1),
    "canine":    dict(hf="google/canine-c",                         family="char",    max_len=2048,
                      lrs=[1e-5, 2e-5, 5e-5], batch=8, grad_accum=2,
                      eval_batch=8),   # 32 (17.7 GiB peak) spilled from the 2nd grid run on (2026-11-29)
    # ByT5-base in the main grid; size scaling is future work (worklog §9.1).
    # 2,048 bytes: cuneiform is 4 UTF-8 bytes/sign, so the 100-word chunks need it at the
    # unicode level (calibrate_chunk_cap.py). Batch 2 x accum 8 = effective 16 like every
    # other model; no gradient checkpointing (none of the models use it): worst case
    # 17.2 GiB on the 24 GB RTX 4090 (worklog §9.2 memory probe).
    "byt5":      dict(hf="google/byt5-base",                        family="byte",    max_len=2048,
                      lrs=[1e-4, 3e-4, 1e-3], batch=2, grad_accum=8,
                      eval_batch=8),   # eval at 2,048: 3.7 GiB peak; 32 spilled (§9.2)
}

# --- learning-rate sweep + seeds (worklog §9.1) ---
SEEDS = [42, 43, 44]       # SEEDS[0] is the sweep seed; the others run at the selected LR
# Where the LR is selected (always on VAL macro-F1, using SEEDS[0]):
#   "per_cell"  - sweep every (model, task, level) cell separately (each configuration
#                 tuned on its own, as La Rosa et al. recommend; len(lrs)× the runs)
#   "per_level" - sweep (model, level) on SWEEP_TASK only, reuse that LR for the other
#                 tasks (cheaper: the sweep costs len(lrs)× on one task instead of three)
SWEEP_SCOPE = "per_level"  # chosen 2026-11-27 (budget option B: 220 runs, ~7 days at 7 epochs)
SWEEP_TASK = "genre"       # used only when SWEEP_SCOPE == "per_level"
# Frozen LR selection (2026-12-13): after the label fixes, genre and provenience were
# retrained at the LRs the original sweep selected, without a new sweep (the old genre
# sweep runs are archived in archive/grid_e10_p3_labels_2026-12-12/). When this file
# exists in an output folder, run_grid.select_lr reads each cell's LR from it instead of
# from the sweep runs. Columns model,task,level,lr,sweep_val_f1_macro (the old sweep's val).
FIXED_LRS_NAME = "fixed_lrs.csv"
# Run the extra seeds (SEEDS[1:]) on every cell, or only on cells listed here
# (as (model, task, level) tuples). None = every cell.
SEED_CELLS: list[tuple[str, str, str]] | None = None

# --- training hyperparameters (shared) ---
EPOCHS = 10
EARLY_STOP_PATIENCE = 3          # epochs w/o val macro-F1 improvement -> stop
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
EVAL_BATCH = 32                  # per-model override: `eval_batch` (affects speed/memory only)
BF16 = True                      # used only on CUDA devices that support bf16

# Tokenizer handling for the subword models (no cuneiform codepoints natively):
# add the most frequent whitespace tokens the tokenizer would otherwise shatter into
# pieces or map to UNK, as new whole-word vocab items (mean-initialised embeddings),
# per (model, level). See modeling.maybe_extend_vocab.
# This is the documented "vocab extension" condition; toggle off to see the UNK-collapse
# failure as the result instead.
EXTEND_VOCAB = True
MAX_NEW_TOKENS = 3000            # cap on added tokens per (model, level)
MIN_TOKEN_FREQ = 10              # only add tokens seen >= this many times in TRAIN
# Initialization of the added embeddings (modeling.init_new_embeddings); the main grid
# uses "mean". The others are the follow-up of 2026-12-23 (run_grid.py --init):
#   mean      every added token = the mean of all pretrained embeddings (all identical)
#   readings  cuneiform signs only: the unweighted mean over the sign's readings in the
#             sign list (SIGN_LIST), homophone indices stripped (dur₅ -> dur) and forms
#             that become identical counted once, each embedded as the mean of its pieces under
#             the ORIGINAL tokenizer (as Zwebner et al. 2026, Eq. 1), ignoring the
#             word-boundary marker and UNK; every other added token (tags such as NUM)
#             keeps "mean", so only the signs differ
# (Eq. 1 on the sign itself is not an option: its pieces are UNK for mDeBERTa/CAMeLBERT
# and its UTF-8 bytes for mmBERT, which carry nothing about the sign.)
EMB_INIT = "mean"
SIGN_LIST = REPO_ROOT / "data" / "sign_list" / "sign_readings.csv"   # from oracc-parser 0.1.7
# Save the added tokens' embeddings (and a fixed sample of pretrained rows) before and
# after training, to <RUNS_DIR>/<tag>_emb.pt, for scripts/analysis/embedding_drift.py.
SAVE_EMB = False
N_BASE_SAMPLE = 1000             # pretrained rows saved alongside, as the reference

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
