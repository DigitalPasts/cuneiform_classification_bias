# Model-grid guide — running the transformer grid

How to run the transformer grid (model × word level × task) on the frozen corpus. The
grid runs locally on the lab workstation (NVIDIA RTX 4090, 24 GB, CUDA); the code is
device-agnostic, so the same commands work on Apple Silicon (MPS), CPU or Colab.

The grid needs **only** the frozen dataset and PyTorch/Transformers: no oracc-parser, no
ORACC data, no re-parsing.

Background reading (in `docs/`): `worklog.md` (current state: corpus, labels, splits,
baselines, sensitivity; **§9.1 = the current grid design**), `fable_suggestions_130726.md`
(the July plan: tokenizer handling, truncation, statistics; its model lineup is
superseded by worklog §9.1) and `data/dataset/frozen/DATA_CARD.md` (the dataset).

> **Status (2026-11-18): the code is behind the design.** The decided grid (worklog §9.1)
> uses mmBERT instead of XLM-R, ByT5-base, a per-model learning-rate sweep, multiple
> seeds, per-length-band test scores and runtime/energy logging. `scripts/models/` does
> not implement these yet (it still has XLM-R, ByT5-small, one fixed LR, one seed).
> Implement them before step 3 below; until then the commands run the old configuration.

## The data

One self-contained file: **`data/dataset/frozen/corpus_frozen.parquet`**. Each row has
the four word levels, the three task labels and the three **frozen per-task 80/10/10
splits**. Use the splits exactly: the NB/LR baselines use the same ones, so the numbers
are comparable. Corpus size, classes and split sizes are in `DATA_CARD.md`.

## The model code (`scripts/models/`)

All design choices live in **`scripts/models/config.py`**: models, hyperparameters,
sequence lengths, and the `EXTEND_VOCAB` / `KEEP_CHECKPOINTS` switches. Edit them there,
not in the scripts.

| file | what it does |
|---|---|
| `config.py` | the grid + all hyperparameters (**edit here**) |
| `data.py` | loads the frozen dataset → per (task, level) train/val/test |
| `modeling.py` | builds each model/tokenizer; ByT5 encoder head; subword vocab extension |
| `tokenizer_audit.py` | fertility / UNK rate / sequence-length table (**run first, CPU-only**) |
| `train.py` | fine-tunes ONE cell (model × level × task) |
| `run_grid.py` | runs the whole grid, resumable, collects `summary.csv` |

Models (decided, worklog §9.1): **mDeBERTa-v3-base**, **mmBERT-base** (replaces XLM-R),
**CAMeLBERT-mix**, **CANINE-c**, **ByT5-base** (encoder + mean-pool head; base only, ByT5
size scaling is future work). Levels: transliteration, lemmatization, normalization,
unsegmented unicode. Tasks: genre, provenance, period.

Protocol: each model's learning rate is chosen from a small sweep (~3 values) on VAL
macro-F1, and runs are repeated over ≥3 seeds (report mean ± sd). Why: with one shared
recipe, model-family comparisons on Akkadian can be artefacts of the learning rate
(La Rosa et al., MRL 2026).

## Run order

**0. Environment.** Use a separate env from the data pipeline's `oracc_bias`, so the
torch stack doesn't touch it:
```bash
conda create -n oracc_models python=3.12 -y
conda activate oracc_models
# CUDA build of torch first: pick the CUDA 12.x wheel at https://pytorch.org/get-started/
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-models.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect True
python -c "import pandas as pd; print(pd.read_parquet('data/dataset/frozen/corpus_frozen.parquet').shape)"
```
On Windows, also `set PYTHONUTF8=1` (cuneiform text in logs).

**1. Tokenizer coverage audit** (CPU, a few minutes; do this before any training):
```bash
python scripts/models/tokenizer_audit.py      # -> results/models/tokenizer_audit.csv
```
Expect a high **UNK rate** and **fertility** for the subword models (mDeBERTa, CAMeLBERT)
on the unicode level; this is what motivates the vocab extension. Check whether mmBERT's
Gemma-2 tokenizer falls back to bytes on cuneiform (low UNK, high fertility) rather than
UNK. Note `pct_truncated` per model × level. **This table goes in the paper.**

**2. Smoke-test one cheap cell** (checks the pipeline + device):
```bash
python scripts/models/train.py --model camelbert --task period --level normalization --epochs 1
```
Confirm it prints `device=cuda` and writes `results/models/camelbert_period_normalization.json`.

**3. Run the grid** (resumable: safe to stop and restart; finished cells are skipped).
Fast subword models first, then CANINE, then ByT5 (heaviest). The commands below are the
current ones; the LR-sweep / seed flags are still to be added (see the status note above):
```bash
python scripts/models/run_grid.py --models mdeberta camelbert
python scripts/models/run_grid.py --models canine
python scripts/models/run_grid.py --models byt5
```
That is 5 models × 4 levels × 3 tasks = 60 cells, times the LR-sweep values and seeds.
Use the smoke test's wall-clock to decide whether seeds run on every cell or only on the
headline cells.

**4. Collect results:**
```bash
python scripts/models/run_grid.py --summary-only   # -> results/models/summary.csv
```

## Device / memory notes

- **CUDA (RTX 4090, 24 GB):** not yet tested on this card. If a model OOMs (ByT5-base is
  the likeliest), use bf16 + gradient checkpointing and lower `batch` in `config.py` with
  gradient accumulation, rather than dropping to ByT5-small.
- **mmBERT** needs a `transformers` version with ModernBERT support (bump
  `requirements-models.txt`, currently `>=4.44`).
- **ByT5** works on bytes; cuneiform is 4 bytes/sign, so sequences are long. `max_len` is
  capped at 1024 by default (see the audit for how much that truncates).
- **Apple Silicon:** `export PYTORCH_ENABLE_MPS_FALLBACK=1` before every run.
- **DeBERTa-v3** needs `sentencepiece` (in the requirements). **ByT5** uses a custom
  encoder + mean-pool classification head (`modeling.ByT5ForSequenceClassification`).
- **Vocab extension** (`EXTEND_VOCAB=True`) adds frequent cuneiform/transliteration tokens
  to the subword vocabularies so they aren't all UNK; the number added per cell is stored
  in each result JSON (`vocab_added`). For a "native tokenizer" contrast, set
  `EXTEND_VOCAB=False` and record it.

## Record as you go: `docs/worklog_models.md`

Keep `docs/worklog_models.md` (a template) up to date while the grid runs. What the
paper needs:

1. **Main results grid:** `results/models/summary.csv` (test accuracy, macro-F1,
   weighted-F1 per model × level × task), as mean ± sd over seeds, with the LR each
   model's sweep selected.
1b. **Per-length-band test scores** (real-token bands 10–14 / 15–19 / 20–24 / 25+) from
   the saved test predictions. Continues the sensitivity analysis (worklog §6b).
2. **Tokenizer diagnostics:** `results/models/tokenizer_audit.csv`, plus the vocab
   tokens added per cell.
3. **Per-class breakdowns**, especially provenance (are the small cities learned at
   all?). The `_preds.npy` files hold test predictions for confusion matrices.
4. **Exact config:** any deviation from `config.py` defaults (batch sizes, epochs,
   `EXTEND_VOCAB`, `max_len`, LR sweep values, seeds) and why.
5. **Truncation actually applied** (max_len per family) and its impact.
6. **Compute + environment:** device, wall-clock **and GPU energy (Wh)** per run and in
   total, torch/transformers versions, retries or failures. Reported in the paper.
7. **Anything surprising:** crashes, NaNs, a level or model that behaves oddly.
