# Model-grid guide — running the transformer grid

How to run the transformer grid (model × word level × task) on the chunked corpus. The
grid runs locally on the lab workstation (NVIDIA RTX 4090, 24 GB, CUDA); the code is
device-agnostic, so the same commands work on Apple Silicon (MPS), CPU or Colab.

The grid needs **only** the chunked dataset (plus the frozen one, for text-level
scoring) and PyTorch/Transformers: no oracc-parser, no ORACC data, no re-parsing.

Background reading (in `docs/`): `worklog.md` (current state: corpus, labels, splits,
baselines, sensitivity; **§9.1 = the current grid design**), `fable_suggestions_130726.md`
(the July plan: tokenizer handling, truncation, statistics; its model lineup is
superseded by worklog §9.1), `data/dataset/frozen/DATA_CARD.md` (the dataset) and
`data/dataset/chunked/CHUNK_CARD.md` (the chunking, worklog §2b). Env and implementation
findings: worklog §9.2.

> **Status (2026-11-27): ready to run; grid not yet run.** Corpus refrozen (ctij added,
> NFC, cross-project duplicates removed; worklog §2c). Pre-grid audit done (worklog §9.3):
> data checks, tokenizer fixes, one-epoch smoke runs of all five models on the chunked
> corpus, a multi-epoch checkpoint/early-stopping/best-reload test, and a dry run of
> `run_grid.py`. **Budget fixed: option B** (`SWEEP_SCOPE="per_level"`, 3 seeds on every
> cell): 220 runs, ~5.6 GPU-days at 7 epochs.

## The data

The models train on **`data/dataset/chunked/corpus_chunked.parquet`** (`config.DATASET`),
derived from the frozen corpus `data/dataset/frozen/corpus_frozen.parquet` by
`scripts/corpus/chunk_corpus.py`. Texts longer than 100 normalization words are cut at
line boundaries into near-equal chunks, so nothing is truncated by the models (≤0.4% of
chunks exceed any model's limit). Each chunk is one unit with its parent's labels and
**frozen per-task 80/10/10 split**, so all chunks of a text are in the same split.
16,316 texts → 29,838 units; 5,603 texts split. Details and per-class distributions:
`CHUNK_CARD.md` and worklog §2b.

Every run is scored twice: per **chunk**, and per **text** (the chunk class
probabilities averaged over each `parent_id`, then argmax). LR selection and early
stopping use chunk-level VAL macro-F1. The NB/LR baselines have a matching `--chunked`
run (`results/baselines/chunked/`). Set `config.DATASET = config.FROZEN` to train on
whole texts instead.

## The model code (`scripts/models/`)

All design choices live in **`scripts/models/config.py`**: models and their LR sweep
values, seeds, the sweep scope (`SWEEP_SCOPE`: `per_cell` or `per_level`), which cells
get the extra seeds (`SEED_CELLS`), bf16, gradient checkpointing, energy logging, and
the `EXTEND_VOCAB` / `KEEP_CHECKPOINTS` switches. Edit them there, not in the scripts.

| file | what it does |
|---|---|
| `config.py` | the grid, sweep/seed protocol and all hyperparameters (**edit here**) |
| `data.py` | loads the chunked dataset → per (task, level) train/val/test (+ unit ids); chunk → text aggregation |
| `modeling.py` | builds each model/tokenizer; ByT5 encoder head; subword vocab extension |
| `tokenizer_audit.py` | fertility / UNK rate / sequence-length table (**run first, CPU-only**) |
| `calibrate_chunk_cap.py` | how many chunks exceed each model's limit at a given chunk cap (CPU) |
| `train.py` | fine-tunes ONE run (model × level × task × LR × seed), logs runtime + GPU energy |
| `run_grid.py` | LR sweep → selection on VAL → seeds; resumable; `--plan` counts runs |
| `score_length_bands.py` | per-length-band test scores from the saved predictions |
| `energy.py` | wall-clock + GPU energy (NVML counter) per run |

Outputs (`results/models/`): per run `runs/<tag>.json`, `runs/<tag>_test_preds.csv`
(per chunk) and `runs/<tag>_test_text_preds.csv` (per text); `runs.csv` (all runs),
`selected_lr.csv`, `summary.csv` (per cell at the selected LR, mean ± sd over seeds, chunk-
and text-level metrics, runtime/energy), `length_bands_runs.csv`,
`length_bands_summary.csv` (both units), `tokenizer_audit.csv`.

Models (decided, worklog §9.1): **mDeBERTa-v3-base**, **mmBERT-base** (replaces XLM-R),
**CAMeLBERT-mix**, **CANINE-c**, **ByT5-base** (encoder + mean-pool head; base only, ByT5
size scaling is future work). Levels: transliteration, lemmatization, normalization,
unsegmented unicode. Tasks: genre, provenance, period.

Protocol: each model's learning rate is chosen from a small sweep (~3 values) on VAL
macro-F1, and runs are repeated over ≥3 seeds (report mean ± sd). Why: with one shared
recipe, model-family comparisons on Akkadian can be artefacts of the learning rate
(La Rosa et al., MRL 2026).

## Run order

**0. Environments.** Two envs, both separate from the data pipeline's `oracc_bias`:
- `oracc_models` (transformers 5): mmBERT, CAMeLBERT, CANINE, ByT5;
- `oracc_models_t4` (transformers 4): **mDeBERTa only**. Under transformers 5,
  mDeBERTa's training diverges to NaN (worklog §9.2). `train.py` refuses to run a model
  in the wrong env, and `run_grid.py` skips it.
```bash
conda create -n oracc_models python=3.12 -y
conda activate oracc_models
# CUDA build of torch first: pick the CUDA 12.x wheel at https://pytorch.org/get-started/
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-models.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect True

conda create -n oracc_models_t4 python=3.12 -y      # the same, with the v4 requirements
conda activate oracc_models_t4
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-models-t4.txt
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

**2. Smoke-test one cheap run per model** (checks the pipeline, device, memory, and
gives the per-run wall-clock for budgeting). A run with `--epochs` writes to
`results/models/smoke/`, so it never counts as a grid run:
```bash
python scripts/models/train.py --model camelbert --task period --level normalization --epochs 1
python scripts/models/train.py --model byt5 --task period --level unseg_unicode --epochs 1
# in oracc_models_t4:
python scripts/models/train.py --model mdeberta --task period --level unseg_unicode --epochs 1
```
Confirm it prints `device=cuda`, a GPU energy figure, and writes the JSON + both
prediction CSVs. Run ByT5 on `unseg_unicode` (the longest inputs) to check memory.

**3. Budget, then run the grid.** `--plan` counts the runs (no training). With the
chosen config (`SWEEP_SCOPE="per_level"` on genre, 3 LRs, 3 seeds on every cell) the full
grid is **220 runs**: 60 sweep + 160 seed runs (the seed-42 run of provenance/period at
the genre-selected LR, plus seeds 43/44 everywhere). Measured cost ≈ 1,560 s per epoch
summed over the five models (ByT5 71%), i.e. ~5.6 days at 7 epochs (worklog §9.3).
`SEED_CELLS = []` first gives the 100-run "1 seed per cell" grid (~2.5 days); setting it
back to `None` then adds the extra seeds (finished runs are skipped). The per-cell sweep
(`SWEEP_SCOPE="per_cell"`) would be 300 runs.

**Before a multi-day run:** check `nvidia-smi` is free (no SynthCuneiform3D Blender
jobs: the energy counter measures the whole GPU, and a concurrent job crashed a run
before); pause Windows Update and disable sleep, so the machine does not reboot or
suspend mid-grid; NVIDIA Control Panel → "CUDA – Sysmem Fallback Policy" → "Prefer No
Sysmem Fallback" (worklog §9.2), so an oversized batch fails fast instead of crawling.
```bash
python scripts/models/run_grid.py --plan
python scripts/models/run_grid.py --models mmbert camelbert           # oracc_models
python scripts/models/run_grid.py --models mdeberta                  # oracc_models_t4
python scripts/models/run_grid.py --models canine
python scripts/models/run_grid.py --models byt5
```
Both envs write to the same `results/models/runs/`; run `--summary-only` from either.
Resumable: finished runs (`runs/<tag>.json`) are skipped. Per model it runs the LR sweep
(seed `SEEDS[0]`), selects each cell's LR on **VAL** macro-F1, then runs the other
seeds at that LR. `--phase sweep|seeds` runs one phase only.

**4. Collect results:**
```bash
python scripts/models/run_grid.py --summary-only      # runs.csv, selected_lr.csv, summary.csv
python scripts/models/score_length_bands.py           # length_bands_*.csv
```

## Device / memory notes

- **CUDA (RTX 4090, 24 GB):** bf16 is on by default (`BF16`). Every model trains with
  effective batch 16 and **no gradient checkpointing**. ByT5-base uses batch 2 ×
  accumulation 8 at 2,048 bytes, with a 17.2 GiB worst-case peak (worklog §9.2). If a model
  OOMs, lower its `batch` and raise `grad_accum` in `config.py` (same effective batch)
  rather than dropping to ByT5-small.
- **Windows:** past 24 GiB the driver silently spills GPU memory into system RAM and
  runs 40–100× slower, so an oversized batch looks like a hang. Set NVIDIA Control Panel →
  "CUDA – Sysmem Fallback Policy" → "Prefer No Sysmem Fallback" to get an OOM error
  instead.
- **Energy** is the NVML counter for the whole GPU: run nothing else on the card while
  the grid runs. Needs `nvidia-ml-py` (in `requirements-models.txt`).
- **transformers versions:** the code runs under v5 (`oracc_models`: 5.23.0) and v4
  (`oracc_models_t4`: 4.57.6), switching the `TrainingArguments` names by version
  (`train._version_args`). mmBERT needs v5 (ModernBERT); mDeBERTa needs v4. Under v5,
  ByT5's checkpoints are safetensors-only: the wrapper's `state_dict` drops the tied
  embedding alias and makes strided tensors contiguous so they can be saved.
- **ByT5** works on bytes; cuneiform is 4 bytes/sign, so sequences are long, hence
  `max_len` 2,048 (chosen with the chunk cap, worklog §2b).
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
   weighted-F1 per model × level × task, **per chunk and per text**), as mean ± sd over
   seeds, with the LR each model's sweep selected.
1b. **Per-length-band test scores** (real-token bands 10–14 / 15–19 / 20–24 / 25+) from
   the saved test predictions. Continues the sensitivity analysis (worklog §6b).
2. **Tokenizer diagnostics:** `results/models/tokenizer_audit.csv`, plus the vocab
   tokens added per cell.
3. **Per-class breakdowns**, especially provenance (are the small cities learned at
   all?). The `runs/<tag>_test_preds.csv` / `_test_text_preds.csv` files hold the test
   predictions for confusion matrices.
4. **Exact config:** any deviation from `config.py` defaults (batch sizes, epochs,
   `EXTEND_VOCAB`, `max_len`, LR sweep values, seeds) and why.
5. **Truncation actually applied** (max_len per family; ≤0.4% of chunks after chunking,
   `data/dataset/chunked/cap_calibration.csv`).
6. **Compute + environment:** device, wall-clock **and GPU energy (Wh)** per run and in
   total, torch/transformers versions, retries or failures. Reported in the paper.
7. **Anything surprising:** crashes, NaNs, a level or model that behaves oddly.
