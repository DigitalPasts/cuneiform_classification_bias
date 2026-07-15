# Collaborator guide — running the transformer grid

Hi! Thanks for running the models. **Everything you need is in this repo**; you should
not have to touch the ORACC data pipeline or re-parse anything. This guide is written to
be followed top-to-bottom, by you and/or your Claude Code agent.

## What this project is (2 minutes)

We study how **layers of scholarly interpretation** on cuneiform (transliteration →
lemmatization → normalization → Unicode) inject *editorial bias* into NLP. We classify
Akkadian texts by **genre / provenance / period**, comparing **word levels × models ×
tokenizers**. NB/Logistic-Regression baselines are already done; **your job is the
transformer grid**.

Read these first (all in `docs/`, now committed):
- **`docs/worklog.md`** — the full current state of the project (corpus, labels, splits,
  baselines). Start here.
- **`docs/fable_suggestions_130726.md`** — the strategic plan: model choices, tokenizer
  handling, truncation, the statistics section, compute budget. The design rationale.
- **`docs/oracc_parser_gaps.md`** — package quirks (mostly not your concern).
- **`data/dataset/frozen/DATA_CARD.md`** — the dataset you'll train on.

## The data

One self-contained file: **`data/dataset/frozen/corpus_frozen.parquet`** (13,447 texts).
Each row has the four word levels, the three task labels, and the three **frozen 80/10/10
splits** (one split per task — use them exactly, they're shared with the baselines so
numbers are comparable). Load it with pandas; the model code already does this for you.

## The model code (`scripts/models/`)

Self-contained (only needs the frozen parquet + PyTorch/Transformers). **Design lives in
`scripts/models/config.py`** — edit models, hyperparameters, sequence lengths, and the
`EXTEND_VOCAB` / `KEEP_CHECKPOINTS` switches there, not in the scripts.

| file | what it does |
|---|---|
| `config.py` | the grid + all hyperparameters (**edit here**) |
| `data.py` | loads the frozen dataset → per (task, level) train/val/test |
| `modeling.py` | builds each model/tokenizer; ByT5 encoder head; subword vocab extension |
| `tokenizer_audit.py` | fertility / UNK-rate / seq-length table (**run first, CPU-only**) |
| `train.py` | fine-tune ONE cell (model × level × task) |
| `run_grid.py` | run the whole grid, resumable, collects `summary.csv` |

Models (in `config.py`): **mDeBERTa-v3**, **CAMeLBERT-mix**, **CANINE-c**, **ByT5**
(small by default — bump to base if memory allows; base is the paper-preferred run),
and **XLM-R** (optional). Word levels: transliteration, lemmatization, normalization,
unsegmented-unicode. Tasks: genre, provenance, period.

## Run order (do these in sequence)

**0. Set up the environment** (Python 3.10+; a fresh venv/conda is cleanest):
```bash
pip install -r requirements-models.txt
# sanity check the data loads:
python -c "import pandas as pd; print(pd.read_parquet('data/dataset/frozen/corpus_frozen.parquet').shape)"
```
On your **Mac (M3 Ultra / M4)** the default `torch` wheel uses the **MPS** backend
automatically — no CUDA setup. Always export the fallback for the few ops MPS lacks:
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

**1. Tokenizer coverage audit** (CPU, a few minutes — do this before any training):
```bash
python scripts/models/tokenizer_audit.py
# -> results/models/tokenizer_audit.csv
```
Look at it: the subword models (mDeBERTa/CAMeLBERT/XLM-R) will show a high **UNK rate**
and **fertility** on the unicode level — that's expected and motivates the vocab
extension. Note `pct_truncated` per model×level (truncation policy). **This table goes in
the paper**, so keep it.

**2. Smoke-test ONE cheap cell** (validate the pipeline + your device, ~minutes):
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/models/train.py \
    --model camelbert --task period --level normalization --epochs 1
```
Confirm it prints `device=mps`, trains, and writes `results/models/camelbert_period_normalization.json`.
If that works, the full grid will too.

**3. Run the grid** (resumable — safe to stop/restart; skips finished cells). Do the
fast subword models first, then CANINE, then ByT5 (heaviest):
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/models/run_grid.py --models mdeberta camelbert
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/models/run_grid.py --models canine
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/models/run_grid.py --models byt5
# XLM-R is optional (a second multilingual-subword point):
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/models/run_grid.py --include-optional --models xlmr
```
That's 4 models × 4 levels × 3 tasks = 48 cells (60 with XLM-R). Each subword cell is
~20–40 min on a strong GPU; expect longer on MPS — budget generously and run overnight.

**4. Collect + sanity-check results:**
```bash
python scripts/models/run_grid.py --summary-only   # -> results/models/summary.csv
```

## Device / memory notes

- **MPS unsupported ops:** always `export PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **Memory:** if you hit OOM, lower `batch` in `config.py` (and/or keep ByT5 at
  `google/byt5-small`). ByT5 on bytes is the heavy hitter — cuneiform is 4 bytes/sign, so
  sequences are long; `max_len` is capped at 1024 by default (see the audit for how much
  that truncates).
- **Colab fallback (last resort):** the code is device-agnostic — clone the repo in
  Colab, `pip install -r requirements-models.txt`, and run the same commands on a T4/A100.
  Prefer local; only reach for Colab if a model won't fit or is too slow on the Mac.
- **DeBERTa-v3** needs `sentencepiece` (in the requirements). **ByT5** uses a custom
  encoder+mean-pool classification head (`modeling.ByT5ForSequenceClassification`).
- **Vocab extension** (`EXTEND_VOCAB=True`) adds frequent cuneiform/transliteration tokens
  to the subword vocabs so they aren't all UNK. The number added per cell is recorded in
  each result JSON (`vocab_added`). If you want the "native tokenizer, no extension"
  contrast instead, set `EXTEND_VOCAB=False` and note it.

## PLEASE keep a worklog — `docs/worklog_models.md`

A template is already there. **Document what you (and your agent) do** so we can review
and write it up. You/your agent should update it as you go. **The information that
matters for the paper** — please make sure these end up in the worklog and/or committed
result files:

1. **The main results grid** — `results/models/summary.csv` (test accuracy, macro-F1,
   weighted-F1 per model × level × task). This is the headline table.
2. **Tokenizer diagnostics** — `results/models/tokenizer_audit.csv` (fertility, UNK rate,
   seq-length, % truncated). Plus how many tokens vocab-extension added per cell.
3. **Per-class breakdowns** where interesting — especially **provenance** (do the small
   cities get learned at all?) and any genre/period classes that fail. The `_preds.npy`
   files hold test predictions if you want confusion matrices.
4. **Exact config used** — any deviations from `config.py` (batch sizes changed for
   memory, ByT5-small vs base, epochs, EXTEND_VOCAB on/off, max_len). If you change a
   default, say so and why.
5. **Truncation policy actually applied** (max_len per family) and its impact.
6. **Compute + environment** — device (MPS/Colab), rough wall-clock per cell, total time,
   torch/transformers versions, any retries or failures.
7. **Anything surprising** — crashes, NaNs, a level/model that behaves oddly, ops that hit
   the MPS fallback and slowed things down.

Don't worry about polishing prose — bullet points + the CSVs are perfect. When in doubt,
record it. Thank you! Ping us (or leave questions in `docs/worklog_models.md`) if
anything in the data or code is unclear.
