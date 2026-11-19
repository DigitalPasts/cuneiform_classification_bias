# Worklog — transformer grid

> Running record of the transformer-grid runs, so nothing paper-relevant is lost. Bullet
> points are fine. See `MODEL_GRID_GUIDE.md` for the run order and the checklist of what
> matters for the paper. The main-project state is in `docs/worklog.md`.

Machine: <e.g. RTX 4090 workstation> · Started: <date>

---

## Environment

- Python: <version> · torch: <version> · transformers: <version> · device: <mps/cuda/cpu>
- Install: `pip install -r requirements-models.txt` — <anything that had to change>
- Frozen dataset `data/dataset/frozen/corpus_frozen.parquet` at commit <sha> (<n> rows; see DATA_CARD.md).

## 0. Config used

- Lineup per worklog §9.1: mDeBERTa-v3-base, mmBERT-base, CAMeLBERT-mix, CANINE-c,
  ByT5-base. Any changes to `scripts/models/config.py` vs the committed defaults (batch
  sizes, max_len, epochs, `EXTEND_VOCAB`, `KEEP_CHECKPOINTS`, bf16 / gradient
  checkpointing):
  - <list changes + why>
- **LR sweep:** values tried per model, scope (per model×level on one task, or per cell),
  and the LR selected on val macro-F1:
  - <model: values → selected>
- **Seeds:** which seeds, and whether all cells or only headline cells got them (and why):
  - <…>

## 1. Tokenizer audit

- Ran `tokenizer_audit.py` on <date>. Output: `results/models/tokenizer_audit.csv`.
- Observations (fertility / UNK rate / % truncated per model × level):
  - <e.g. subword UNK rate on unicode = …; ByT5 seq p95 = … bytes; truncation on level X = …%>

## 2. Smoke test

- Cell: <model/task/level>, epochs 1. Device confirmed: <mps?>. Wall-clock: <…>. Result: <ok / issues>.

## 3. Grid runs

Log each batch of cells: which ran, wall-clock, and anything notable.

| date | models | tasks×levels | LR / seeds | wall-clock | GPU energy (Wh) | notes |
|---|---|---|---|---|---|---|
| | | | | | | |

- Failures / retries / OOMs and how they were resolved:
  - <…>
- Ops that fell back off MPS (slowdowns), NaNs, or other surprises:
  - <…>

## 4. Results

- Summary table: `results/models/summary.csv` (test accuracy / macro-F1 / weighted-F1
  per model × level × task, mean ± sd over seeds). Paste the headline numbers or a copy here.
- Per-length-band test scores (real-token bands 10–14 / 15–19 / 20–24 / 25+): <…>
- Cost vs accuracy (wall-clock + energy per model): <…>
- Vocab tokens added per cell (`vocab_added` in each JSON): <…>
- Per-class notes — especially **provenance** small cities and any failing genre/period
  classes (use `results/models/<tag>_preds.npy` for confusion matrices):
  - <…>

## 5. Open questions

- <…>
