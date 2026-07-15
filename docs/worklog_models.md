# Worklog — transformer grid (collaborator run)

> **For the collaborator + agent running the models.** Keep a running record here so the
> lead authors can review and write it up. Bullet points are fine — the goal is that
> nothing paper-relevant is lost. See `COLLABORATOR_GUIDE.md` for the run order and the
> checklist of what matters for the paper. The main-project state is in `docs/worklog.md`.

Owner: <your name> · Machine: <e.g. Mac M3 Ultra, 96 GB> · Started: <date>

---

## Environment

- Python: <version> · torch: <version> · transformers: <version> · device: <mps/cuda/cpu>
- Install: `pip install -r requirements-models.txt` — <anything that had to change>
- Frozen dataset checked out at `data/dataset/frozen/corpus_frozen.parquet` (13,447 rows).

## 0. Config used

- Any changes to `scripts/models/config.py` vs the committed defaults (models, batch
  sizes, max_len, lr, epochs, `EXTEND_VOCAB`, ByT5 small vs base, `KEEP_CHECKPOINTS`):
  - <list changes + why>

## 1. Tokenizer audit

- Ran `tokenizer_audit.py` on <date>. Output: `results/models/tokenizer_audit.csv`.
- Observations (fertility / UNK rate / % truncated per model × level):
  - <e.g. subword UNK rate on unicode = …; ByT5 seq p95 = … bytes; truncation on level X = …%>

## 2. Smoke test

- Cell: <model/task/level>, epochs 1. Device confirmed: <mps?>. Wall-clock: <…>. Result: <ok / issues>.

## 3. Grid runs

Log each batch of cells: which ran, wall-clock, and anything notable.

| date | models | tasks×levels | wall-clock | notes |
|---|---|---|---|---|
| | | | | |

- Failures / retries / OOMs and how they were resolved:
  - <…>
- Ops that fell back off MPS (slowdowns), NaNs, or other surprises:
  - <…>

## 4. Results

- Summary table: `results/models/summary.csv` (test accuracy / macro-F1 / weighted-F1
  per model × level × task). Paste the headline numbers or a copy here.
- Vocab tokens added per cell (`vocab_added` in each JSON): <…>
- Per-class notes — especially **provenance** small cities and any failing genre/period
  classes (use `results/models/<tag>_preds.npy` for confusion matrices):
  - <…>

## 5. Open questions for the lead authors

- <…>
