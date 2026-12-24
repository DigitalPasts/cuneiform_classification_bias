# cuneiform_classification_bias

Assessing bias in editorial layers of cuneiform texts available in ORACC projects.

Code and data for the paper. Code: MIT (`LICENSE`); data derived from ORACC: CC BY-SA 3.0
(`DATA_LICENSE.md`). Analyses not reported in the paper are in `scripts/extra/`.

## Using the dataset

The frozen corpus is committed: `data/dataset/frozen/corpus_frozen.parquet` (see
`DATA_CARD.md` next to it). Training on it needs only pandas + pyarrow, no ORACC data.
To run the transformer grid, see `scripts/models/run_grid.py`.

## Setup (data pipeline)

Use the conda env `oracc_bias` (Python 3.12). `oracc-parser` needs Python >=3.10, and the
corpus is built with **oracc-parser 0.1.7** (Zenodo record 24462772, pinned in `scripts/download/project_slugs.json`):

```bash
conda create -n oracc_bias python=3.12 -y
conda activate oracc_bias
pip install "oracc-parser==0.1.7" pandas numpy scipy scikit-learn tqdm matplotlib pyarrow
```

(`requirements.txt` also lists the modeling stack; the grid uses its own env,
`requirements-models.txt`.) On Windows, run everything with `PYTHONUTF8=1`.

## Rebuild the frozen dataset from scratch

The ORACC data (`oracc_data/`, gitignored) is not committed. From the repo root:

```bash
python scripts/download/download_data.py           # 140 projects from Zenodo (~3-40 min)
python scripts/census/validate_data.py --fresh     # per-text coverage census
python scripts/corpus/build_dataset.py -b 0.5 -r 10   # parse (~12 min) + corpus CSV + figure
python scripts/corpus/unicode_masked.py            # mask/X-aligned unicode level
python scripts/corpus/make_splits.py               # per-task stratified 80/10/10 (seed 42)
python scripts/corpus/freeze_dataset.py            # -> data/dataset/frozen/ (NFC + dedup, §2c)
python scripts/corpus/chunk_corpus.py              # -> data/dataset/chunked/ (what the models train on)
```

Then the NB/LR baselines (`scripts/analysis/baseline_clf.py`) and the real-token
sensitivity check (`scripts/analysis/sensitivity_real_tokens.py`).
