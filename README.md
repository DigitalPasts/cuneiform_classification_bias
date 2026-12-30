# One Cuneiform Tablet, Four Texts: Editorial Layers as a Hidden Variable in Low-Resource Classification

Code, data, and run outputs for the paper. We classify Akkadian texts from
[ORACC](https://oracc.museum.upenn.edu/) by genre, period, and provenience at four
aligned word levels (transliteration, lemmatization, normalization, and Unicode
cuneiform), measure how much label information each level adds and how it depends on
the ORACC project, and compare five pretrained encoders with two n-gram baselines.

- **Dataset:** 16,316 texts, frozen in `data/dataset/` (no ORACC download needed to use it).
- **Every training run's outputs** (scores, runtime, GPU energy, test predictions) are
  committed in `results/models/`, so every table and figure can be regenerated on a CPU.
- **License:** code MIT (`LICENSE`); data derived from ORACC CC BY-SA 3.0 (`DATA_LICENSE.md`).

## Contents

| Path | What it holds |
|---|---|
| `data/dataset/frozen/` | the frozen corpus (`corpus_frozen.parquet`) and its data card |
| `data/dataset/chunked/` | the same corpus with long texts cut into chunks (what the models train on) |
| `data/dataset/splits.csv` | the train/val/test split of every text for each task |
| `data/label_maps/`, `data/label_review/` | label harmonization tables; manual review of the hard test texts |
| `data/sign_list/` | sign readings used to initialize the cuneiform-sign embeddings |
| `scripts/download/`, `scripts/census/`, `scripts/corpus/`, `scripts/labels/` | building the dataset from ORACC |
| `scripts/models/` | the transformer grid (`config.py` holds the whole design) |
| `scripts/analysis/` | baselines, information analyses, and every table and figure of the paper |
| `scripts/extra/` | analyses not reported in the paper (see its README) |
| `scripts/reproduce.py` | runs the analyses in dependency order |
| `results/` | committed results: run outputs, tables, CSVs |
| `docs/figures/` | the paper's figures |
| `envs/` | full `pip freeze` of the three environments used |

## Quick start: regenerate the tables and figures

```bash
conda create -n oracc_bias python=3.12 -y && conda activate oracc_bias
pip install -r requirements.txt
python scripts/reproduce.py              # ~35 min (cross-editor test on 12 cores); --skip-slow: ~10 min
```

This reads the committed run outputs and rewrites `results/` and `docs/figures/`; `git
diff` then shows any difference from the committed versions. In a fresh clone, every
regenerated CSV and table is identical to the committed one, apart from the time stamp
in `results/RESULTS.md` and `results/results_tables.tex`, and so is every figure, apart
from the creation date in its PDF metadata. On Windows, set
`PYTHONUTF8=1` when running a script directly (`reproduce.py` sets it for its steps).
Figure 1 needs a cuneiform font that we cannot redistribute; pass
`--cuneiform-font path/to/Assurbanipal.ttf` to include it.

Further stages:

```bash
python scripts/reproduce.py baselines    # refit the n-gram baselines first
python scripts/reproduce.py data         # rebuild the dataset from ORACC first (network, ~1 h)
python scripts/reproduce.py --dry-run    # list the commands without running them
```

## Where each table and figure comes from

| Paper | Script | Output |
|---|---|---|
| Table tab:levels / Figure 1 (word levels) | `analysis/word_levels_figure.py` | `docs/figures/word_levels.pdf` |
| Figure fig:classes (class sizes) | `analysis/class_figure.py` | `docs/figures/class_sizes.pdf` |
| Table tab:mi (label information per level) | `analysis/level_information.py` | `results/information/` |
| Overlap between classes and projects | `analysis/project_overlap.py` | `results/information/` |
| Table tab:project-controls (project-majority baseline, label information given the project) | `analysis/project_controls.py` | `results/information/project_*`, `label_information_given_project.csv` |
| Table tab:heldout-information (label information on unseen texts) | `analysis/heldout_information.py` | `results/information/heldout_information.csv` |
| Accuracy against the project majority; encoders' lead on Unicode; classes missing from resamples | `analysis/prediction_checks.py` | `results/bootstrap/{accuracy_vs_majority,unicode_lead,missing_classes}.csv` |
| Near-duplicates across the splits (Limitations) | `analysis/near_duplicates.py` | `results/information/near_duplicates.csv` |
| Tables tab:editor-cells, tab:editors (cross-editor test) | `analysis/editor_credits.py` (needs `oracc_data/`; its output is committed), `analysis/cross_editor.py`, `analysis/cross_editor_stats.py` | `results/projects/text_editors.csv`, `results/heldout/cross_editor_*` |
| Table tab:main (macro-F1 per text) | `analysis/results_table.py` | `results/results_tables.tex`, `results/results_all.csv` |
| Figure fig:shares (classes by umbrella project) | `analysis/project_label_shares.py` | `docs/figures/shares_umbrella.pdf` |
| Table tab:sensitivity (real-token threshold) | `analysis/sensitivity_real_tokens.py`, `analysis/sensitivity_table.py` | `results/sensitivity/` |
| Table tab:cap (chunk caps) | `models/calibrate_chunk_cap.py` | `data/dataset/chunked/cap_calibration.csv` |
| Figure fig:chunking | `analysis/chunking_figure.py` | `docs/figures/chunking_class_shift.pdf` |
| Table tab:tokenizers | `models/tokenizer_audit.py`, `models/tokenizer_audit_extended.py`, `analysis/tokenizer_table.py` | `results/models/tokenizer_*` |
| Table tab:selected-lr | `models/run_grid.py` (LR selection) | `results/models/selected_lr.csv`, `fixed_lrs.csv` |
| Figure fig:results | `analysis/results_figure.py` | `docs/figures/results_text.pdf` |
| Figure fig:cost | `analysis/cost_figure.py` | `docs/figures/cost_text.pdf` |
| Figures fig:bands, fig:perclass | `analysis/perclass_text.py`, `analysis/extra_results.py` | `results/extra/`, `results/perclass/` |
| Table tab:chunk (macro-F1 per chunk) | `analysis/results_table.py` | `results/results_tables.tex` |
| Figure fig:errors, Table tab:errors | `analysis/error_analysis.py` | `results/errors/text_errors.csv` |
| Figure fig:confusions | `analysis/confusion_figure.py` | `docs/figures/hard_confusions.pdf` |
| Test-sampling uncertainty, Figure fig:boot-pairs | `analysis/bootstrap_ci.py`, `analysis/bootstrap_figure.py` | `results/bootstrap/` |
| Figure fig:lr (learning-rate sweep) | `analysis/lr_figure.py` | `docs/figures/lr_sweep_genre.pdf` |
| Tables tab:e30, tab:e30-lr (30 epochs) | `analysis/e30_table.py` | `results/models/e30_p5/e30_tables.tex` |
| Table tab:init (sign initialization) | `analysis/init_compare.py` | `results/models/init_followup/compare.csv` |
| Pretraining data (Common Crawl) | `analysis/cc_contamination.py`, `analysis/contamination_scores.py` | `results/contamination/` |

All script paths are relative to `scripts/`.

## Environments

| Environment | Requirements | Used for |
|---|---|---|
| analysis | `requirements.txt` | the dataset build, baselines, all analyses, tables, and figures |
| models | `requirements-models.txt` | training mmBERT, CAMeLBERT, CANINE, ByT5 (transformers 5.23) |
| models-mdeberta | `requirements-models-mdeberta.txt` | training mDeBERTa-v3 (transformers 4.57.6: under version 5 its training diverges to NaN) |

All use Python 3.12; the GPU environments use PyTorch 2.11.0 with CUDA 12.8 (install
the CUDA build of torch first, see the comments in the requirement files). The files
pin the direct dependencies at the versions used for the paper; `envs/*.lock.txt` are
the complete environments.

## The dataset

```python
import pandas as pd
df = pd.read_parquet("data/dataset/frozen/corpus_frozen.parquet")
genre = df[df.split_genre != ""]          # texts in the genre task
train = genre[genre.split_genre == "train"]
```

One row per text: the four word levels (`transliteration`, `lemmatization`,
`normalization`, `unicode_masked`), the three labels (`genre_norm`, `provenance_norm`,
`period_norm`), the split of each task (`split_*`: `train`/`val`/`test`, or empty when
the text is not in that task), and its ORACC `project` and `umbrella` project. The data
card (`data/dataset/frozen/DATA_CARD.md`) lists the classes and counts. The models train
on the chunked corpus (`data/dataset/chunked/`), whose chunks inherit their text's split.

**Rebuilding from ORACC.** `python scripts/reproduce.py data` downloads the 140 ORACC
projects from the Zenodo snapshot pinned in `scripts/download/project_slugs.json`
(through `oracc-parser` 0.1.7), parses them, and rebuilds the frozen and chunked corpora.
It keeps the committed `data/dataset/splits.csv` rather than drawing new splits: the
provenience split was redrawn after a label fix (`scripts/corpus/resplit_provenance.py`),
and `scripts/corpus/make_splits.py` alone would not reproduce it.

## Training the transformers

The grid is defined in `scripts/models/config.py`: five encoders x four word levels x
three tasks, ten epochs with early stopping on validation macro-F1, seeds 42-44. Each
run writes `results/models/runs/<tag>.json` and its test predictions; a run whose JSON
exists is skipped, so the commands can be stopped and restarted. The paper's runs took
about 116 GPU hours on one RTX 4090 (24 GB); ByT5 takes about two hours per run, the
other models 9-22 minutes.

To retrain the main grid at the learning rates the paper used (one model per call;
mDeBERTa in the models-mdeberta environment, the others in the models environment):

```bash
python scripts/models/run_grid.py --models mmbert --fixed-lrs results/models/fixed_lrs.csv --seeds 42 43 44
python scripts/models/run_grid.py --summary-only        # rebuild results/models/{runs,summary,selected_lr}.csv
```

Other runs reported in the paper:

```bash
# learning-rate sweep (on genre validation, seed 42) that selected fixed_lrs.csv
python scripts/models/run_grid.py --models mmbert --phase sweep
# Unicode signs initialized from their readings (subword models; outputs in results/models/init_readings/)
python scripts/models/run_grid.py --init readings --models mmbert --levels unseg_unicode \
    --fixed-lrs results/models/fixed_lrs.csv --seeds 42 43 44
# 30 epochs, patience 5, learning rates extended down to 5e-6 (results/models/e30_p5/)
python scripts/models/run_grid.py --models mmbert --epochs 30 --patience 5 --extra-lrs 5e-6
# mDeBERTa, provenience: learning rate selected on provenience itself
python scripts/models/run_grid.py --models mdeberta --tasks provenance --sweep-scope per_cell --phase sweep
python scripts/models/percell_select.py --model mdeberta --task provenance
python scripts/models/run_grid.py --models mdeberta --tasks provenance \
    --fixed-lrs results/models/percell_lrs_mdeberta_provenance.csv --seeds 43 44
```

Results are deterministic up to GPU non-determinism: reruns of the same seed differ by
a few points of macro-F1 in some cells (the paper reports means over three seeds).

## Citation

The citation will be added when the paper is published.
