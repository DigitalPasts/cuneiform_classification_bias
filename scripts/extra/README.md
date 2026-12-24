# Additional analyses (not reported in the paper)

Analyses run during the project whose results are not part of the paper. They run
from the repository root like the other scripts (`PYTHONUTF8=1 python scripts/extra/<script>.py`);
the docstring at the top of each script gives its usage, inputs, and outputs.

| Script | What it does | Output |
|---|---|---|
| `apply_review.py` | applies the manual review of the hard test texts (`data/label_review/`) and scores every system on corrected test labels; needs `oracc_data/` (the raw catalogues), and reads the mean-init Unicode runs of the subword models | `results/errors/corrected_*`, `review_patterns.json` |
| `heldout_projects.py` | n-gram baselines evaluated on ORACC projects (or umbrella projects) held out of training | `results/heldout/` |
| `heldout_projects_mmbert.py` | the same held-out-project folds for mmBERT on genre (GPU) | `results/heldout/mmbert/` |
| `heldout_table.py` | tables for the held-out-project evaluation | `results/heldout/*.tex` |
| `editor_credits.py` | per-text editors (print source and lemmatizer) from the ORACC catalogue `credits` field; needs `oracc_data/` | `results/projects/text_editors.csv` |
| `editor_probe.py` | can the editor be identified within cells of fixed genre, period, and provenience? | `results/editors/` |
| `editor_swap.py` | does seeing a text's editor in training help, with its content covered by other editors? | `results/editors/` |
| `baseline_granularity.py` | does the n-gram baselines' gain on Unicode come from the script or from the n-gram granularity? Baselines on transliteration signs and characters and on normalization characters | `results/baselines/granularity/` |
| `embedding_drift.py` | how far the added Unicode-sign embeddings move during training (needs runs with `config.SAVE_EMB`) | `results/models/init_followup/` |
| `score_length_bands.py` | per-chunk scores of every grid run by text-length band (the paper's length bands come from `scripts/analysis/extra_results.py`) | `results/models/length_bands_*.csv` |
| `corpus_stats.py` | per-project descriptive statistics of a candidate corpus; needs the census in `data/census/` | `results/corpus_stats_by_project.csv` |
| `label_figure.py` | an earlier label-distribution figure (superseded by `scripts/analysis/class_figure.py`) | `results/figures/` |
