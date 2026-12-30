# Results: test macro-F1, all models

Updated 2026-12-26 11:05 by `scripts/analysis/results_table.py`. Transformer runs read: 188 (mmBERT 36, CAMeLBERT 36, mDeBERTa 44, CANINE 36, ByT5 36). These are the runs in `results/models/runs/` (with the Unicode runs of the subword models taken from `results/models/init_readings/`); the genre and provenience learning-rate sweeps of the 220-run grid were run before the label fixes of 2026-12-13 and are archived in `results/models/archive/`.

- Transformers: mean ± sd over seeds at the LR selected on genre VAL macro-F1 (`SWEEP_SCOPE = 'per_level'`). `(n/3)` = number of seeds.
- † = the selected LR is the largest one swept (a higher LR might do better).
- NB / LR: character n-gram baselines (one deterministic run), trained on the same chunks.
- **Bold** = best in the row.

## Scored per chunk

### genre

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.702 | 0.701 | 0.779 ±0.010 | 0.759 ±0.007 | 0.759 ±0.014 † | 0.750 ±0.031 † | **0.805 ±0.006** |
| lemmatization | 0.676 | 0.687 | **0.797 ±0.025** | 0.771 ±0.007 † | 0.742 ±0.026 † | 0.753 ±0.004 | 0.786 ±0.022 |
| normalization | 0.736 | 0.730 | **0.805 ±0.005** | 0.795 ±0.002 | 0.789 ±0.012 | 0.775 ±0.013 † | 0.793 ±0.029 |
| unseg_unicode | 0.693 | 0.652 | 0.758 ±0.016 | 0.713 ±0.013 † | 0.738 ±0.011 † | 0.686 ±0.023 | **0.761 ±0.016** |

Project majority (reads no text): 0.823

### provenance

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.499 | 0.439 | **0.603 ±0.044** | 0.529 ±0.013 | 0.457 ±0.019 † | 0.527 ±0.003 † | 0.568 ±0.010 |
| lemmatization | 0.377 | 0.413 | **0.586 ±0.036** | 0.515 ±0.026 † | 0.416 ±0.014 † | 0.446 ±0.017 | 0.540 ±0.021 |
| normalization | 0.475 | 0.457 | **0.598 ±0.024** | 0.547 ±0.017 | 0.450 ±0.041 | 0.500 ±0.008 † | 0.573 ±0.007 |
| unseg_unicode | 0.488 | 0.450 | 0.534 ±0.036 | **0.543 ±0.023 †** | 0.410 ±0.016 † | 0.457 ±0.014 | 0.527 ±0.013 |

Project majority (reads no text): 0.807

### period

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.719 | 0.783 | **0.858 ±0.025** | 0.828 ±0.022 | 0.824 ±0.026 † | 0.835 ±0.018 † | 0.846 ±0.020 |
| lemmatization | 0.610 | 0.726 | **0.809 ±0.011** | 0.796 ±0.020 † | 0.721 ±0.021 † | 0.781 ±0.005 | 0.806 ±0.005 |
| normalization | 0.683 | 0.799 | 0.839 ±0.011 | 0.828 ±0.007 | 0.823 ±0.015 | 0.838 ±0.007 † | **0.857 ±0.004** |
| unseg_unicode | 0.743 | 0.796 | 0.816 ±0.013 | **0.823 ±0.019 †** | 0.810 ±0.014 † | 0.802 ±0.020 | 0.813 ±0.021 |

Project majority (reads no text): 0.844

## Scored per text (chunk probabilities averaged)

### genre

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.674 | 0.687 | 0.802 ±0.029 | 0.780 ±0.007 | 0.793 ±0.006 † | 0.784 ±0.058 † | **0.829 ±0.009** |
| lemmatization | 0.657 | 0.688 | **0.825 ±0.030** | 0.786 ±0.016 † | 0.769 ±0.030 † | 0.783 ±0.017 | 0.812 ±0.023 |
| normalization | 0.722 | 0.742 | **0.851 ±0.014** | 0.829 ±0.001 | 0.817 ±0.016 | 0.803 ±0.011 † | 0.834 ±0.032 |
| unseg_unicode | 0.682 | 0.680 | 0.793 ±0.017 | 0.734 ±0.027 † | 0.776 ±0.026 † | 0.704 ±0.011 | **0.797 ±0.016** |

Project majority (reads no text): 0.781

### provenance

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.498 | 0.434 | **0.611 ±0.043** | 0.530 ±0.019 | 0.459 ±0.013 † | 0.542 ±0.018 † | 0.579 ±0.008 |
| lemmatization | 0.372 | 0.403 | **0.601 ±0.037** | 0.520 ±0.015 † | 0.425 ±0.021 † | 0.441 ±0.036 | 0.571 ±0.015 |
| normalization | 0.471 | 0.454 | **0.617 ±0.020** | 0.541 ±0.006 | 0.458 ±0.054 | 0.496 ±0.011 † | 0.581 ±0.019 |
| unseg_unicode | 0.459 | 0.448 | 0.544 ±0.034 | **0.560 ±0.018 †** | 0.393 ±0.016 † | 0.469 ±0.021 | 0.535 ±0.019 |

Project majority (reads no text): 0.808

### period

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.714 | 0.816 | **0.891 ±0.025** | 0.848 ±0.022 | 0.838 ±0.035 † | 0.864 ±0.019 † | 0.871 ±0.024 |
| lemmatization | 0.626 | 0.786 | **0.856 ±0.006** | 0.836 ±0.027 † | 0.754 ±0.034 † | 0.815 ±0.007 | 0.849 ±0.008 |
| normalization | 0.688 | 0.834 | 0.872 ±0.009 | 0.845 ±0.006 | 0.848 ±0.010 | 0.858 ±0.013 † | **0.880 ±0.005** |
| unseg_unicode | 0.747 | 0.838 | **0.863 ±0.022** | 0.849 ±0.028 † | 0.841 ±0.027 † | 0.836 ±0.027 | 0.848 ±0.013 |

Project majority (reads no text): 0.853
