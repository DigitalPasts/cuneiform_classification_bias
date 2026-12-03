# Results: test macro-F1, all models

Updated 2026-12-03 10:31 by `scripts/analysis/results_table.py`. Transformer grid: 220 / 220 runs (mmBERT 44, CAMeLBERT 44, mDeBERTa 44, CANINE 44, ByT5 44).

- Transformers: mean ± sd over seeds at the LR selected on genre VAL macro-F1 (`SWEEP_SCOPE = 'per_level'`). `(n/3)` = seeds finished so far; a cell appears once its LR sweep is complete.
- † = the selected LR is the largest one swept (a higher LR might do better).
- NB / LR: bag-of-words baselines (one deterministic run), trained on the same chunks.
- **Bold** = best in the row.

## Scored per chunk

### genre

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.618 | 0.627 | 0.772 ±0.008 | 0.761 ±0.016 | 0.751 ±0.002 † | 0.757 ±0.028 † | **0.795 ±0.019** |
| lemmatization | 0.664 | 0.642 | **0.801 ±0.012** | 0.748 ±0.021 † | 0.724 ±0.016 † | 0.753 ±0.015 | 0.759 ±0.028 |
| normalization | 0.655 | 0.632 | 0.810 ±0.009 | 0.780 ±0.014 | 0.791 ±0.002 | 0.776 ±0.012 † | **0.824 ±0.014** |
| unseg_unicode | 0.692 | 0.650 | 0.740 ±0.004 | 0.708 ±0.009 † | 0.662 ±0.018 † | 0.695 ±0.007 | **0.745 ±0.027** |

### provenance

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.379 | 0.389 | **0.589 ±0.025** | 0.520 ±0.034 | 0.384 ±0.093 † | 0.499 ±0.015 † | 0.552 ±0.018 |
| lemmatization | 0.367 | 0.425 | **0.509 ±0.014** | 0.477 ±0.013 † | 0.383 ±0.048 † | 0.423 ±0.014 | 0.507 ±0.015 |
| normalization | 0.382 | 0.435 | **0.565 ±0.008** | 0.500 ±0.025 | 0.455 ±0.011 | 0.477 ±0.004 † | 0.527 ±0.017 |
| unseg_unicode | 0.430 | 0.438 | **0.508 ±0.028** | 0.429 ±0.014 † | 0.239 ±0.101 † | 0.427 ±0.009 | 0.503 ±0.011 |

### period

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.669 | 0.791 | **0.858 ±0.025** | 0.828 ±0.022 | 0.824 ±0.026 † | 0.835 ±0.018 † | 0.846 ±0.020 |
| lemmatization | 0.646 | 0.742 | **0.809 ±0.011** | 0.796 ±0.020 † | 0.721 ±0.021 † | 0.781 ±0.005 | 0.806 ±0.005 |
| normalization | 0.669 | 0.802 | 0.839 ±0.011 | 0.828 ±0.007 | 0.823 ±0.015 | 0.838 ±0.007 † | **0.857 ±0.004** |
| unseg_unicode | 0.743 | 0.796 | 0.788 ±0.013 | 0.803 ±0.012 † | 0.759 ±0.022 † | 0.802 ±0.020 | **0.813 ±0.021** |

## Scored per text (chunk probabilities averaged)

### genre

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.620 | 0.642 | 0.806 ±0.012 | 0.776 ±0.008 | 0.779 ±0.008 † | 0.802 ±0.024 † | **0.836 ±0.020** |
| lemmatization | 0.659 | 0.660 | **0.828 ±0.010** | 0.772 ±0.015 † | 0.761 ±0.012 † | 0.780 ±0.019 | 0.778 ±0.018 |
| normalization | 0.662 | 0.639 | **0.851 ±0.014** | 0.816 ±0.018 | 0.812 ±0.015 | 0.811 ±0.006 † | 0.846 ±0.010 |
| unseg_unicode | 0.680 | 0.677 | **0.774 ±0.014** | 0.722 ±0.017 † | 0.671 ±0.036 † | 0.702 ±0.020 | 0.748 ±0.035 |

### provenance

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.367 | 0.382 | **0.611 ±0.024** | 0.520 ±0.030 | 0.384 ±0.104 † | 0.498 ±0.024 † | 0.552 ±0.007 |
| lemmatization | 0.363 | 0.418 | **0.521 ±0.003** | 0.478 ±0.017 † | 0.394 ±0.058 † | 0.417 ±0.022 | 0.521 ±0.016 |
| normalization | 0.364 | 0.426 | **0.578 ±0.013** | 0.506 ±0.031 | 0.457 ±0.017 | 0.478 ±0.011 † | 0.535 ±0.012 |
| unseg_unicode | 0.415 | 0.430 | **0.524 ±0.035** | 0.436 ±0.019 † | 0.232 ±0.106 † | 0.433 ±0.023 | 0.517 ±0.010 |

### period

| level | NB | LR | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5 |
|---|---|---|---|---|---|---|---|
| transliteration | 0.713 | 0.830 | **0.891 ±0.025** | 0.848 ±0.022 | 0.838 ±0.035 † | 0.864 ±0.019 † | 0.871 ±0.024 |
| lemmatization | 0.668 | 0.803 | **0.856 ±0.006** | 0.836 ±0.027 † | 0.754 ±0.034 † | 0.815 ±0.007 | 0.849 ±0.008 |
| normalization | 0.691 | 0.847 | 0.872 ±0.009 | 0.845 ±0.006 | 0.848 ±0.010 | 0.858 ±0.013 † | **0.880 ±0.005** |
| unseg_unicode | 0.747 | 0.838 | 0.829 ±0.010 | 0.844 ±0.023 † | 0.800 ±0.038 † | 0.836 ±0.027 | **0.848 ±0.013** |
