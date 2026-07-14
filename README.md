# cuneiform_classification_bias

Assessing bias in editorial layers of cuneiform texts available in ORACC projects.

Paper in preparation for EACL 2027. See `docs/worklog.md` (+ `docs/fable_suggestions_130726.md`)
for the full plan and running state.

## Setup

Use the conda env `oracc_bias` (Python 3.12) — `oracc-parser` needs Python >=3.10:

```bash
conda activate oracc_bias
pip install -r requirements.txt   # core deps; modeling stack is optional (see file)
```

## Reproduce the dataset

The ORACC data (`oracc_data/`, ~532 MB, gitignored) is not committed. Regenerate it
from Zenodo via oracc-parser (~20–40 min, needs internet):

```bash
python scripts/download_data.py
```

## Data-availability census

How many texts have their word levels (esp. normalization + lemmatization) mostly
intact, swept over break-tolerance thresholds, with numbers/proper-nouns masked:

```bash
python scripts/validate_data.py
```
