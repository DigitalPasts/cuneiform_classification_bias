# Frozen dataset — corpus_frozen

**13,447 texts.** Frozen corpus for the cuneiform editorial-bias study.
Corpus filter: `break_t=0.5`, **≥20 real normalization tokens** (see the main worklog §2). Labels merged per `scripts/corpus/label_mapping.py` (§3); splits are the frozen per-task stratified 80/10/10 (seed 42, §4).

## Load it
```python
import pandas as pd
df = pd.read_parquet('data/dataset/frozen/corpus_frozen.parquet')
```

## Columns
- `id`, `project`, `umbrella` — text id, ORACC (sub)project, umbrella project.
- `transliteration`, `lemmatization`, `normalization` — three word levels (already carry masks `CN`/`NUM`/… and `X` for broken words).
- `unicode_masked` — the fourth level, **word-segmented** cuneiform with the SAME masks/`X`/`UNK` as the others. For the *unsegmented* unicode level, split every cuneiform token into codepoints but keep ASCII tags whole (`scripts/corpus/unicode_masked.unsegment`, re-exported by the model loader).
- `genre_norm`, `provenance_norm`, `period_norm` — merged task labels.
- `split_genre`, `split_provenance`, `split_period` — `train`/`val`/`test`, or `""` if the text is excluded from that task.

## Tasks (train on TRAIN, model-select on VAL, report on TEST)
- **genre** — 13,344 texts, 11 classes (train 10,675 / val 1,334 / test 1,335). Classes: Legal 3600, Administrative 2945, Letter 2908, Royal Inscription 1338, Astronomical 1086, Scholarly 754, Ritual/Incantation 267, Literary 192, Lexical 86, Treaty 84, Laws 84
- **provenance** — 11,333 texts, 25 classes (train 9,066 / val 1,133 / test 1,134). Classes: Nineveh 3705, Uruk 2042, Assur 1533, Babylon 955, Nimrud 831, Ugarit 549, Sippar 323, Dur-Katlimmu 309, Borsippa 269, Huzirina 90, Ur 84, Byblos 70, Tell Rimah 66, Kār-Tukultī-Ninurta 61, Tell Chuera 56, Guzana 48, Ma'allanate 47, Larsa 45, Šibaniba 44, Nippur 39, Marqasu 38, Balāwāt 37, Kutha 36, Dur-Sharrukin 34, Tell 'Ali 22
- **period** — 13,001 texts, 9 classes (train 10,400 / val 1,300 / test 1,301). Classes: Neo-Assyrian 5743, Neo-Babylonian 2109, Middle Assyrian 1714, Hellenistic 1162, Achaemenid 851, Middle Babylonian 831, Old Babylonian 450, Parthian 109, Old Assyrian 32

## Regenerate
`PYTHONUTF8=1 python scripts/corpus/freeze_dataset.py` (needs the flat cache and splits; a plain clone already has this frozen file, so regeneration is only for when the corpus/label rules change).
