# Frozen dataset — corpus_frozen

**13,463 texts.** Frozen corpus for the cuneiform editorial-bias study.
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
- **genre** — 13,360 texts, 11 classes (train 10,688 / val 1,336 / test 1,336). Classes: Legal 3613, Administrative 2948, Letter 2908, Royal Inscription 1338, Astronomical 1086, Scholarly 754, Ritual/Incantation 267, Literary 192, Lexical 86, Treaty 84, Laws 84
- **provenance** — 11,349 texts, 25 classes (train 9,079 / val 1,135 / test 1,135). Classes: Nineveh 3705, Uruk 2042, Assur 1549, Babylon 955, Nimrud 831, Ugarit 549, Sippar 323, Dur-Katlimmu 309, Borsippa 269, Huzirina 90, Ur 84, Byblos 70, Tell Rimah 66, Kār-Tukultī-Ninurta 61, Tell Chuera 56, Guzana 48, Ma'allanate 47, Larsa 45, Šibaniba 44, Nippur 39, Marqasu 38, Balāwāt 37, Kutha 36, Dur-Sharrukin 34, Tell 'Ali 22
- **period** — 13,017 texts, 9 classes (train 10,413 / val 1,302 / test 1,302). Classes: Neo-Assyrian 5759, Neo-Babylonian 2109, Middle Assyrian 1714, Hellenistic 1162, Achaemenid 851, Middle Babylonian 831, Old Babylonian 450, Parthian 109, Old Assyrian 32

## Regenerate
`PYTHONUTF8=1 python scripts/corpus/freeze_dataset.py` (needs the flat cache and splits; a plain clone already has this frozen file, so regeneration is only for when the corpus/label rules change).
