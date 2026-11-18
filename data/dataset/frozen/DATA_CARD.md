# Frozen dataset — corpus_frozen

**16,571 texts.** Frozen corpus for the cuneiform editorial-bias study.
Corpus filter: `break_t=0.5`, **≥10 real normalization tokens** (see the main worklog §2). Built with oracc-parser 0.1.6 (Zenodo record 24336925). Labels merged per `scripts/corpus/label_mapping.py` (§3); splits are the frozen per-task stratified 80/10/10 (seed 42, §4).

## Load it
```python
import pandas as pd
df = pd.read_parquet('data/dataset/frozen/corpus_frozen.parquet')
```

## Columns
- `id`, `project`, `umbrella` — text id, ORACC (sub)project, umbrella project.
- `real_tokens` — number of real (present, unbroken at `break_t`) normalization tokens: the corpus-filter quantity, used for per-length-band scoring.
- `transliteration`, `lemmatization`, `normalization` — three word levels (already carry masks `CN`/`NUM`/… and `X` for broken words).
- `unicode_masked` — the fourth level, **word-segmented** cuneiform with the SAME masks/`X`/`UNK` as the others. For the *unsegmented* unicode level, split every cuneiform token into codepoints but keep ASCII tags whole (`scripts/corpus/unicode_masked.unsegment`, re-exported by the model loader).
- `genre_norm`, `provenance_norm`, `period_norm` — merged task labels.
- `split_genre`, `split_provenance`, `split_period` — `train`/`val`/`test`, or `""` if the text is excluded from that task.

## Tasks (train on TRAIN, model-select on VAL, report on TEST)
- **genre** — 16,378 texts, 11 classes (train 13,102 / val 1,638 / test 1,638). Classes: Legal 4078, Administrative 3956, Letter 3503, Royal Inscription 1839, Astronomical 1235, Scholarly 941, Ritual/Incantation 321, Literary 212, Laws 101, Lexical 101, Treaty 91
- **provenance** — 14,172 texts, 29 classes (train 11,337 / val 1,417 / test 1,418). Classes: Nineveh 4795, Uruk 2549, Assur 1979, Babylon 1016, Nimrud 978, Ugarit 680, Sippar 403, Dur-Katlimmu 377, Borsippa 271, Ur 155, Huzirina 104, Tell Rimah 99, Guzana 74, Byblos 72, Kār-Tukultī-Ninurta 69, Tell Chuera 65, Šibaniba 59, Ma'allanate 50, Nippur 48, Larsa 47, Balāwāt 45, Dur-Sharrukin 45, Marqasu 41, Kutha 36, Susa 24, Tell Billa 24, Tell 'Ali 24, Kish 23, Persepolis 20
- **period** — 15,990 texts, 9 classes (train 12,792 / val 1,599 / test 1,599). Classes: Neo-Assyrian 7346, Neo-Babylonian 2635, Middle Assyrian 2127, Hellenistic 1254, Middle Babylonian 995, Achaemenid 901, Old Babylonian 561, Parthian 110, Old Assyrian 61

## Regenerate
`PYTHONUTF8=1 python scripts/corpus/freeze_dataset.py` (needs the flat cache and splits; a plain clone already has this frozen file, so regeneration is only for when the corpus/label rules change).
