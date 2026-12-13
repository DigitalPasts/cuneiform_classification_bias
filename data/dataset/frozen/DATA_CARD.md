# Frozen dataset — corpus_frozen

**16,316 texts.** Frozen corpus for the cuneiform editorial-bias study.
Corpus filter: `break_t=0.5`, **≥10 real normalization tokens** (see the main worklog §2). Built with oracc-parser 0.1.7 (Zenodo record 24462772). Labels merged per `scripts/corpus/label_mapping.py` (§3); splits are the frozen per-task stratified 80/10/10 (seed 42, §4). Word levels are Unicode-NFC; duplicates (one tablet in several projects, or identical text) are reduced to one row each, listed in `duplicates.csv` (§2c).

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
- **genre** — 16,131 texts, 11 classes (train 12,904 / val 1,613 / test 1,614). Classes: Legal 4152, Administrative 3991, Letter 3499, Royal Inscription 1587, Astronomical 1234, Scholarly 880, Ritual/Incantation 310, Literary 204, Lexical 100, Treaty 90, Laws 84
- **provenance** — 13,916 texts, 28 classes (train 11,132 / val 1,392 / test 1,392). Classes: Nineveh 4704, Uruk 2522, Assur 1907, Babylon 978, Nimrud 963, Ugarit 677, Sippar 411, Dur-Katlimmu 378, Borsippa 268, Nippur 119, Tell Rimah 99, Tell Khaiber 85, Huzirina 83, Šibaniba 83, Guzana 75, Byblos 72, Kār-Tukultī-Ninurta 69, Tell Chuera 65, Ma'allanate 50, Larsa 46, Balāwāt 45, Dur-Sharrukin 45, Marqasu 41, Kutha 37, Susa 26, Tell 'Ali 24, Kish 23, Ur 21
- **period** — 15,743 texts, 9 classes (train 12,594 / val 1,574 / test 1,575). Classes: Neo-Assyrian 7068, Neo-Babylonian 2642, Middle Assyrian 2068, Hellenistic 1246, Achaemenid 999, Middle Babylonian 994, Old Babylonian 556, Parthian 110, Old Assyrian 60

*Relabelled 2026-12-13 (worklog §12, scripts/corpus/relabel_frozen.py and resplit_provenance.py): genre map fix (45 texts), provenience same-site merges and Tell Khaiber split out of Ur (110 texts), provenience re-split. Texts, genre and period splits unchanged.*

## Regenerate
`PYTHONUTF8=1 python scripts/corpus/freeze_dataset.py` (needs the flat cache and splits; a plain clone already has this frozen file, so regeneration is only for when the corpus/label rules change).
