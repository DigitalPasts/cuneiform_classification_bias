# Chunked dataset — corpus_chunked

Derived from `data/dataset/frozen/corpus_frozen.parquet` by `scripts/corpus/chunk_corpus.py` (worklog §2b). Long texts are cut at line boundaries into near-equal parts of at most **100 normalization words**, each kept as its own unit with its parent's labels and frozen splits (all chunks of a text are in the same split). Chunks with < 10 real tokens are dropped.

- Texts: **16,571** → units: **30,712**
- Texts split: **5,671** (34.2%), into 19,812 chunks; chunks per split text: median 2, mean 3.5, max 73; split into 2: 3,024, 3: 995, 4+: 1,364
- Chunks dropped (< 10 real tokens): 760; over-long single lines split: 5; texts with no chunk with >= 10 real tokens (kept whole, unsplit): 80

## Load it
```python
import pandas as pd
df = pd.read_parquet('data/dataset/chunked/corpus_chunked.parquet')
```
`parent_id` joins a chunk to its frozen text; text-level scores aggregate the chunk predictions per `parent_id`.

## Split texts per task and class
(`chunking_by_label.csv`; `pct_texts_split` = share of that class's texts that were split; `share_of_all_split_texts` = that class's share of the task's split texts)

### genre

| class | texts | split | % of class split | % of all split | units after chunking |
|---|---:|---:|---:|---:|---:|
| Legal | 4,078 | 1,377 | 33.8 | 24.5 | 6,210 |
| Administrative | 3,956 | 602 | 15.2 | 10.7 | 4,927 |
| Letter | 3,503 | 1,276 | 36.4 | 22.7 | 5,115 |
| Royal Inscription | 1,839 | 719 | 39.1 | 12.8 | 5,137 |
| Astronomical | 1,235 | 593 | 48.0 | 10.6 | 3,964 |
| Scholarly | 941 | 533 | 56.6 | 9.5 | 2,540 |
| Ritual/Incantation | 321 | 224 | 69.8 | 4.0 | 1,040 |
| Literary | 212 | 142 | 67.0 | 2.5 | 631 |
| Laws | 101 | 61 | 60.4 | 1.1 | 347 |
| Lexical | 101 | 46 | 45.5 | 0.8 | 204 |
| Treaty | 91 | 46 | 50.5 | 0.8 | 262 |
| **total** | 16,378 | 5,619 | 34.3 | 100 | 30,377 |

### provenance

| class | texts | split | % of class split | % of all split | units after chunking |
|---|---:|---:|---:|---:|---:|
| Nineveh | 4,795 | 1,852 | 38.6 | 38.6 | 8,506 |
| Uruk | 2,549 | 749 | 29.4 | 15.6 | 4,296 |
| Assur | 1,979 | 455 | 23.0 | 9.5 | 3,103 |
| Babylon | 1,016 | 582 | 57.3 | 12.1 | 3,475 |
| Nimrud | 978 | 360 | 36.8 | 7.5 | 1,934 |
| Ugarit | 680 | 119 | 17.5 | 2.5 | 840 |
| Sippar | 403 | 81 | 20.1 | 1.7 | 577 |
| Dur-Katlimmu | 377 | 108 | 28.6 | 2.2 | 540 |
| Borsippa | 271 | 128 | 47.2 | 2.7 | 449 |
| Ur | 155 | 30 | 19.4 | 0.6 | 220 |
| Huzirina | 104 | 68 | 65.4 | 1.4 | 327 |
| Tell Rimah | 99 | 4 | 4.0 | 0.1 | 104 |
| Guzana | 74 | 3 | 4.1 | 0.1 | 77 |
| Byblos | 72 | 59 | 81.9 | 1.2 | 165 |
| Kār-Tukultī-Ninurta | 69 | 32 | 46.4 | 0.7 | 186 |
| Tell Chuera | 65 | 12 | 18.5 | 0.2 | 81 |
| Šibaniba | 59 | 3 | 5.1 | 0.1 | 62 |
| Ma'allanate | 50 | 18 | 36.0 | 0.4 | 69 |
| Nippur | 48 | 18 | 37.5 | 0.4 | 86 |
| Larsa | 47 | 23 | 48.9 | 0.5 | 100 |
| Balāwāt | 45 | 6 | 13.3 | 0.1 | 61 |
| Dur-Sharrukin | 45 | 19 | 42.2 | 0.4 | 238 |
| Marqasu | 41 | 10 | 24.4 | 0.2 | 51 |
| Kutha | 36 | 31 | 86.1 | 0.6 | 90 |
| Tell 'Ali | 24 | 1 | 4.2 | 0.0 | 25 |
| Tell Billa | 24 | 8 | 33.3 | 0.2 | 32 |
| Susa | 24 | 3 | 12.5 | 0.1 | 30 |
| Kish | 23 | 9 | 39.1 | 0.2 | 47 |
| Persepolis | 20 | 10 | 50.0 | 0.2 | 27 |
| **total** | 14,172 | 4,801 | 33.9 | 100 | 25,798 |

### period

| class | texts | split | % of class split | % of all split | units after chunking |
|---|---:|---:|---:|---:|---:|
| Neo-Assyrian | 7,346 | 2,792 | 38.0 | 51.6 | 14,084 |
| Neo-Babylonian | 2,635 | 443 | 16.8 | 8.2 | 3,486 |
| Middle Assyrian | 2,127 | 436 | 20.5 | 8.1 | 3,066 |
| Hellenistic | 1,254 | 882 | 70.3 | 16.3 | 4,179 |
| Middle Babylonian | 995 | 247 | 24.8 | 4.6 | 1,347 |
| Achaemenid | 901 | 421 | 46.7 | 7.8 | 1,594 |
| Old Babylonian | 561 | 81 | 14.4 | 1.5 | 705 |
| Parthian | 110 | 105 | 95.5 | 1.9 | 847 |
| Old Assyrian | 61 | 7 | 11.5 | 0.1 | 73 |
| **total** | 15,990 | 5,414 | 33.9 | 100 | 29,381 |

## Per split

| task | split | texts | split texts | units |
|---|---|---:|---:|---:|
| genre | train | 13,102 | 4,495 | 24,234 |
| genre | val | 1,638 | 549 | 3,067 |
| genre | test | 1,638 | 575 | 3,076 |
| provenance | train | 11,337 | 3,842 | 20,624 |
| provenance | val | 1,417 | 481 | 2,618 |
| provenance | test | 1,418 | 478 | 2,556 |
| period | train | 12,792 | 4,340 | 23,612 |
| period | val | 1,599 | 538 | 2,997 |
| period | test | 1,599 | 536 | 2,772 |

## Regenerate
`PYTHONUTF8=1 python scripts/corpus/chunk_corpus.py`
