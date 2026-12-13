> **2026-12-13:** labels relabelled and the provenience split redrawn (worklog §12). The chunks are unchanged; per-class and per-split chunk counts below refer to the labels and provenience split before the relabel.

# Chunked dataset — corpus_chunked

Derived from `data/dataset/frozen/corpus_frozen.parquet` by `scripts/corpus/chunk_corpus.py` (worklog §2b). Long texts are cut at line boundaries into near-equal parts of at most **100 normalization words**, each kept as its own unit with its parent's labels and frozen splits (all chunks of a text are in the same split). Chunks with < 10 real tokens are dropped.

- Texts: **16,316** → units: **29,838**
- Texts split: **5,603** (34.3%), into 19,125 chunks; chunks per split text: median 2, mean 3.4, max 73; split into 2: 3,029, 3: 977, 4+: 1,307
- Chunks dropped (< 10 real tokens): 746; over-long single lines split: 5; texts with no chunk with >= 10 real tokens (kept whole, unsplit): 79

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
| Legal | 4,192 | 1,456 | 34.7 | 26.2 | 6,424 |
| Administrative | 3,946 | 600 | 15.2 | 10.8 | 4,912 |
| Letter | 3,499 | 1,275 | 36.4 | 22.9 | 5,106 |
| Royal Inscription | 1,587 | 635 | 40.0 | 11.4 | 4,409 |
| Astronomical | 1,234 | 593 | 48.1 | 10.7 | 3,963 |
| Scholarly | 885 | 503 | 56.8 | 9.1 | 2,414 |
| Ritual/Incantation | 310 | 216 | 69.7 | 3.9 | 966 |
| Literary | 204 | 137 | 67.2 | 2.5 | 605 |
| Lexical | 100 | 45 | 45.0 | 0.8 | 200 |
| Treaty | 90 | 46 | 51.1 | 0.8 | 261 |
| Laws | 84 | 50 | 59.5 | 0.9 | 264 |
| **total** | 16,131 | 5,556 | 34.4 | 100 | 29,524 |

### provenance

| class | texts | split | % of class split | % of all split | units after chunking |
|---|---:|---:|---:|---:|---:|
| Nineveh | 4,704 | 1,815 | 38.6 | 38.4 | 8,067 |
| Uruk | 2,522 | 733 | 29.1 | 15.5 | 4,242 |
| Assur | 1,907 | 419 | 22.0 | 8.9 | 2,893 |
| Babylon | 978 | 563 | 57.6 | 11.9 | 3,378 |
| Nimrud | 963 | 354 | 36.8 | 7.5 | 1,860 |
| Ugarit | 677 | 118 | 17.4 | 2.5 | 832 |
| Sippar | 411 | 84 | 20.4 | 1.8 | 585 |
| Dur-Katlimmu | 378 | 109 | 28.8 | 2.3 | 542 |
| Borsippa | 268 | 126 | 47.0 | 2.7 | 441 |
| Nippur | 119 | 77 | 64.7 | 1.6 | 235 |
| Ur | 106 | 30 | 28.3 | 0.6 | 171 |
| Tell Rimah | 99 | 4 | 4.0 | 0.1 | 104 |
| Huzirina | 83 | 51 | 61.4 | 1.1 | 253 |
| Guzana | 75 | 3 | 4.0 | 0.1 | 78 |
| Byblos | 72 | 59 | 81.9 | 1.2 | 165 |
| Kār-Tukultī-Ninurta | 69 | 32 | 46.4 | 0.7 | 186 |
| Tell Chuera | 65 | 12 | 18.5 | 0.3 | 81 |
| Šibaniba | 59 | 3 | 5.1 | 0.1 | 62 |
| Ma'allanate | 50 | 18 | 36.0 | 0.4 | 69 |
| Larsa | 46 | 23 | 50.0 | 0.5 | 99 |
| Dur-Sharrukin | 45 | 19 | 42.2 | 0.4 | 238 |
| Balāwāt | 45 | 6 | 13.3 | 0.1 | 61 |
| Marqasu | 41 | 10 | 24.4 | 0.2 | 51 |
| Kutha | 36 | 31 | 86.1 | 0.7 | 90 |
| Susa | 26 | 5 | 19.2 | 0.1 | 34 |
| Tell 'Ali | 24 | 1 | 4.2 | 0.0 | 25 |
| Tell Billa | 24 | 8 | 33.3 | 0.2 | 32 |
| Kish | 23 | 9 | 39.1 | 0.2 | 47 |
| **total** | 13,915 | 4,722 | 33.9 | 100 | 24,921 |

### period

| class | texts | split | % of class split | % of all split | units after chunking |
|---|---:|---:|---:|---:|---:|
| Neo-Assyrian | 7,068 | 2,683 | 38.0 | 50.2 | 13,230 |
| Neo-Babylonian | 2,642 | 445 | 16.8 | 8.3 | 3,494 |
| Middle Assyrian | 2,068 | 408 | 19.7 | 7.6 | 2,888 |
| Hellenistic | 1,246 | 879 | 70.5 | 16.4 | 4,166 |
| Achaemenid | 999 | 494 | 49.4 | 9.2 | 1,782 |
| Middle Babylonian | 994 | 247 | 24.8 | 4.6 | 1,346 |
| Old Babylonian | 556 | 81 | 14.6 | 1.5 | 700 |
| Parthian | 110 | 105 | 95.5 | 2.0 | 847 |
| Old Assyrian | 60 | 7 | 11.7 | 0.1 | 72 |
| **total** | 15,743 | 5,349 | 34.0 | 100 | 28,525 |

## Per split

| task | split | texts | split texts | units |
|---|---|---:|---:|---:|
| genre | train | 12,904 | 4,396 | 23,518 |
| genre | val | 1,613 | 576 | 2,958 |
| genre | test | 1,614 | 584 | 3,048 |
| provenance | train | 11,132 | 3,794 | 19,836 |
| provenance | val | 1,391 | 462 | 2,592 |
| provenance | test | 1,392 | 466 | 2,493 |
| period | train | 12,594 | 4,323 | 22,819 |
| period | val | 1,574 | 511 | 2,707 |
| period | test | 1,575 | 515 | 2,999 |

## Regenerate
`PYTHONUTF8=1 python scripts/corpus/chunk_corpus.py`
