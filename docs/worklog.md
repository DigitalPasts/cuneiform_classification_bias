# Worklog — Cuneiform Editorial-Bias Study (EACL 2027)

> **Purpose.** Current-state record of the study: goal, decisions + rationale,
> environment, data, and where work stands. With
> [`fable_suggestions_130726.md`](fable_suggestions_130726.md) (the strategic plan)
> this is the **two-file briefing** a fresh session needs. Also collects the
> numbers for the paper's Methods / Dataset sections. Kept pruned to what's
> current — superseded decisions are removed, not archived.

Last updated: **2026-11-27** (Session 8: ctij added with oracc-parser 0.1.7, Unicode NFC,
cross-project duplicates removed, pre-grid data/tokenizer audit + tokenizer fixes, all
smoke runs, grid budget fixed; baselines + information analyses rerun).

---

## 0. RESUME HERE (for a new session)

Local repo: `C:\Users\aromach\Documents\GitHub\cuneiform_classification_bias`. The ORACC
data is **not** committed — regenerate it from Zenodo (`scripts/download/download_data.py`,
record pinned in `scripts/download/project_slugs.json`); the full rebuild order is in the
README.

- **Env:** `conda activate oracc_bias` (Python 3.12; **`oracc-parser` 0.1.7** from PyPI;
  + pandas, scikit-learn, pyarrow, matplotlib, tabulate). Interpreter:
  `C:/Users/aromach/anaconda3/envs/oracc_bias/python.exe`. The transformer grid uses its
  own envs (`MODEL_GRID_GUIDE.md`; mDeBERTa in `oracc_models_t4`).
- Run scripts with `PYTHONUTF8=1` on Windows (cuneiform in stdout).

**State.**
- Corpus: 140 projects (ctij added, §2c), ≥10 real norm tokens, NFC, **duplicates
  removed → 16,316 texts** (§2, §2c); labels merged (§3); per-task splits + corpus
  **FROZEN** (§4, §9); chunked into **29,838 units** (§2b).
- Everything CPU-side **rerun on this corpus 2026-11-27**: NB/LR baselines (§6),
  sensitivity (§6b c), information analyses (§10), chunk-cap calibration (§2b),
  tokenizer audit, figures. All numbers in this worklog are the current corpus's unless
  marked as pre-dedup / 16,571 texts.
- **Pre-grid audit done** (§9.3): data checks pass; tokenizer fixes (mDeBERTa `lstrip`,
  CAMeLBERT unknown characters); all five models smoke-tested on the chunked corpus;
  multi-epoch save/early-stop/best-reload, `run_grid` orchestration (dry run) and
  GPU memory across consecutive runs tested.
- **Grid budget fixed: option B** (§9.3): LR per model × level on genre, 3 seeds on every
  cell, 220 runs, ~5.6 GPU-days at 7 epochs.
- **Paper draft** (§11): `docs/ACL_article.tex` + `docs/NLP.bib` (gitignored, local /
  Overleaf only). Corpus numbers updated to this corpus 2026-11-27 (old lines kept as
  `% [superseded 2026-11-27 …]` comments) — **re-upload the `.tex` and
  `figures/chunking_class_shift.pdf` to Overleaf.**

- **Transformer grid DONE** (§9.4: 220 runs, 10 epochs; the paper's headline results) and
  the mDeBERTa provenance per-task LR check (§9.4, Follow-up 1; in the paper).
- **30-epoch re-sweep DONE** (§9.5; kept in the repo, not in the paper for now).

**Next:** per-class F1 (genre / provenance small classes), length bands, then the paper's
Discussion and Conclusion.

Everything is loaded in code via `label_mapping.load_corpus()` +
`add_normalized_labels()` (instant once the flat cache exists). Rebuild the materialized
corpus/figure with `PYTHONUTF8=1 python scripts/corpus/build_dataset.py -b 0.5 -r 10`.

---

## 1. Project in one paragraph

Rebuilding a 2023 Yale class paper (Akkadian text classification) into an EACL 2027
long paper. Thesis: the successive **layers of scholarly interpretation** on
cuneiform — transliteration → lemmatization → normalization → Unicode — are human
annotation choices that inject *modern editorial bias* into downstream NLP.
`oracc-parser` is the open infrastructure making the study reproducible. Full
reasoning, model lineup, statistics plan and calendar are in
`fable_suggestions_130726.md`.

**Scope decisions locked in:**
- **Cut BabyLemmatizer** (separate data-journal paper later); annotated-only corpus.
- **Fresh dataset** (no continuity constraint).
- **Model grid = tokenizer granularity × pretraining language** (revised 2026-11-18,
  §9): mDeBERTa-v3-base, **mmBERT-base** (replaces XLM-R), CAMeLBERT-mix, CANINE-c,
  **ByT5-base** encoder + NB/LogReg baselines; per-model **LR sweep + multiple seeds**.
  ByT5 *size scaling* is out of scope (future article).
- **Mutual-information stats section** separating linguistic signal from editorial
  fingerprints; optional project-leakage probe + cross-project splits.
- Classification targets: **genre / provenance / period**.

---

## 2. Corpus definition — DECIDED

**Data.** oracc-parser **0.1.7**, Zenodo record **24462772** (2026-11-23): **140 projects,
43,654 per-text word CSVs** (32 umbrella zips). vs record 24336925 (0.1.6, 2026-11-18):
adds `ctij` (142 texts, §2c); every other word CSV is unchanged. (24336925 itself vs
20625379 added `atae/saab0509`, 142 texts dropped by a trailing slash in the package
metadata, and dropped the empty `balt/P365637.csv`.)
`scripts/download/download_data.py [--check]` regenerates + verifies them against the
pinned list and record in `scripts/download/project_slugs.json`. The on-disk CSVs are
already `oracc-parser` output (schema = `record_to_word_dataframe`); no re-parsing of
raw ORACC JSON is needed.

**Census** (`scripts/census/validate_data.py` → `data/census/data_validation_per_text.csv`):
one row per text with per-break-threshold coverage `nm_cov_{t}/lm_cov_{t}/tl_cov_{t}`
at `t = 0.1…1.0`. Numbers & proper nouns are masked (counted present), matching the
experiments. Parsed corpus = **43,654 texts**.

**Sparsity — a headline dataset fact (paper material):** median normalization
coverage is **0.000 at every break threshold**; mean only ~0.25–0.34. More than half
of all texts (even ≥10 tokens) carry essentially no normalization. The annotation
layer is sparse.

**Corpus filter (DECIDED, revised 2026-11-18):** keep texts with **≥ 10 REAL norm tokens
at `break_t=0.5`** → **16,705 texts**, **16,316 after removing duplicates** (§2c). A
*real* token = present-and-unbroken norm token
(non-`X`, non-`UNK`; masked numbers/PNs count present) = `coverage(break_t) ×
total_tokens`. `break_t=0.5` is the *definition of a real token* — a token counts only
if ≤50% of its signs survive. An absolute count gives a clean guarantee (every text has
≥10 usable tokens) with no coverage-ratio knob.

Sweep (real tokens ≥ N, no coverage cutoff; census on the 0.1.7 data, before
deduplication):
```
   N   break_t=0.5   break_t=1.0
   5     18,230        18,935
  10     16,705        17,687
  15     15,090        16,342
  20     13,580        14,919
  25     12,182        13,503
  30     10,936        12,291
```

**Why 10 (was 20).** The threshold was 20 through Session 5 (chosen from the sweep as a
practical cut; the baselines showed sensible difficulty). The real-token sensitivity
check (§6b) showed that ≥20 costs nothing on texts with ≥20 tokens but generalizes poorly
to fragmentary texts (−14 to −19 accuracy points on 5–9-token texts), and that adding
short texts to TRAINING recovers much of that. Fragmentary texts matter to the study, so
the threshold was lowered to 10, which captures most of that gain. The ≥20 corpus
(13,463 texts, 0.1.6) is preserved in git at commit `f5af050`.

**Builder** (`scripts/corpus/build_dataset.py`, flags `-b break_t -r min_real_tokens`,
default `-r 10`; `-c/-m` is a legacy coverage-mode path kept only for exploration).
`break_t` changes the parse, so each break level is parsed once (~12 min for all 140
projects on this machine) into `data/flat_cache/flat_break{t}.parquet`; the real-token
filter is then an instant row-select. Writes `data/dataset/dataset_{tag}.csv` (metadata +
`umbrella` column + the four level strings) and `results/figures/labels_{tag}.png`.

---

## 2b. Chunking long texts — DECIDED 2026-11-19 (`scripts/corpus/chunk_corpus.py`)

**Why.** Every model has a fixed input limit: 512 subword tokens, 2,048 CANINE codepoints,
ByT5 bytes. The tokenizer audit showed 9–22% of texts over 512 subword tokens (4–16% with
the 2026-11-27 corpus and tokenizer fixes, §9.3), and the
models would silently keep only the beginning. Instead, long texts are **cut in advance**
into pieces that fit, and each piece is its own unit carrying its parent's labels. This
is also a realistic task: fragmentary tablets still need attribution.

**Rules.**
- **Unit = tablet lines.** All four levels have identical line breaks, so chunk
  boundaries are identical at every level. Word counts per line differ between levels
  in ~22% of texts, so word-based cuts would not align.
- **Cap = 100 normalization words** (incl. `X`/masks). A longer text is cut into
  n = ceil(words / 100) contiguous, near-equal parts at line boundaries, so 130 words
  become 2 × ~65, not 100 + 30. n is raised if a part still exceeds the cap. A single
  line over the cap is split into near-equal word runs; this happened 5 times.
- **Each chunk must pass the corpus filter** (≥10 real tokens); shorter chunks are
  dropped (760). If no chunk of a text passes, the text is kept whole (80 texts), so no
  text leaves the corpus.
- **Labels and frozen per-task splits are inherited**, so all chunks of a text are in
  the same split (asserted in `chunk_corpus.py` and the grid's offline tests).

**Cap choice.** Measured by tokenizing every chunk with every model as trained (with vocab
extension; `scripts/models/calibrate_chunk_cap.py` →
`data/dataset/chunked/cap_calibration.csv`). Criterion: ≤1% of chunks over any model's
limit at any level. The binding cell is **ByT5 on unsegmented unicode** (4 UTF-8 bytes
per sign); the subword models on transliteration/unicode come next. Lemmatization,
normalization, CANINE and CAMeLBERT never bind. Worst cell per option (decided on the
2026-11-19 corpus; **re-measured 2026-11-27** on the current corpus with the current
tokenization, §9.3 — numbers below; `cap_calibration.csv` holds all three caps):

| option | texts split | units | chunks dropped | worst cell over limit |
|---|---:|---:|---:|---|
| cap 80, ByT5 1,024 | 7,122 (44%) | 34,891 | 1,334 | 0.50% (ByT5 unicode at 1,024) |
| **cap 100, ByT5 2,048 (chosen)** | 5,603 (34%) | 29,838 | 746 | 0.35% (mmBERT unicode); ByT5 0.02% |
| cap 120, ByT5 2,048 | 4,485 (27%) | 26,610 | 459 | 2.4% (mmBERT unicode; 0.6% of tokens lost) |

ByT5 at 1,024 with cap 100 would truncate 3.5% of unicode chunks (3.9% on the old
corpus), hence 2,048 (batch 2 × accumulation 8, no gradient checkpointing; §9.2). At cap
100, at most 0.26% of tokens are lost to truncation in any cell.

**Result** (`data/dataset/chunked/`: `corpus_chunked.parquet` [git-tracked],
`CHUNK_CARD.md`, `chunking_by_label.csv`, `chunking_by_split.csv`):
16,316 texts → **29,838 units**; **5,603 texts split (34.3%)** into 19,125 chunks
(median 2, mean 3.4, max 73 per text; 3,029 into 2, 977 into 3, 1,307 into 4+);
746 chunks dropped (<10 real tokens), 79 texts kept whole, 5 over-long lines split.

**Which texts were split (paper material).** Splitting is very uneven across classes,
because text length is:
- **period:** Parthian 95.5% of texts split, Hellenistic 70.5%, Achaemenid 49.4%,
  Neo-Assyrian 38.0%, vs Neo-Babylonian 16.8%, Old Babylonian 14.6%, Old Assyrian 11.7%.
- **genre:** Ritual/Incantation 69.7%, Literary 67.2%, Laws 59.5%, Scholarly 56.8%, vs
  Administrative 15.2%; Legal 34.7%, Letter 36.4%.
- **provenance:** Kutha 86.1%, Byblos 81.9%, Nippur 64.7%, Huzirina 61.4%, Babylon 57.6%,
  vs Guzana 4.0%, Tell Rimah 4.0%, Tell 'Ali 4.2%, Šibaniba 5.1%.

Consequence: **unit-level class balance shifts toward long-text classes.** For example,
Hellenistic is 7.9% of period texts but 14.6% of units, Parthian 0.7% → 3.0%, and
Administrative 24.5% of genre texts → 16.6% of units. Training therefore sees long-text
classes more often than the text counts suggest, and chunk-level test scores weight
them more. **Not rebalanced** (decided 2026-11-19): the chunked baselines show no cost at
the text level (§6), so chunks are not loss-weighted by 1/n_chunks.

**Figure:** `scripts/analysis/chunking_figure.py` →
`results/figures/chunking_class_shift.{png,pdf}`. For each class, its share of the task's
texts before vs units after chunking (dumbbell, log scale), plus the % of its texts split.

**Scoring.** Every model is scored at both units:
- **chunk:** each unit as an independent text (the fragment-attribution task);
- **text:** the chunk class probabilities averaged per `parent_id`, then argmax
  (comparable with the unchunked corpus and the earlier baselines).

LR selection and early stopping use chunk-level VAL macro-F1. Length bands
(`score_length_bands.py`) band chunks by their own real tokens and texts by the
whole-text real tokens.

---

## 2c. ctij, Unicode NFC, duplicates — DECIDED 2026-11-27 (`label_mapping.load_corpus`)

**ctij added.** oracc-parser **0.1.7** + Zenodo record **24462772** (2026-11-23) add the
project `ctij` (Cuneiform Texts mentioning Israelites, Judeans and related groups): **142
texts**, mostly Legal / Achaemenid / Nippur (Murašû-type archives) + some Neo-Assyrian
from Nineveh/Kalhu. Between the two Zenodo versions only `ctij.zip` (new),
`catalogues.zip` (+`ctij.csv`; the other 139 catalogues byte-identical) and the JSON bundle
changed; 0.1.7 changes no parsing code, only the download logic and the enrichment tables
(10 new city→Pleiades rows, used by no other project's catalogue). **Verified after the
rebuild:** all 43,512 old rows of the flat cache and the census are identical; only the
142 ctij rows are new. 134 ctij texts pass the ≥10 filter, 129 after dedup (Legal 120 /
Administrative 9; Achaemenid 107 / Neo-Assyrian 13 / Neo-Babylonian 9; Nippur 87, Sippar
14, …). 0.1.7 downloads the *newest* dataset version by default, so the record is now
pinned in `scripts/download/project_slugs.json` (`zenodo_record`), read by
`download_data.py` and the data card.

**NFC.** ORACC mixes precomposed and combining diacritics (two byte-different `qīpu`).
All word levels are NFC-normalized in `load_corpus` (and the unicode level in
`freeze_dataset`), so identical words are identical bytes for every model. Affected
≤0.04% of tokens; it mattered mainly for CANINE / ByT5 / mmBERT, which have no
normalizer (mDeBERTa's NFKC already merged them).

**Duplicates (leakage).** The audit found **286 tablets in more than one project**
(RINAP 5 vs 5p1, RIBo Babylon 6 vs RINAP 4/5, tcma-assur vs tcma-laws, cams-gkab vs
ccpo, …) plus distinct ids with identical text. Per task, 86–107 such groups had copies
in different splits: **2.7–3.8% of each task's test texts had a copy in train/val**, and
15–33 groups per task even had conflicting labels. Rule (`duplicate_groups`): rows are
linked if they share a tablet id (P/Q/X number) OR an identical string at any of
transliteration / lemmatization / normalization (transitively); **one row per group is
kept** = most real tokens, then most total tokens, then the alphabetically first id.
Result: **285 groups, 389 rows dropped** (358 same tablet, 31 identical text), most from
rinap-rinap5p1 110, ribo-babylon6 65, rinap-rinap5 57, tcma-laws 42. Logged per row in
`data/dataset/frozen/duplicates.csv`. Biggest class losses: Royal Inscription −252
(1,839 → 1,587), Neo-Assyrian −295, Nineveh −94, Assur −75, Ur −49, Laws −17 (101 → 84).
**Persepolis** (exactly 20 texts) lost one identical-text dedicatory formula and fell
below the 20-text cutoff → `Other`: provenance now **28 classes**. After dedup: no tablet
id and no identical text-level string is shared; identical *chunks* across different
texts remain in ≤0.1% of test chunks (formulaic passages; legitimate).

**Corpus now:** 16,705 texts pass the filter → **16,316 after dedup** → **29,838
chunked units** (5,603 texts split). Tasks: genre 16,131 / 11 classes; provenance 13,915
/ 28; period 15,743 / 9.

---

## 3. Label merging — all rules in `scripts/corpus/label_mapping.py`

`add_normalized_labels(df)` adds `provenance_norm / genre_norm / period_norm`. Run the
module directly (`--label provenance|genre|period`) to emit per-class review CSVs to
`data/label_review/`. Recovery rules that pull from *other* raw catalogue fields are
catalogued in `docs/oracc_parser_gaps.md §5`; since oracc-parser 0.1.6 the package
applies the same fallbacks itself (verified identical on every corpus text, §7).

**Important (0.1.6):** the parser's `genre` output now already falls back to
`genres`/`subgenre`/rules, so `label_mapping` reads the **raw catalogue `genre`**
(attached as `raw_genre`) for the `(source, raw_value)` genre-map lookup.

Class counts below are for the current corpus (16,316 texts, §2c).

**Provenance — 28 classes** (+ `Other` 503 + `Uncertain` 1,898, both non-target):
1. *City recovery* (keyed on raw `provenience`): `Babylon (mod. Bābil)→Babylon`,
   `Upi (mod. Opis)→Opis`, `Kish (mod. Tell Ingharra)→Kish`. Now redundant: the 0.1.6
   city table maps all three itself.
2. *Uncertain collapse:* `{CITY NOT MAPPED YET, Uncertain, unknown} → Uncertain`.
3. *Rare-city cutoff:* a city needs **≥20 texts** to be its own class; smaller → `Other`.
   `Other` + `Uncertain` are excluded from the provenance target.
Top: Nineveh 4,704, Uruk 2,522, Assur 1,907, Babylon 978, Nimrud 963, Ugarit 677…
smallest: Susa 26, Tell Billa 24, Tell 'Ali 24, Kish 23. Persepolis (20 before dedup)
fell to 19 and is now `Other` (§2c). Nippur grew from 48 to 119: +87 from ctij, −16
royal-inscription duplicates. The parser's remaining `CITY NOT MAPPED YET` are nearly all
**regions** (Babylonia, Egypt, Assyria, Persia, Various).

**Genre — 11 target classes.** Effective raw value (`genre → genres → subgenre`) looked
up in the **user-curated `data/label_maps/genre_mapping.csv`** (module only reads it),
plus blank recovery (`recover_blank_genre`) from other catalogue fields: whole-project
`asbp-ninmed`+`ccpo` → **Scholarly**; `balt` by publication (exact leading `designation`
token — note `UCP 9/1`≠`UCP 9/12`, `GCCI 1`≠`GCCI 2`) `VS 3`+`AnOr 08` → **Legal**,
`YOS 17`+`GCCI 1`+`UCP 9/1` → **Administrative**.
Classes: Legal 4,192, Administrative 3,946, Letter 3,499, Royal Inscription 1,587,
Astronomical 1,234, Scholarly 885, Ritual/Incantation 310, Literary 204, Lexical 100,
Treaty 90, Laws 84. Non-target: `Uncertain` 70 + blank 115. 0 unmapped (ctij's raw values
Legal/Administrative/Letter were already in the map).
The ≥10 corpus brought 19 raw values (22 texts, mostly `tcma` subgenres) not in the map;
they were added by analogy to existing rows and reviewed by the user (2026-11-18; the
rows' `Comments` say so) — 20 texts joined target classes, 2 went to `Uncertain`.

**Period — 9 target classes.** `normalize_period(period, date, goal_year)`: title-case
`achaemenid`/`hellenistic` (now done by 0.1.6 itself); merge **`Seleucid`→`Hellenistic`**;
fold **`Unknown`→`Uncertain`** (added 2026-11-18: at ≥10, `Unknown` reaches the 20-text
cutoff and would otherwise become a target class); blank rescues — `date` "7th century
BC" → Neo-Assyrian (asbp), `goal_year` present → Hellenistic (adsd-adart6, coarse: goal
year ≈ predicted not composition year); rare **≥20 cutoff** → `Other`.
Classes: Neo-Assyrian 7,068, Neo-Babylonian 2,642, Middle Assyrian 2,068, Hellenistic
1,246, Achaemenid 999, Middle Babylonian 994, Old Babylonian 556, Parthian 110, Old
Assyrian 60. Non-target: `Other` 14 + `Uncertain` 91 + `First Millennium` 86 + blank 382.

**Per-task drop-sets (what's excluded from each classification target):** genre → drop
blank/`Uncertain`/unmapped; provenance → drop `Other`/`Uncertain`; period → drop
`Other`/`Uncertain`/`First Millennium`/blank. (Encoded as `label_mapping` constants
`PROVENANCE_NON_CITY`, `PERIOD_NON_TARGET`; the paper figure and splits read them so they
can't drift.)

**Leakage notes (paper §5 material).**
- **ID-type ≈ genre/period:** Q-numbers are ~100% royal inscriptions (rinap/riao/ribo),
  X-numbers ~all astronomical diaries (adsd), P-numbers everything else. See
  `scripts/analysis/corpus_stats.py` / `results/corpus_stats_by_project.csv`.
- **Project ≈ label:** many genres are single-project (saao supplies the fine-grained
  letter/report subtypes; adsd the astronomical ones).
- **Damage ↔ label:** admitting more broken / low-coverage texts shifts class balance
  toward fragmentary Neo-Assyrian royal-archive material (top provenance → Nineveh, top
  project → saao, Neo-Assyrian period share up). Visible again going ≥20 → ≥10: Nineveh
  +1,090, Neo-Assyrian +1,587; the biggest new contributors are `balt` (551) and
  `tcma-assur` (222). A clean, quantifiable demonstration of the thesis to report.

---

## 4. Splits — `scripts/corpus/make_splits.py` → `data/dataset/splits.csv`

A **separate stratified 80/10/10 split per task** (each stratified on its own label,
seed 42), reused by the baselines *and* the transformers so their numbers are
comparable. Columns `split_genre / split_provenance / split_period`, each
`train|val|test` or `""` (excluded from that task). Sizes: genre **16,131 / 11 cls**
(train 12,904 / val 1,613 / test 1,614), provenance **13,915 / 28 cls** (11,132 / 1,391
/ 1,392), period **15,743 / 9 cls** (12,594 / 1,574 / 1,575). Splits are drawn after
deduplication (§2c), so no tablet has copies in two splits. Baselines train on TRAIN,
evaluate on TEST; **val is reserved for transformer model selection**.

---

## 5. Unicode mask/X alignment — `scripts/corpus/unicode_masked.py`

oracc-parser's native unicode (`signs_to_unicode`) is built at **sign** granularity
and, unlike the word levels, *drops* masked words and handles breakage per-sign — so it
did **not** carry the same masks/`X`/`UNK` tokens as transliteration/normalization/
lemmatization (the four levels must match). Fix: rebuild the unicode at **word**
granularity, mirroring `words_to_text` (empty→`UNK`, POS∈mask→tag, `break_perc`>0.5→`X`,
precedence **X > mask > UNK**, de-dup by `ref`), emitting each kept word's cuneiform
signs — from the on-disk word CSVs (per-sign `unicode`+`break_info`, `raw_pos`,
`signs_break_pct`), no JSON re-parse. Output is word-segmented (an ASCII tag OR a word's
concatenated signs); the baseline's `unsegment()` splits cuneiform to one codepoint per
token while keeping ASCII tags whole. Cache: `data/flat_cache/unicode_masked_b0.5.parquet`
(the chosen corpus; `-r N` builds `unicode_masked_b0.5_rN.parquet` for other thresholds).

Validated: mask/`X`/`UNK` slots align 1:1 with transliteration. Residual diffs are all
benign — frag-internal ATF markup (`{{ }}` erasure, `;`), logogram/mask-name string
collisions (`EN` = *bēlu*), and **unrenderable-sign `X`** (signs with no Unicode
codepoint, stored as `X` — a genuine coverage gap at the unicode layer, on-theme for
the paper). Not reported upstream on purpose: the sign-level design is intentional.

---

## 6. Baselines — `scripts/analysis/baseline_clf.py` (RUN on the ≥10 corpus)

**Design.** Four word levels — transliteration (the RAW column, with ATF marks),
lemmatization, normalization, unsegmented unicode (§5). Vectorizer:
`token_pattern=r"(?u)\S+"` (whitespace tokens — keeps 1-char tokens, subscripts,
hyphens, `{det}`/`⸢⸣`/`{{}}` marks intact instead of splitting into nonsense),
`lowercase=False`, `ngram_range=(1,3)` all levels, `min_df=20`, `max_df=0.85`, **fit on
TRAIN only** (the 2023 code leaked vocab/IDF across CV folds), sparse. **NB → raw
COUNTS, LR → TF-IDF.** Damage/mask tokens (`X`/`UNK`/`CN`/`NUM`/…) are **kept** (honest;
= what the transformers will see).

**Results** (current corpus, 16,316 texts, rerun 2026-11-27; TEST accuracy / macro-F1;
`results/baselines/summary.csv` + per-class in `results/baselines/perclass/`):
```
task        level            cls  maj    NB acc/f1M     LR acc/f1M
genre       transliteration   11  0.260  0.785/0.617    0.853/0.616
genre       lemmatization     11  0.260  0.814/0.660    0.868/0.648
genre       normalization     11  0.260  0.804/0.635    0.869/0.647
genre       unseg_unicode     11  0.260  0.831/0.681    0.884/0.654
provenance  transliteration   28  0.338  0.611/0.335    0.775/0.369
provenance  lemmatization     28  0.338  0.601/0.354    0.774/0.392
provenance  normalization     28  0.338  0.601/0.324    0.784/0.385
provenance  unseg_unicode     28  0.338  0.666/0.413    0.791/0.390
period      transliteration    9  0.449  0.847/0.705    0.892/0.801
period      lemmatization      9  0.449  0.805/0.665    0.890/0.792
period      normalization      9  0.449  0.837/0.679    0.893/0.812
period      unseg_unicode      9  0.449  0.850/0.743    0.903/0.797
```
**Reading:** genre & period are **easy** (LR acc .85–.90, far above majority .26/.45);
**provenance is the hard task** (28 classes, LR acc ~.78 but macro-F1 only ~.37–.39 —
small cities barely learned). Levels sit within a few points of each other for these
bag-of-ngram models; unseg-unicode has the best accuracy in every task × model cell,
but the macro-F1 ranking is mixed. Versus the pre-dedup corpus (16,571 texts) accuracy
moved by −.011 to +.021 per cell; macro-F1 by −.09 to +.06 (NB provenance −.01 to −.09:
small cities, see §2c). The
**transformer × level grid is where the editorial-bias signal should show**. Numbers are
not directly comparable with the earlier ≥20 baselines (different test sets: the ≥10
test split includes 10–19-token texts).

**Chunked rerun** (`baseline_clf.py --chunked` → `results/baselines/chunked/`; §2b). Train
and test on the 29,838 chunks; score per chunk, and per text (chunk `predict_proba`
averaged per parent). Same vectorizers and splits. TEST accuracy / macro-F1 (current
corpus, rerun 2026-11-27):
```
task        level            unit   maj    NB acc/f1M     LR acc/f1M
genre       transliteration  chunk  0.214  0.787/0.618    0.850/0.627
genre       transliteration  text   0.260  0.795/0.620    0.871/0.642
genre       lemmatization    chunk  0.214  0.813/0.664    0.865/0.642
genre       lemmatization    text   0.260  0.822/0.659    0.883/0.660
genre       normalization    chunk  0.214  0.811/0.655    0.862/0.632
genre       normalization    text   0.260  0.825/0.662    0.884/0.639
genre       unseg_unicode    chunk  0.214  0.828/0.692    0.871/0.650
genre       unseg_unicode    text   0.260  0.832/0.680    0.890/0.677
provenance  transliteration  chunk  0.320  0.682/0.379    0.801/0.389
provenance  transliteration  text   0.338  0.622/0.367    0.781/0.382
provenance  lemmatization    chunk  0.320  0.659/0.367    0.803/0.425
provenance  lemmatization    text   0.338  0.621/0.363    0.788/0.418
provenance  normalization    chunk  0.320  0.669/0.382    0.806/0.435
provenance  normalization    text   0.338  0.624/0.364    0.793/0.426
provenance  unseg_unicode    chunk  0.320  0.706/0.430    0.809/0.438
provenance  unseg_unicode    text   0.338  0.675/0.415    0.802/0.430
period      transliteration  chunk  0.471  0.806/0.669    0.871/0.791
period      transliteration  text   0.449  0.850/0.713    0.893/0.830
period      lemmatization    chunk  0.471  0.772/0.646    0.861/0.742
period      lemmatization    text   0.449  0.805/0.668    0.893/0.803
period      normalization    chunk  0.471  0.807/0.669    0.872/0.802
period      normalization    text   0.449  0.839/0.691    0.897/0.847
period      unseg_unicode    chunk  0.471  0.816/0.743    0.888/0.796
period      unseg_unicode    text   0.449  0.851/0.747    0.909/0.838
```
**Reading:** text-level scores vs the unchunked baselines above (same 1,614 / 1,392 / 1,575
test texts):
- **Accuracy** is up in 23 of 24 cells (+.001 to +.024; NB period/lemmatization ±.000).
- **LR macro-F1** is up in 11 of 12 cells (−.007 to +.041, mean +.024; e.g.
  period/unicode .797 → .838, provenance/normalization .385 → .426).
- **NB macro-F1** is up in 10 of 12 (−.001 to +.041, mean +.011). (On the pre-dedup
  corpus NB provenance macro-F1 *dropped* with chunking; it no longer does.)

So chunking costs nothing at the text level, and helps LR. At the chunk level, scores
are lower than at the text level for period (accuracy NB −.03 to −.04, LR −.02 to −.03)
and genre (−.004 to −.022), but **higher for provenance** (NB +.03 to +.06, LR +.01 to
+.02): chunk scores weight long texts, and long provenance texts (Nineveh, Babylon) are
easier. The transformer grid reports both units the same way.

---

## 6b. Real-token threshold sensitivity — `scripts/analysis/sensitivity_real_tokens.py`

**Paper section (small).** Tracked results in `results/sensitivity/` (produced against
the **≥20** frozen corpus, commit `f5af050`; rerunning now writes to
`results/sensitivity/rerun_r10/` and gives different numbers). NB/LR exactly as §6,
TRAINING threshold N ∈ {5, 10, 15, 20, 25}, scored on a test set that is the **same for
every N** (only the training data varies). Class sets fixed to the frozen ≥20 tasks
(labels without the corpus-dependent rare merges; texts whose label isn't a frozen class
are left out).

**(a) Frozen ≥25 test set** (`--test-set frozen25`; `real_tokens_*.csv`). Test = the
frozen ≥20 TEST texts with ≥25 real tokens (genre 1,196 / provenance 1,023 / period
1,181); training pool at N excludes the task's frozen val+test (N=20 = frozen train,
asserted). Result: **no effect** — macro-F1 within ~±0.02–0.03 from N=5 to N=25 in
essentially every task × level × model cell, and the level ranking per task is stable.
One outlier, period/normalization/LR at N=25 (macro-F1 0.823 → 0.746 at near-constant
accuracy), is the smallest class (Old Assyrian, 26 → 21 train texts) losing its few test
hits: macro-F1 on rare classes is noisy at these test sizes.

**(b) Length-banded test set** (`--test-set length-bands`; `length_bands_*.csv`, the
test ids in `length_bands_test_ids.csv`). Test = 250 texts from each real-token band
5–9, 10–14, 15–19, 20–24, 25+ (1,250 per task), label-stratified within each band in
proportion to that band's own class distribution (seed 42), drawn from all labelled
texts except the frozen val split; training pool at N excludes val + these test texts.
Each band's majority-class share is reported so length effects aren't read off a
shifting label mix. Results (LR accuracy, mean over the 4 levels):
```
                 trained at N=20                       5-9 band, by training N
task        5-9   10-14  15-19  20-24   25+     N=5   N=10   N=15   N=20   N=25
genre      .656   .781   .796   .838   .846    .745   .694   .674   .656   .645
period     .758   .842   .876   .899   .912    .813   .784   .768   .758   .752
provenance .615   .691   .769   .753   .751    .661   .646   .624   .615   .599
```
- **Short texts are much harder:** −19 (genre), −15 (period), −14 (provenance) accuracy
  points from 25+ to 5–9 at N=20. Not a label-mix artefact: for period and provenance the
  short bands are *easier* by majority share (period .64 vs .44; provenance .47 vs .32),
  for genre about equal (.26 vs .28).
- **Training on short texts recovers much of it** (genre 5–9 band +9 pts from N=20 to
  N=5; period +5.5; provenance +4.6) while the 25+ band stays flat. On the full
  mixed-length test set accuracy and macro-F1 rise monotonically as N drops (e.g. period
  LR macro-F1 +6–7 pts). NB gains less than LR.
- **Decision:** threshold lowered to **≥10** (§2).

**(c) Rerun on the current corpus (2026-11-27)** → `results/sensitivity/rerun_r10/`
(tracked; the ≥20 files above stay as the decision record). Here the frozen reference is
the ≥10 corpus (16,316 texts, dedup + ctij), so N=10 = frozen train (asserted). This
needed dedup to be **nested** (`label_mapping._dedupe_nested`): groups are formed among
≥10-token texts first, and shorter texts only drop out against them, so the ≥10 part of
the N=5 corpus is exactly the frozen corpus (before, one short text bridged two groups
and swapped which copy was kept). Results confirm (a) and (b):
- frozen25: macro-F1 range over N per cell median 0.012, max 0.043.
- length bands, LR accuracy (mean over levels), trained at N=20: 5–9 band vs 25+ =
  genre .635 vs .848 (−21), period .766 vs .910 (−14), provenance .600 vs .748 (−15).
  5–9 band from N=20 to N=5: genre +7.8, period +6.3, provenance +5.5; N=10 gets
  +3.7 / +2.7 / +3.5 of that. 25+ band flat (±.01).

---

## 7. Upstream `oracc-parser` bugs — FIXED in 0.1.6 (→ `docs/oracc_parser_gaps.md`)

Found while building the study and reported upstream (`docs/oracc_parser_report.md`);
all fixed in **oracc-parser 0.1.6** (`e37ff59`, Zenodo 24336925), whose 107 tests pass
in `oracc_bias`. Verified on the rebuild: the 13,447 texts of the old corpus are
byte-identical at every level; package `genre_class` = our `genre_norm` on every text;
package period fallbacks = ours; the 3 city-recovery rules are redundant. (Package
`period_source` in the ≥20 corpus: `period` 12,873, `rule:goal_year` 167, `rule:date`
108, none 315.)
1. **`parse_project` crashed on one empty word CSV** → fixed (skips with a warning).
   `build_dataset.parse_project_robust` kept as a no-op fallback.
2. **City table missed spelling variants** → fixed (rows + lenient lookup).
3. **`to_mask` flag always `False`** → fixed.
4. **Emoji `print` crashed cp1252 stdout** → fixed.
5. **Label fields blank when a sibling catalogue column has the answer** → fixed
   (fallbacks + `metadata_rules.csv`; new `genre_source`/`period_source`/`genre_class`).
6. **`atae/saab0509` missing from Zenodo** → fixed (142 texts; 63 in the ≥10 corpus).
*Join-key note (not a bug): census ids use the on-disk slug with dashes (`riao-ria1`);
oracc-parser emits slashes (`riao/ria1`) — normalize `/`→`-` (0.1.6 adds a
`project_slug` field).*

---

## 8. Repository layout & next steps

```
cuneiform_classification_bias\
  .gitignore            # ignores oracc_data/, most of data/ + results/ (except results/sensitivity/)
  requirements.txt      # core deps (oracc-parser>=0.1.7) + modeling stack
  requirements-models.txt
  README.md             # setup + full rebuild order
  MODEL_GRID_GUIDE.md   # how to run the transformer grid locally (§9)
  scripts/
    download/  download_data.py, project_slugs.json   # regenerate oracc_data/ from Zenodo (140 projects; record pinned)
    census/    validate_data.py                        # per-text coverage census
    corpus/    label_mapping.py    # corpus selector + all label merge rules (§2-3) [shared core]
               build_dataset.py    # build+visualize a corpus (-r real-token, §2)
               unicode_masked.py   # mask/X-aligned unicode rebuild (§5; -r for other thresholds)
               make_splits.py      # per-task 80/10/10 splits (§4)
               freeze_dataset.py   # -> data/dataset/frozen/ (self-contained artifact, §9)
               chunk_corpus.py     # -> data/dataset/chunked/ (long texts cut at lines, §2b)
    labels/    genre_recovery.py   # DRAFTS genre_mapping.csv (don't overwrite user edits!)
               blank_review.py     # per-project review of still-unrecovered genre/provenance
               unmapped_cities.py  # inspect CITY NOT MAPPED YET -> raw cities
    analysis/  corpus_stats.py     # per-project ID-type + real-length stats
               label_figure.py     # 2x2 normalized-label figure
               baseline_clf.py     # NB/LR difficulty probe (§6)
               sensitivity_real_tokens.py  # real-token threshold sensitivity (§6b)
               level_information.py   # MI among word levels + label information (§10)
               project_overlap.py     # class-project dependence, project probes, I(P;W|Y) (§10)
               chunking_figure.py     # paper figure: class shares before/after chunking (§2b)
               word_levels_figure.py  # paper Table 1 image, cuneiform in Assurbanipal (§11)
    models/    config, data, modeling, tokenizer_audit, calibrate_chunk_cap, train, run_grid,
               score_length_bands, energy   # transformer grid (§9)
  data/                 # mostly gitignored; git-tracked: label_maps/*, dataset/{splits.csv,frozen/}
    census/       data_validation_per_text.csv (+ summary.txt)
    flat_cache/   flat_break0.5.parquet, unicode_masked_b0.5.parquet (+ _r5 for the sensitivity check)
    label_maps/   genre_mapping.csv (USER-EDITED; +.bak, +additions)  [tracked]
    label_review/ provenance_cities / *_distribution / *_blank_* / *_unmapped_* / ...
    dataset/      dataset_b0.5_r10_norm.csv, splits.csv [tracked], frozen/ [TRACKED: corpus_frozen.parquet + DATA_CARD.md + duplicates.csv],
                  chunked/ [TRACKED: corpus_chunked.parquet, CHUNK_CARD.md, chunking_by_*.csv, cap_calibration.csv]
  results/              # gitignored except sensitivity/
    baselines/    summary.csv, perclass/, chunked/   # NB/LR (§6)
    sensitivity/  real_tokens_*.csv, length_bands_*.csv  [TRACKED; ≥20 reference, §6b]
    information/  level_pairs, label_information, project_* CSVs  [TRACKED; §10]
    models/       summary.csv, tokenizer_audit.csv, <cell>.json  # transformer grid
    figures/      label_figure_b0.5_r10_norm.png/pdf, labels_b0.5_r10_norm.png
  docs/                 # git-TRACKED: worklog.md, worklog_models.md, fable_suggestions_130726.md,
                        #   oracc_parser_gaps.md, oracc_parser_report.md, (PDF),
                        #   figures/ (paper figures). NOT tracked: ACL_article.tex,
                        #   NLP.bib (the paper draft; local + Overleaf, §11)
  oracc_data/           # gitignored; REGENERATE via scripts/download/download_data.py
```

Scripts find the repo root by walking up to `.git`, so subfolder depth is irrelevant;
cross-folder importers add `scripts/corpus` to `sys.path` for `label_mapping` /
`unicode_masked`. (`scripts/models/` is self-contained — depends only on the frozen
parquet + torch/transformers.)

**Next steps.** Done: ~~data~~, ~~census~~, ~~corpus threshold~~ (revised to ≥10),
~~label merges~~, ~~splits~~, ~~unicode fix~~, ~~baselines~~, ~~sensitivity~~, ~~freeze~~,
~~oracc-parser 0.1.6 rebuild~~.
1. Fix the sweep/seed scope from the measured wall-clock (`run_grid.py --plan`), then
   run the transformer grid locally. Envs, audit, chunking and smoke tests are done
   (§2b, §9.2).
2. CPU-only **mutual-information** stats (paper §5), incl. the leakage angles in §3.
3. Optional: cross-project (held-out project) evaluation — now with a citable
   precedent (publication-held-out validation in the Deep Past survey, §9).
4. Assemble results (baselines + grid + MI + tokenizer diagnostics + sensitivity) into
   the paper tables.

See `fable_suggestions_130726.md` §"Work plan" for ordering and the compute budget.

---

## 9. Corpus freeze + transformer grid

**Freeze.** `scripts/corpus/freeze_dataset.py` → **`data/dataset/frozen/corpus_frozen.parquet`**
(16,316 × 14; git-TRACKED; + `duplicates.csv`, §2c) + `DATA_CARD.md` (generated; records the threshold,
oracc-parser version and Zenodo record). One self-contained row per text: `id, project,
umbrella`, the 4 level strings (`unicode_masked` = word-segmented, aligned §5), the 3
merged labels, the 3 per-task split columns. Needs nothing else to train on — no
oracc-parser, no flat cache.

**Transformer grid.** The collaborator handoff (Session 5) was cancelled before any runs;
the grid is run **locally** (RTX 4090, 24 GB, CUDA). `MODEL_GRID_GUIDE.md` (formerly
`COLLABORATOR_GUIDE.md`) has the run order; keep `docs/worklog_models.md` while running.
- **`scripts/models/`** — self-contained package: `config.py` (the grid + hyperparameters —
  the single edit point), `data.py` (loads frozen → per task/level train/val/test; local
  `unsegment`), `modeling.py` (per-family build; **ByT5 encoder+mean-pool head**; subword
  **vocab extension**), `tokenizer_audit.py` (fertility/UNK/seq-length/%truncated — run
  first), `train.py` (one cell via HF Trainer, early-stop on val macro-F1, TEST metrics),
  `run_grid.py` (resumable grid → `results/models/summary.csv`).
  `requirements-models.txt` for deps.
- The models train on the **chunked** corpus (§2b; `config.DATASET`) and are scored per
  chunk and per text. Env, audit and smoke-test findings: §9.2.

### 9.1 Grid design — DECIDED 2026-11-18 (supersedes the July plan's lineup)

Reviewed after a 2026-11 check for newer models and a read of our Deep Past competition
survey (under review). **Implemented in `scripts/models/` (2026-11-18), not yet run**:
config (lineup, `lrs` per model, `SEEDS`, `SWEEP_SCOPE`/`SWEEP_TASK`, `SEED_CELLS`, bf16,
grad checkpointing, `LOG_ENERGY`), `train.py` (one run = model × task × level × LR ×
seed; JSON + per-text test predictions), `run_grid.py` (sweep → VAL selection → seeds;
`--plan`), `score_length_bands.py`, `energy.py` (NVML energy counter), and a
`real_tokens` column in the frozen corpus. Bookkeeping tested offline with fake runs;
energy meter checked at idle on the 4090; no training yet (no torch env). Defaults
(per-cell sweep, 3 seeds everywhere) = **300 runs**; decide scope after the smoke test.

**Lineup (main grid: 5 models × 4 levels × 3 tasks):**

| slot | model (HF id) | why |
|---|---|---|
| multilingual subword | mDeBERTa-v3-base (`microsoft/mdeberta-v3-base`) | the model reviewers expect |
| multilingual subword | **mmBERT-base** (`jhu-clsp/mmBERT-base`) — *replaces XLM-R* | current SOTA multilingual encoder (ICML 2026; ModernBERT arch., 1,800+ langs, beats XLM-R on XTREME/XNLI, 8k context, MIT). Gemma-2 tokenizer (256k) — check in the tokenizer audit whether cuneiform falls back to bytes rather than UNK (a subword↔byte midpoint) |
| language-specific subword | CAMeLBERT-mix | Semitic-transfer hypothesis; no clearly better Arabic encoder found (AraModernBERT evidence mixed) |
| character-level | CANINE-c | no codepoint-level successor exists |
| byte-level | **ByT5-base** encoder (`google/byt5-base`) — *was small* | ByT5-family dominated the Deep Past challenge; base is the paper-preferred size |

No pretrained Akkadian LM exists to add (confirmed by La Rosa et al. 2026).

**ByT5 size: base only; scaling = future work.** ByT5 puts almost all parameters in
transformer layers (approx. encoder: small 0.22B / base 0.41B / large 0.86B / XL 2.6B, vs
~110–300M total for the other models, ~86–110M of them non-embedding for mDeBERTa/mmBERT),
so a large/XL main cell would confound tokenizer type with model size. Deep Past teams and
La Rosa et al. (MT: +7.3 pts 300M→580M, +1–2 at 1.2B) suggest size helps for translation;
whether it does for classification is left for a separate article (mention in Limitations /
Future work). Note even base is larger than the subword models — state it in the paper.

**Training protocol (decided; exact values to fix at implementation):**
- **Per-model learning-rate sweep, selected on VAL macro-F1** (val is reserved for this).
  Motivation: La Rosa et al. (MRL 2026) show a single shared recipe manufactured a 17–21
  pt byte-vs-subword gap that fell below 2 pts once each family's LR was tuned — our
  level × model comparisons are exactly this kind. Proposal: 3 values per model
  (subword/CANINE e.g. {1e-5, 2e-5, 5e-5}; ByT5 e.g. {1e-4, 3e-4, 1e-3}). *To fix:* sweep
  per (model, level) on one task and reuse, vs per cell.
- **Multiple seeds (≥3)**; report mean ± sd. Level differences in the baselines are a few
  points, i.e. seed-variance scale. *To fix:* all main-grid cells vs headline cells only,
  once per-run wall-clock is known from the smoke test.
- **Per-length-band test scores:** score every model's saved TEST predictions by
  real-token band (10–14 / 15–19 / 20–24 / 25+) — no extra training; continues §6b.
  Needs a `real_tokens` column in the frozen corpus (from the census) — add before the grid.
  (The §6b length-banded test set itself can't be reused: its texts are in the ≥10 TRAIN split.)
- **Runtime + energy logging per run** (wall-clock; GPU energy in Wh from `nvidia-smi`
  power sampling or similar), reported with the results — as the Deep Past survey
  recommends for humanities-facing systems.
- Cross-project (held-out project) evaluation stays **optional**.
- Implementation notes (resolved in §2b/§9.2): mmBERT runs under transformers 5;
  `max_len` is 512 subword / 2,048 CANINE / 2,048 ByT5, with long texts chunked so that
  ≤0.4% of units exceed any limit. ByT5-base fits in bf16 **without** gradient
  checkpointing (batch 2 × accumulation 8).

**Related work picked up in this review** (fresh lit pass for the paper):
- La Rosa, Choi & Siu (MRL 2026), *What Improves Akkadian Machine Translation, and What
  Only Seems To?* — controlled ByT5 vs mT5 on Old Assyrian; LR tuning dominates
  family/preprocessing comparisons; "no pretrained Akkadian LMs exist".
- Our Deep Past competition survey (under review; 2,674 teams, 254 coded) — ByT5
  dominance; provenance-aware corpora and publication-held-out evaluation (supports our
  cross-project split); normalization can erase legitimate editorial variation (our
  thesis, from the generation side); report hardware/runtime/energy. Masking proper nouns
  (our levels) means classifiers can't key on archive-specific names — say so in Methods.
- mmBERT: *A Modern Multilingual Encoder with Annealed Language Learning* (JHU CLSP,
  arXiv 2509.06888; ICML 2026) — check the author list when citing.
- "Enheduanna" — a Hugging Face model (`AlexSychovUN/enheduanna`) described as mBERT with
  an extended sign vocabulary doing restoration + period/genre/provenience attribution —
  i.e. our task. **Unverified** (page now requires login, no paper found); track down
  before submission, a reviewer may raise it.

### 9.2 Model env + implementation findings (2026-11-19)

**Two envs.** `oracc_models` (torch 2.11.0+cu128, **transformers 5.23.0**;
`requirements-models.txt`) runs mmBERT, CAMeLBERT, CANINE and ByT5.
`oracc_models_t4` (same torch, **transformers 4.57.6**; `requirements-models-t4.txt`)
runs **mDeBERTa only**. `train.py` refuses a model whose `transformers` requirement
(config) isn't met, and `run_grid.py` skips it with a message, so each model is run from
its own env. Disk: each env ≈5 GB; `conda env remove -n oracc_models_t4` deletes only
that env once mDeBERTa is done.

**mDeBERTa diverges under transformers 5.** In fp32, the forward pass is NaN after one
optimizer step. This also happens on CPU, without bf16, without vocab extension, at
every level and with plain AdamW. With torch held constant, the identical loop under
4.57.6 trains normally (loss 2.28 → 0.7–1.0 over 150 steps, twice). One-epoch smoke run
(period × unseg_unicode, unchunked): macro-F1 **.377** under v4, vs .07 (diverged)
under v5. Not reported upstream yet.

**transformers 5 API changes handled** (`train.py`/`modeling.py` work under both v4 and
v5):
- `warmup_ratio` was removed; `warmup_steps` takes a float as a ratio. Under v4 a float
  `warmup_steps` silently means ~0 warmup, hence the version switch in `_version_args`.
- Gradient checkpointing is now `activation_checkpointing`.
- Checkpoints are safetensors-only: the ByT5 wrapper's `state_dict` drops the tied
  embedding alias and makes strided tensors contiguous; `_keys_to_ignore_on_save` and
  `tie_weights` are needed for the best-model reload.

**Vocab extension fixed** (`modeling.maybe_extend_vocab`), from the tokenizer audit:
- A word is added if the tokenizer splits it into >1 piece **or maps it to UNK**. Before,
  CAMeLBERT's single-UNK cuneiform words were never added; with the fix, its unicode UNK
  rate is 68.6% → 0%.
- Words are added as **`AddedToken(single_word=True)`**. By default added tokens also
  matched *inside* longer words and mangled mDeBERTa's segmentation; with the fix,
  normalization tokens/word are 2.09 → 1.75.
- New rows are **mean-initialised**. mDeBERTa's embedding matrix has 251,000 rows but its
  tokenizer 250,102 entries, so new ids landed on untrained padding rows.

**Two length tables, two purposes.**
- `results/models/tokenizer_audit.csv` (rerun on the chunked corpus) measures the
  **native** tokenizers: the paper's tokenizer-coverage table. UNK on unicode: mDeBERTa
  40%, CAMeLBERT 62%. mmBERT has 0% UNK but fertility 3.85, so natively 32% of unicode
  chunks exceed 512.
- `data/dataset/chunked/cap_calibration.csv` measures the tokenizers **as trained**
  (vocab extension fitted on genre train). That is what the models actually truncate:
  ≤0.39% of chunks in every model × level.
- The unchunked native audit is not kept in the repo.

**mmBERT** (Gemma-2 tokenizer, no UNK) falls back to raw bytes only on cuneiform
(73% of unicode tokens natively; 0% after extension) and on `⸣` in transliteration
(6.3%). Its limit stays 512 like the other subword models; chunking (§2b) makes that
sufficient.

**ByT5 memory** (worst case: every sequence at full length, bf16, AdamW; RTX 4090 24 GB):

| max_len | batch | grad ckpt | peak | ms/sequence |
|---:|---:|---|---:|---:|
| 1,024 | 4 | on | 7.1 GiB | 74 |
| 1,024 | 4 | off | 15.8 GiB | 57 |
| 2,048 | 4 | on | 8.1 GiB | 184 |
| **2,048** | **2** | **off** | **17.2 GiB** | **153** |
| 2,048 | 4 | off | >24 GiB (spills) | 3,555 |

**Chosen: max_len 2,048, batch 2 × accumulation 8, no gradient checkpointing** (§2b).
Every model has effective batch 16, and none uses checkpointing. Checkpointing doesn't
change the computation (activations are recomputed with the same RNG state), only memory
and runtime/energy, so leaving it off keeps ByT5's reported cost comparable.

**Evaluation memory (fixed 2026-11-19).** The first chunked ByT5 smoke run evaluated at
the shared batch of 32. Training took 16 min, but evaluation filled the 24 GB card and
spilled into system RAM: 3 passes took ~58 min at ~100 W, for 74 min / 206 Wh in total.
Evaluation alone is cheap (probe at 2,048, no grad: 3.1 / 3.7 / 4.9 GiB at batch
4 / 8 / 16). The likely cause is eval allocating on top of the memory pool cached from
training.

Fixes:
- `eval_batch` per model in `config.py`: ByT5 uses 8.
- `train.py` releases the CUDA cache before each evaluation.

Neither changes predictions. ByT5 rerun (period × unseg_unicode, 1 epoch, seed 42):
- **1,102 s / 111 Wh**: 17 min of training + 40–48 s per eval pass, peak 18.4 GB.
- Scores: chunk acc .823 / macro-F1 .582; text .851 / .607.
- The first run, same seed, got .834 / .617 and .876 / .650. Same-seed runs differ
  through GPU nondeterminism, and one-epoch macro-F1 on period's tiny classes is
  volatile; the grid's seeds absorb this.

CANINE evaluates at 32: its probe peak is 17.7 GiB at 2,048, but its smoke run was
normal (237 s). Watch its first grid run.

**Windows caveat:** past 24 GiB the driver silently spills GPU memory into system RAM
(no OOM error) and runs 40–100× slower; an oversized batch looks like a hung run. NVIDIA
Control Panel → "CUDA – Sysmem Fallback Policy" → "Prefer No Sysmem Fallback" turns
that into a normal OOM.

### 9.3 Pre-grid audit + budget (2026-11-27)

Before committing the GPU for days, the data and tokenizers were audited (scripts kept
out of the repo; the checks are described here).

**Data (frozen + chunked).** Passed: unique ids; every frozen text has chunks; chunks
carry their parent's labels/splits/project; each chunk is a contiguous run of its
parent's words at all four levels; identical line counts across levels (word counts
differ in 22% of texts, known); every unit ≥10 real tokens; no non-target label inside a
split; every class in val and test. Found and fixed: cross-project **duplicate tablets
leaking across splits** (§2c) and mixed NFC/NFD (§2c). Odd characters are legitimate
editorial notation (`TA@v` = SAAo sign variant, `<PI>` editorial insertion, `$x$`, `[ ]`,
`⸢⸣`); the unicode level keeps a few unmapped sign names (`15` = Ištar, `aš@k`) in 150
texts. No P/Q/X numbers or other metadata in any level.

**Tokenizers (as trained, with vocab extension).** No lowercasing or accent stripping
anywhere (CAMeLBERT's BertNormalizer has `lowercase=False`, `strip_accents=None`).
mDeBERTa applies NFKC (`du₃` → `du3`), which merges no distinct word types in the corpus
except one (`GU₄{meš}`/`GU4{meš}`). Two fixes in `modeling.extend_tokenizer` (shared with
`calibrate_chunk_cap.py`, so the cap is measured on the trained tokenization):
- **`lstrip=True` on added words.** SentencePiece emitted a lone `▁` before every added
  word. mDeBERTa tokens/word: unicode 1.78 → 1.00, normalization 1.78 → 1.22,
  lemmatization 1.66 → 1.04, transliteration 2.34 → 1.81. No effect on mmBERT, whose
  normalizer turns spaces into `▁` before added-token matching and whose base tokenizer
  emits `▁` before unknown characters anyway (0.3–0.7 stray `▁`/word stays: a property of
  mmBERT's tokenizer, not of our code).
- **Unknown characters as tokens.** CAMeLBERT's WordPiece turns every word containing an
  out-of-vocab character (`ṣ`, `ē`, `ḫ`, subscript digits, `⸢⸣`) into one `[UNK]`, and the
  3,000-word cap left 5.3% UNK on transliteration. Characters that are UNK word-initially
  or word-internally are now added as plain tokens (a one-character word such as `ē` only
  as the plain token, else the whole-word version blocks it inside `nēpešu`). CAMeLBERT
  UNK: transliteration 5.3% → 0.39%, lemmatization 0.17% → 0.03%, normalization 0.85% →
  0.31%, unicode 0.02% → 0. Residual: HF's added-token matcher takes the longest match
  first, and when a whole-word token (`ṣāb`) fails its word-boundary check inside a
  longer word (`ṣābu`) it does not fall back to the shorter character token, so the word
  goes to WordPiece and becomes `[UNK]`. Fixing that needs a rebuilt WordPiece vocab; left
  as is.
- Cap 100 re-checked on the new corpus with the new tokenization: worst cell 0.35% of
  chunks over the limit (mmBERT unicode), all others ≤0.15%. Whole texts as trained
  would exceed 512 subword tokens in 4–16% of cases (mmBERT unicode 15.5%).

**Pipeline tests (no grid code had run past one epoch or one cell before).**
- **Multi-epoch path** (all five models, genre, highest LR, 4 epochs, patience 1, random
  2,000/400/400 subsample): checkpoint save per epoch, early stopping and best-model
  reload work. ByT5 (the custom `nn.Module` with its own `state_dict`) peaked at epoch 2
  (val macro-F1 .177 → .269 → .247), early-stopped, and the reloaded model reproduced
  .2693 exactly; the other four improved every epoch and their reloaded checkpoints
  (incl. resized embeddings) reproduced the best score exactly. (A first attempt used the
  first N rows: they are ordered by project, so one class only — inconclusive.)
- **`run_grid.py` dry run** with a fake trainer (no GPU): 44 runs per model, LR selected
  on genre VAL only and reused for provenance/period (no second sweep), 3 seeds per
  cell, a crashed run doesn't stop the grid and is redone on restart, a second restart
  runs nothing, mDeBERTa skipped in the transformers-5 env. Console LR display fixed
  (`0.000` → `2e-05`).
- **GPU memory across runs in one process** (as `run_grid` does): 5 consecutive runs
  (CAMeLBERT, ByT5): 17 MiB allocated after each, no growth.

**Chunked smoke runs, 1 epoch, period, seed 42, new corpus** (`results/models/smoke_chunked_v2/`;
mid LR of each sweep; test chunks, texts in brackets):

| model | level | acc | macro-F1 | wall-clock | GPU energy |
|---|---|---|---|---|---|
| mmBERT (+396) | unseg_unicode | 0.834 (0.865) | 0.691 (0.703) | 149 s | 15.4 Wh |
| CANINE | unseg_unicode | 0.792 (0.827) | 0.523 (0.562) | 132 s | 6.8 Wh |
| CAMeLBERT (+3,023) | transliteration | 0.807 (0.832) | 0.539 (0.560) | 73 s | 7.2 Wh |
| mDeBERTa (+397, lstrip) | unseg_unicode | 0.746 (0.759) | 0.446 (0.464) | 106 s | 9.4 Wh |
| ByT5 (old corpus, §11) | unseg_unicode | 0.823 (0.851) | 0.582 (0.607) | 1,102 s | 110.9 Wh |

mDeBERTa before the `lstrip` fix (old corpus): 272 s, macro-F1 0.400; the shorter
sequences cut its epoch time by 61%. CANINE is 2.4× faster than the whole-text
extrapolation assumed.

**Budget — option B chosen (2026-11-27):** `SWEEP_SCOPE = "per_level"` (LR swept on
genre per model × level, reused for provenance/period) + 3 seeds on every cell:
**220 runs** (44 per model). From the measured per-epoch wall-clock (sum over models
1,562 s/epoch; ByT5 is 71% of it): **~5.6 days at 7 epochs** (4.0 d at 5, 8.0 d at 10),
**~46 kWh** GPU energy at 7 epochs. To get the 100-run "sweep + 1 seed per cell" result
first (~2.5 days), run with `SEED_CELLS = []` (the seeds phase then only adds the seed-42
run of provenance/period at the chosen LR), then set it back to `None` and rerun: finished
runs are skipped.

### 9.4 Grid run log (2026-11-27 15:44 – 2026-12-03 09:29, DONE)

Detached runner `results/models/grid_runner.ps1`, one model after another (mmBERT,
CAMeLBERT, mDeBERTa, CANINE, ByT5); model start/end lines in
`results/models/logs/grid_status.log`, full output in `logs/<model>.log`. All results,
baselines included: **`results/RESULTS.md`** (`scripts/analysis/results_table.py`;
long format in `results/results_all.csv`).

**Finished 2026-12-03 09:29: 220 / 220 runs, no failures, no slow runs.** Total 5.7 days
wall-clock and 44.8 kWh of GPU energy.

| model | runs | wall-clock | GPU energy | mean epochs |
|---|---|---|---|---|
| mmBERT | 44 | 12.0 h (11-27 15:44 – 11-28 03:44) | 4.4 kWh | 9.1 |
| CAMeLBERT | 44 | 6.3 h | 2.1 kWh | 9.7 |
| mDeBERTa | 44 | 12.7 h | 3.9 kWh | 9.8 |
| CANINE | 44 | 17.0 h (incl. ~1.5 h lost to the spill below) | 3.1 kWh | 9.8 |
| ByT5 | 44 | 89.7 h (11-29 15:46 – 12-03 09:29; ~122 min/run) | 31.2 kWh | 9.7 |

ByT5 ran at 12–20 GB and ~350 W with no spill. Every ByT5 level selected 1e-4, the
smallest LR swept: 1e-3 was 20–35 points worse on VAL.

**Headline results** (test macro-F1 per chunk, 3-seed means; full tables in `RESULTS.md`):
- mmBERT and ByT5 are the top two. mmBERT is best on every provenance level and on period
  transliteration / lemmatization. ByT5 is best on genre transliteration / normalization /
  unseg_unicode and period normalization / unseg_unicode.
- Genre is best on normalization and worst on unseg_unicode in every model. Provenance is
  best on transliteration in every model except mDeBERTa (normalization). Period is best on
  transliteration or normalization, within ~.01 of each other (ByT5 .846 / .857, CANINE
  .835 / .838). Lemmatization is the weakest period level for every model except mmBERT.
- Every transformer beats NB / LR, except period unseg_unicode, where mmBERT (.788) and
  mDeBERTa (.759) fall below LR (.796).
- Per text (chunk probabilities averaged), mmBERT leads more cells (e.g. genre normalization
  and unseg_unicode).

**CANINE GPU-memory spill — FIXED 2026-11-29.** CANINE's first grid run was normal (24 min,
eval 7 s/epoch). The second started on top of the first's leftover GPU memory and spilled
past 24 GB into system RAM (Windows sysmem fallback, no error): eval 83–92 s/epoch,
training ~10× slower, epoch 3 after 81 min. `grid_progress.py`'s slow-run check only sees
finished runs, so it showed at the 00:31 check as full GPU memory (24.1 GB) at 112 W.
Fixes, neither affects scores:
- CANINE `eval_batch` 32 → 8 (`config.py`; eval at 32 peaks at 17.7 GiB, §9.2), as for ByT5.
- `run_grid._run` frees memory after every run (`gc.collect()` + `torch.cuda.empty_cache()`).

The runner was stopped, the partial checkpoint deleted and the runner relaunched (resumable;
133 finished runs kept). The run restarted 00:33. Afterwards: eval 5–6 s, 13 GB, ~22 min/run.

**Follow-up 1, started 2026-12-03 12:45: mDeBERTa provenance per-cell LR sweep** (decision 3
below). `run_grid.py --models mdeberta --tasks provenance --sweep-scope per_cell` (new
flag: overrides `SWEEP_SCOPE` for one invocation; existing runs with the same tag are
reused). That means 8 new sweep runs at seed 42, then seeds 43/44 wherever the
provenance-selected LR differs from the genre one. Runner `results/models/followup_runner.ps1`;
status `logs/followup_status.log`, output `logs/mdeberta_prov_sweep.log`.
`RESULTS.md` and the paper tables still use the per_level selection.

*Result (done 2026-12-03 15:39, exit 0).* Seed-42 VAL macro-F1 at 1e-5 / 2e-5 / 5e-5 on
provenance: transliteration .374 / **.447** / .447 (2e-5 by .0004), lemmatization .294 / .322 /
**.331**, normalization .383 / **.445** / .397, unseg_unicode .310 / .335 / **.345**. So the
provenance sweep picks the genre LR on 3 of 4 levels and a lower one only for
transliteration (5e-5 → 2e-5). There the seeds become stable: test macro-F1 per text
**.431 ± .009** (s42 .421, s43 .437, s44 .435; per chunk .437 ± .009) vs .384 ± .104 at 5e-5,
and seed 43, which stalled at VAL .26 at 5e-5, trains normally (.437). mDeBERTa is still the
weakest encoder on provenance transliteration. Unicode keeps 5e-5 because seed 42 trains
normally there (test .354 per text), so a one-seed sweep cannot see that seeds 43/44 fail at
that rate (.171 / .170). Lesson for the paper: the LR selected on one task does not
necessarily carry over to another task (same model, same input), and a one-seed sweep does
not detect an LR at which some seeds are unstable. Reported in the paper's results text
(2026-12-09); the main tables keep the per_level selection.

**Paper results** (2026-12-03): `results_table.py` also writes `results/results_tables.tex`
(main table per text, per chunk, accuracy). `results_figure.py` draws the accuracy/F1
figure into `docs/figures/`. Both are pasted into `ACL_article.tex` §Results
(`sec:res-clf`) and §Additional results.

**To decide after the grid** (seen while it ran; nothing changed in the grid):
1. *10-epoch cap.* Most runs use all 10 epochs (mean 9.1–9.9 per model), so VAL macro-F1 is
   often still rising at the end. Every level gets the same budget, so within-model level
   comparisons stay fair; absolute scores are probably a little low.
2. *Selected LR at the top of the sweep* (marked † in `RESULTS.md`). Clearest cases, where
   VAL rises steadily with LR: CAMeLBERT unseg_unicode (.705 → .719 → .747), mDeBERTa
   transliteration / lemmatization / unseg_unicode, CANINE normalization (.799 → .809 →
   .840). Option: add 1e-4 for those cells.
3. *mDeBERTa provenance: the LR chosen on genre does not transfer* (the cost of
   `per_level`). unseg_unicode at 5e-5: seed 43 diverged (val .145 at epoch 2, loss back up
   1.43 → 2.15, val .04, early stop at epoch 5; test .176); seed 44 stuck (val .07–.17 for
   10 epochs). Transliteration seed 43 stayed at val ≈ .11 for 3 epochs, then climbed to .26
   (others .44). No NaN, no errors. Its period cells train normally. Option: a per-cell
   sweep for mDeBERTa provenance (4 levels × 3 LRs + seeds, ~18 runs, ~6 h), maybe with a
   longer cap; report as such in the paper.

### 9.5 Epoch-budget experiment (2026-12-04 – 2026-12-09, DONE; not in the paper)

**Question.** Many runs were still improving at epoch 10. How much do the non-ByT5
transformers gain from a longer budget, relative to NB/LR and to ByT5 at 10 epochs (on
score and on energy)? And does the best LR change with the budget (lower LRs should
become viable)? ByT5 is left out (≈700 Wh/run at 10 epochs; not clearly better).

**Evidence from the 10-epoch grid** (VAL curves parsed from the grid logs, 180 final runs):
share of runs whose best VAL epoch was the last one: mDeBERTa 56%, ByT5 44%, CAMeLBERT
33%, CANINE 31%, mmBERT 17%; median VAL gain epoch 8 → 10: mDeBERTa +.021, the rest ≤ .008.
By task, provenance peaks at epoch 10 most often (42–58%, except mmBERT 8%). Caveat: the LR
decays linearly to 0 at the cap, so a late peak is partly annealing; a longer cap stretches
the whole schedule (and the 6% warmup), so these are new runs, not continuations.

**Design (user decision 2026-12-04).**
1. *Pilot*: provenance, seed 42, cap 30 epochs, patience 5 (3 is too short for noisy
   28-class macro-F1), 4 models × 4 levels = 16 runs, at the 10-epoch grid's LRs; mDeBERTa at
   its per-cell provenance LRs (2026-12-03 follow-up: 2e-5 / 5e-5 / 2e-5 / 5e-5).
   `results/models/e30_pilot_runner.ps1` → `results/models/e30_p5/`; ≤ 12 h if nothing
   stops early. Purpose: pick the cap (20 vs 30) from the best-epoch distribution.
2. *Full run*: re-sweep the LRs at the new budget (same per_level protocol), then seeds;
   compare the selected LRs with the 10-epoch ones (a result in itself), and the scores
   with the 10-epoch grid, NB/LR and ByT5 at 10 epochs.

**Code.** `run_grid.py --epochs N --patience P` keeps all outputs in
`results/models/e<N>_p<P>/` (runs, CSVs, checkpoints); `--fixed-lrs CSV [--seeds …]` trains
given cells at given LRs without a sweep. `train.py` now also records `best_epoch`,
`val_curve` (VAL macro-F1 per epoch) and `early_stop_patience` in every run JSON.

**Pilot result (2026-12-04 11:05 – 19:59, 16/16 runs, 8.9 h, 2.5 kWh, no failures).** Test
macro-F1 per text, seed 42, 30 epochs vs the 10-epoch run at the same LR:

| model | translit. | lemma. | normal. | unicode | mean Δ (text) | best epochs |
|---|---|---|---|---|---|---|
| mmBERT | .621 (−.013) | .526 (+.002) | .584 (+.008) | .525 (−.039) | −.010 | 8, 10, 11, 18 |
| CAMeLBERT | .565 (+.063) | .503 (+.024) | .551 (+.070) | .429 (+.006) | +.041 | 10, 14, 17, 26 |
| CANINE | .571 (+.061) | .509 (+.109) | .527 (+.038) | .459 (+.041) | +.062 | 20, 20, 22, 23 |
| mDeBERTa | .550 (+.129) | .462 (+.134) | .517 (+.040) | .437 (+.083) | +.097 | 16, 19, 21, 26 |

- 10 epochs was the bottleneck for CAMeLBERT, CANINE and mDeBERTa, not for mmBERT (converged by
  epoch 8–11; its differences are seed noise). Much of mDeBERTa's provenance failure was
  under-training (unicode at 5e-5: .354 → .437 for seed 42; seed stability still untested).
- Best epochs: median 18.5; 5/16 after epoch 20, 2 runs used all 30. VAL still rose .04–.06
  after epoch 20 in CANINE normalization and mDeBERTa transliteration / normalization.
- Single seed: indicative only. At 30 epochs CAMeLBERT / CANINE / mDeBERTa transliteration
  (.55–.57) reach ByT5's 10-epoch mean (.552) at 60–330 Wh/run vs ≈700 Wh.

**Decided 2026-12-04 (user):** full re-sweep at **30 epochs, patience 5**, LR range widened
**downward** by 5e-6 for all four models (`--extra-lrs 5e-6`, stored in
`results/models/e30_p5/budget.json`; the 10-epoch grid's LR lists are unchanged). Same
per_level protocol (sweep on genre, seed 42; then the other tasks and seeds 43/44): 64 sweep +
128 seed runs = 192, minus pilot runs whose LR is reselected; ~4 days, ~30 kWh.
Runner `results/models/e30_runner.ps1`, status `logs/e30_full_status.log`.

**The 10-epoch results are kept as they are**, for the paper if we go back to them:
`results/models/runs/` and its CSVs are never written by a budget run (all budget outputs go to
`e30_p5/`), and a read-only copy of runs, logs and CSVs (plus the pilot) is in
`results/models/archive/grid_e10_p3_2026-12-04.zip`.

*Bug fixed:* a `--sweep-scope` override (the 2026-12-03 per-cell follow-up) also changed the
scope used in `write_summary`, so `summary.csv` / `selected_lr.csv` held only the 4 mDeBERTa
provenance cells. Summaries now always use config's scope; both files were rebuilt (60 cells,
identical to `results_all.csv`). `results_all.csv`, `RESULTS.md` and the paper were never affected.

**Full re-sweep: DONE (2026-12-04 23:54 – 2026-12-09 07:32).** 204 runs in `e30_p5/` (the
192-run protocol, plus pilot runs at LRs that were not reselected), no failed runs, 112
GPU-hours, **32.2 kWh** (CAMeLBERT 4.8, CANINE 7.5, mmBERT 9.1, mDeBERTa 10.8). The same four
models took 14.5 kWh in the 10-epoch grid (2.2×); ByT5 alone took 31.2 kWh there.

*Second bug and restart.* The first pass stopped CAMeLBERT (01:18), mmBERT (01:50) and
mDeBERTa (03:13) on 2026-12-05 with an IndexError in `run_grid.summarize()`: a cell had a
selected LR but runs only at other LRs (pilot provenance runs at the 10-epoch LRs). Fixed
(`if at.empty: continue`); no runs were lost. CANINE ran on the fixed code;
`results/models/e30_restart_watcher.ps1` started a second, resumable pass when the first
ended (2026-12-06 13:36), which did the other three models. Status log:
`logs/e30_full_status.log` (the first pass's own "E30 DONE" is not the end; the second's is,
2026-12-09 07:32).

*Selected LRs (genre VAL, seed 42), 10 → 30 epochs.* Down in 6 of 16 cells, up in 5, same in
5; the new 5e-6 won once (mDeBERTa normalization) and was usually the worst rate. Most
changes are VAL near-ties of .001–.01 on one seed, so the choice is close to noise (e.g.
mmBERT genre normalization: 1e-5 beat 3e-5 by .001 on VAL, but scored .781 vs .812 on test).
A longer budget does **not** make lower LRs win.

| model | translit. | lemma. | normal. | unicode |
|---|---|---|---|---|
| CAMeLBERT | 2e-5 → 1e-5 | 5e-5 → 2e-5 | 2e-5 → 5e-5 | 5e-5 = |
| CANINE | 5e-5 → 1e-5 | 2e-5 → 5e-5 | 5e-5 = | 2e-5 = |
| mmBERT | 1e-5 → 5e-5 | 1e-5 → 5e-5 | 3e-5 → 1e-5 | 3e-5 → 5e-5 |
| mDeBERTa | 5e-5 = | 5e-5 = | 2e-5 → 5e-6 | 5e-5 → 2e-5 |

*Mean change, 30 − 10 epochs, test macro-F1 per text (per chunk), over the four levels:*

| model | genre | period | provenance | median best epoch (genre / period / prov.) |
|---|---|---|---|---|
| mDeBERTa | +.028 (+.016) | +.011 (+.010) | **+.094 (+.093)** | 18 / 14 / 23 |
| CANINE | −.015 (−.007) | −.014 (−.010) | **+.065 (+.057)** | 14 / 11.5 / 23 |
| CAMeLBERT | −.011 (−.010) | −.007 (−.012) | +.023 (+.020) | 12 / 13 / 23 |
| mmBERT | −.006 (−.006) | −.010 (−.005) | −.004 (−.004) | 12 / 6 / 10.5 |

*Per cell, test macro-F1 per text at 30 epochs (change vs 10 epochs), with ByT5 and LR at 10
epochs.* Per-chunk scores and all other metrics: `results/models/e30_p5/summary.csv`.

| task | level | mmBERT | CAMeLBERT | mDeBERTa | CANINE | ByT5@10 | LR@10 |
|---|---|---|---|---|---|---|---|
| genre | transliteration | .816 (+.010) | .755 (−.021) | .790 (+.011) | .762 (−.040) | .836 | .642 |
| genre | lemmatization | .808 (−.021) | .756 (−.016) | .793 (+.032) | .756 (−.024) | .778 | .660 |
| genre | normalization | .850 (−.001) | .804 (−.012) | .816 (+.004) | .810 (−.002) | .846 | .639 |
| genre | unseg_unicode | .762 (−.012) | .726 (+.004) | .737 (+.065) | .708 (+.006) | .748 | .677 |
| provenance | transliteration | .600 (−.010) | .566 (+.047) | .515 (+.131) | .549 (+.051) | .552 | .382 |
| provenance | lemmatization | .533 (+.012) | .490 (+.011) | .478 (+.084) | .487 (+.069) | .521 | .418 |
| provenance | normalization | .570 (−.008) | .519 (+.014) | .452 (−.005) | .542 (+.064) | .535 | .426 |
| provenance | unseg_unicode | .515 (−.009) | .456 (+.019) | .396 (+.164) | .510 (+.077) | .517 | .430 |
| period | transliteration | .867 (−.024) | .857 (+.009) | .825 (−.014) | .827 (−.037) | .871 | .830 |
| period | lemmatization | .834 (−.022) | .829 (−.007) | .796 (+.042) | .828 (+.014) | .849 | .803 |
| period | normalization | .860 (−.012) | .835 (−.010) | .836 (−.012) | .837 (−.020) | .880 | .847 |
| period | unseg_unicode | .848 (+.019) | .824 (−.020) | .829 (+.028) | .826 (−.010) | .848 | .838 |

*What we learned.*
- A longer budget helps only models that were still learning at epoch 10: mDeBERTa on all
  three tasks, and CANINE and CAMeLBERT on provenance (28 classes, slowest to learn). mmBERT
  has converged by epoch ~11 and gains nothing. Genre and period mostly peak by epochs 5–15,
  and the stretched LR schedule costs them about .01.
- The ranking does not change: mmBERT is still the best of the four in every cell, and the
  best of the four at 30 epochs beats the best at 10 epochs in only 3 of 12 cells per text
  (genre transliteration, period unicode, provenance lemmatization). ByT5 still leads where
  it led (genre normalization / transliteration, period normalization); NB/LR comparisons are
  unchanged.
- mDeBERTa was under-trained at 10 epochs, not only badly tuned: provenance unicode .232 →
  .396, transliteration .384 → .515 (same 5e-5), with most runs peaking at epochs 19–28 (30
  may still be short). Its weakness in the 10-epoch tables is partly a budget effect.
- The LR selected on genre does not necessarily carry over to other tasks: mDeBERTa
  normalization picked 5e-6 on genre (by .005 VAL); on provenance that rate is far too slow
  (.452 vs .457 at 10 epochs, best epochs 20–30), while its other provenance cells gained
  .08–.16. Same lesson as the 10-epoch per-cell sweep (§9.4, Follow-up 1).
- Seed variance (sd up to .03–.04) is as large as most 30-vs-10 differences; single-seed
  observations during the run were repeatedly overturned by the other seeds.

**Decided 2026-12-09 (user):** the **10-epoch grid stays the paper's headline**; the 30-epoch
re-sweep is left out of the article for now, but kept in the repo (this section;
`results/models/e30_p5/{runs,summary,selected_lr,pilot_lrs}.csv` and `budget.json` are
git-tracked; the per-run JSONs and prediction files, 49 MB, stay local in
`results/models/e30_p5/runs/`). The paper does report the 10-epoch per-task LR check for
mDeBERTa on provenance and the conclusion that a learning rate does not necessarily carry
over between tasks (§Results, "Instability of mDeBERTa on provenience").

---

## 10. Information analyses (2026-11-19) — paper §3.1.1–3.1.2

Scripts: `scripts/analysis/level_information.py`, `scripts/analysis/project_overlap.py`
(CPU, ~15 min; outputs in `results/information/`, git-tracked). Frozen (unchunked)
corpus; numbers below rerun 2026-11-27 on the current corpus (16,316 texts). Plug-in entropies in bits; label quantities compared with 20 permutations
(labels shuffled across texts; for I(P;W|Y), projects shuffled within classes) and
reported as **excess** = observed − permutation mean (permutation sd ≤ 0.02 bits).

**Alignment.** The levels align word by word within lines: 97.7% of lines (97.1% of
words); the rest are mostly inline `{{ }}` glosses in transliteration. Positions where
any level is a tag (X / UNK / mask) are excluded: 1.04M of 2.07M aligned positions,
leaving 1.04M real word positions.

**Level vs level** (`level_pairs.csv`; H(B|A) = what B says that A doesn't determine):
- H(uni|tr) = 0.02 (unicode is derived from transliteration), but **H(tr|uni) = 1.03**:
  the editor's choice among a sign's readings, about 1 bit per word.
- **H(norm|tr) = 0.54** (the reconstruction), H(tr|norm) = 1.66 (spelling variation
  that normalization removes).
- H(lem|norm) = 0.05: the lemma is almost determined by the normalization.

**Label information** (`label_information.csv`, excess bits per token; genre / period /
provenance):
```
I(Y;tr)        1.120  0.727  0.773      I(Y;norm|tr)   0.110  0.114  0.112
I(Y;lem)       0.923  0.518  0.565      I(Y;tr|norm)   0.042  0.075  0.079
I(Y;norm)      1.188  0.766  0.806      I(Y;tr|uni)    0.021 -0.009  0.007
I(Y;uni)       1.105  0.739  0.773      I(Y;norm|uni)  0.186  0.168  0.167
                                        I(Y;norm|lem)  0.278  0.260  0.251
```
- Normalization carries the most label information per token; lemmatization the least.
- **Normalization adds ~0.11 bits beyond transliteration in every task**: label
  information introduced by the editor's reconstruction (RQ1).
- Transliteration adds ~0 beyond unicode: sign-reading choices don't carry label signal.
- Transliteration adds 0.075–0.079 beyond normalization for period/provenance (0.04 for
  genre): spelling variation, erased by normalization, marks time and place.

**Class–project dependence** (`project_label_dependence.csv`, `project_label_by_class.csv`):
I(P;Y)/H(Y) with sub-projects = **0.76 genre, 0.85 provenance, 0.87 period** (umbrellas:
0.51 / 0.66 / 0.83). Provenance: 6 of 28 cities come from a single project and 11 have
≥ 90% of their texts from one project (Ugarit 98.8% `aemw-ugarit`); period: Parthian is
single-project (`adsd-adart3`); genre: no class has ≥ 90% from one project.

**Project identification** (`project_probe.csv`; LR, 77 projects with ≥ 20 texts, genre
split, majority 0.194): accuracy / macro-F1 translit .684/.457, lemma .682/.459,
norm .703/.486, **unicode .715/.508**. Within classes (`project_probe_within_class.csv`,
pooled): genre .70–.73 vs majority .30; period .69–.70 vs .39; provenance .73–.75 vs .38;
normalization and unicode top in every task (normalization first for genre and period,
unicode for provenance; on the pre-dedup corpus unicode led everywhere). So the editorial unit is highly
identifiable from every level, even among texts with the same label.

**I(P;W|Y)** (`project_information.csv`, excess bits per token; genre / provenance /
period): translit .62 / .80 / .80; lemma .51 / .70 / .75; **norm .68 / .86 / .89**;
unicode .65 / .81 / .84. Per token, normalization carries the most project information
beyond the label (≈22–29% of H(P|Y)); the text-level probe favours unicode n-grams.

---

## 11. Paper draft + session notes (2026-11-19)

**Files.** `docs/ACL_article.tex` (ACL LuaLaTeX template, review mode) and `docs/NLP.bib`
are **gitignored**: they live locally and on Overleaf only (back them up there).
Figures in `docs/figures/` are tracked:
- `word_levels.pdf/.png` (Table 1: one phrase at the four levels, shown unmasked;
  real line from `riao-ria2_Q005841`, Middle Assyrian royal inscription from Assur,
  "king of the land of Assur, king of the four quarters"). Made by
  `scripts/analysis/word_levels_figure.py --cuneiform-font <Assurbanipal.ttf>`. The
  Assurbanipal font (Sylvie Vanséveren, Hethitologie Portal) is in the user's
  Downloads folder, not in the repo; its terms ask for credit (in the caption).
- `chunking_class_shift.pdf` (appendix figure; `scripts/analysis/chunking_figure.py`).
For Overleaf: compiler LuaLaTeX; upload the `.tex`, `NLP.bib`, `figures/`, ACL style.

**Writing conventions (user preferences).** One line per paragraph in the `.tex` (no
hard wraps). Superseded text is commented out, not deleted (the 2023 introduction and
the first abstract are kept as comments). The paper is framed for a general ACL /
low-resource-NLP audience, not Assyriologists (introduction rewritten on that basis).

**Structure.** 1 Introduction (annotation layers as input-side annotation artifacts;
Akkadian as a controlled testbed; RQ1 information added by a layer, RQ2 language vs
annotators, RQ3 tokenization × representation). 2 Related work (2023 paragraphs nearly
verbatim + newer work + model-choice paragraph). 3 Materials and Methods: 3.1 ORACC,
oracc-parser, word levels, corpus, labels, with 3.1.1 information among word levels
and 3.1.2 class–project overlap; 3.2 experimental setup (splits, chunking, models,
vocabulary extension, baselines, LR sweep + seeds, chunk/text scoring, length bands,
energy). 4 Results: 4.1–4.2 information analyses written (Table 3 = label information
as bits and % of H(Y)); grid results to come. 5 Discussion: one draft paragraph
("Editorial fingerprints are not only in the interpretive layers"). 6 Conclusion,
Limitations (notes only). Appendices: corpus details, threshold sensitivity, chunking,
tokenizer statistics (TODO table), hyperparameters/environment.

**Citations.** 21 entries added to `NLP.bib`, each checked against the ACL Anthology,
arXiv, or the publisher (La Rosa et al. MRL 2026, mmBERT, ModernBERT, DeBERTaV3,
CANINE, ByT5, EvaCun 2025, ByT5 lemmatization ALP 2025, CuneiML, Kapon et al. 2024,
LogogramNLP, Gururangan 2018, Geva 2019, Rust 2021, Wang 2020, Strubell 2019,
Dodge 2020, Cover & Thomas, ORACC). Anonymized for review: `Anonymous2026parser`
(real citation in a comment in the bib) and `Anonymous2026survey` (the Deep Past
survey, cited only as under review; its content must not be quoted). No text-based
genre/period/provenience classification of cuneiform was found in 2024–2026; image-based
work exists (CuneiML, Kapon et al.).

**Interpreting bits** (written into §3.1.1): report label information also as a share
of H(Y); 2^H = effective number of classes (genre H(Y) = 2.91 bits ≈ 7.5 classes; one
normalized word (1.19 bits) → 3.3). Normalization's extra 0.11 bits/word = 3.6–4.7% of
H(Y), ≈ 7–8% fewer remaining classes per word; per-word, not additive over a text.
(Numbers updated to the 2026-11-27 corpus; the draft `.tex` still has 2.92 / 7.6 / 1.20 /
3.5–4.7%.)

**mDeBERTa chunked smoke crash.** `CUDA error: unspecified launch failure` at step
1,074/1,476 (loss 2.08 → 0.86, healthy until then). Cause: two `make_sign_crops.py`
jobs from the SynthCuneiform3D project started Blender GPU renders at 14:52, the
minute the run died. Not a code bug. Rerun when the GPU is free:
`python scripts/models/train.py --model mdeberta --task period --level unseg_unicode
--lr 2e-5 --epochs 1 --out-dir results/models/smoke_chunked` in `oracc_models_t4`.
**Rerun 2026-11-27, GPU idle: completed** (1,476/1,476 steps). Chunked smoke results on
the PRE-dedup corpus with the old tokenization (superseded by §9.3), period /
unseg_unicode, 1 epoch, seed 42 (test chunks; test texts in brackets):

| model | LR | acc | macro-F1 | wall-clock | GPU energy |
|---|---|---|---|---|---|
| mDeBERTa (+416 vocab) | 2e-5 | 0.705 (0.719) | 0.400 (0.416) | 272 s | 23.8 Wh |
| ByT5-base | 3e-4 | 0.823 (0.851) | 0.582 (0.607) | 1,102 s | 110.9 Wh |
| LR baseline (chunked, same corpus) | – | 0.885 (0.907) | 0.771 (0.796) | – | – |

Smoke runs only check that the pipeline works (one epoch, no LR sweep), so these are not
results. One epoch of mDeBERTa at 2e-5 is clearly undertrained on unicode, where most
signs are newly added embeddings. ByT5 costs ~4× the time and ~4.6× the energy per epoch.

**Commits this session (master).** `184ff10` ByT5 eval-memory fix (pushed); `5e6a07b`
information analyses, figure script, figures and these notes.

---

## 12. Colleague review follow-up, label audit, relabel (2026-12-13)

A colleague read the draft and the 2023 class paper and suggested what to emphasize.
Taken: reframe abstract/discussion around three findings (layers add label information;
the editorial unit explains information and errors; information present is not usable),
a held-out-project test, test-sampling uncertainty, granularity-matched baselines,
post-extension tokenizer statistics, a pretraining-contamination check, and new citations
(each paper read in full first). Not taken: an UNK ablation (its premise was wrong: UNK in
transliteration/Unicode marks words with no signs, 0.8% / 0.3% of tokens; only lemma/norm
use UNK for unlemmatized words), sign-embedding initialization (future work).

**New analyses (all on the grid of §9.4, i.e. BEFORE the relabel below):**
- Held-out projects (`scripts/analysis/heldout_projects.py`, `scripts/models/heldout_projects_mmbert.py`):
  5-fold random vs project-grouped CV, classes with >= 2 projects of >= 5 texts.
  NB/LR macro-F1 drop 20-27 (genre), 32-40 (provenience, to 0.13-0.15), 29-41 (period);
  umbrella grouping lower still. mmBERT genre: 0.823 -> 0.49. Drop grows with the share
  of a class's largest project (r = 0.55) but classes spread over many projects still lose 15-27.
- Paired bootstrap over test texts (`scripts/analysis/bootstrap_ci.py`): 95% CI ~9 points
  wide, ~3x the seed range. Unicode loss significant for 4/5 encoders on genre and
  provenience, 1/5 on period; normalization > transliteration on genre significant only for
  mmBERT, CAMeLBERT; mmBERT vs ByT5 significant in 2/12 rows (both mmBERT).
- Granularity baselines (`scripts/analysis/baseline_granularity.py`): transliteration split
  into signs scores within 4 points of Unicode; the baselines' "Unicode gain" was word vs
  sign n-grams.
- Tokenizers after extension (`scripts/models/tokenizer_audit_extended.py`; mDeBERTa under
  transformers 4.57.6): UNK ~0; Unicode tokens that are mean-initialized added tokens:
  mDeBERTa 71%, CAMeLBERT 82%, mmBERT 41%.
- 30-epoch appendix tables (`scripts/analysis/e30_table.py`).
- Pretraining data (`scripts/analysis/cc_contamination.py`): FineWeb2 has no Akkadian/Sumerian
  subset (GlotLID v3 had no label); ORACC/CDLI edition pages (transliteration + translation
  + catalogue block with genre/period/provenience) are in Common Crawl (e.g. 182 corpus texts
  in CC-MAIN-2022-21). Full count PAUSED at 292 of ~500 index queries (index server
  rate-limiting); resumable. Then: crawled vs not-crawled comparison (user's choice).

**Hard-text review (user, 2026-12-13)** -> `data/label_review/hard_texts_review.csv` (with a
CDLI cross-check, `scripts/labels/hard_text_review.py`) and `hard_texts_review_notes.json`;
analysis `scripts/labels/apply_review.py`. Genre: 39 of 71 hard texts mislabeled (32
catalogue, 6 our genre map, 1 our VS 3 publication rule); for 36 the models' prediction is
right; 23 in balt (Legal/Administrative in both directions: the boundary follows the
volume). Texts in legal form about temple business count as Legal (user). Period: 27 of 62
hard texts confuse Neo-Babylonian/Achaemenid/Hellenistic; 29 of the other 35 are canonical
texts. Provenience: 132 of 161 within one region; 21 of the other 29 canonical. Corrected
TEST labels only (appendix): genre macro-F1 +1.4 on average. Decided (user): the paper's
scores keep train and test consistent, so corrections appear only in the appendix.
CDLI disagreement is a weak filter (6/15 differing were errors; 28/42 agreeing were too).
X001066 = ORACC's newer P545392 (Yavuz Tatis 1439); not a duplicate in our snapshot.

**Label audit and fixes** (`scripts/labels/provenance_audit.py`: Pleiades ids, coordinates,
CDLI samples; `scripts/labels/provenance_audit_cdli.py`: all 746 CDLI proveniences):
- one site, two names: Tell Billa = Šibaniba (both classes), Cutha = Kutha (1 text in
  Other), Tell Fakhariyah = Tell Fekheriye (both in Other) -> `PROVENANCE_SAME_SITE`;
- urap excavation units ('TK1 Room ...', 85 texts) were mapped to Ur but are from Tell
  Khaiber, a separate site -> own class; Ur keeps 21 texts;
- no other city outside the classes matches a class, and no group of small cities reaches 20;
- Byblos (Amarna letters, place of writing) kept: provenience = place of origin (user);
- genre map: 'Delivery note', 'Work contract' (3 spellings), 'Collection of loans' ->
  Administrative (`data/label_maps/genre_mapping.csv`, dated comments).
Applied with `scripts/corpus/relabel_frozen.py` (recomputes all labels from the catalogue,
writes only if every difference is expected): 45 genre and 110 provenience labels changed;
28 provenience classes. Provenience re-split with `scripts/corpus/resplit_provenance.py`
(same procedure as make_splits.py, seed 42; 2,033 texts moved; Ur 17/2/2, Tell Khaiber
68/9/8). Genre and period splits unchanged. Previous files:
`data/dataset/archive_labels_2026-12-12/` (local). The paper does not discuss these fixes.

**Plan (approved 2026-12-13):** archive the genre and provenience runs of §9.4; retrain
genre + provenience (5 models x 4 levels x 3 seeds = 120 runs) at the §9.4 learning rates
(selected on genre with the old labels; 45 genre labels changed, no re-sweep), smaller
encoders first (~25 h), ByT5 last (~46 h). Then CPU reruns of every analysis, figure and
table, and the paper numbers. Optional, ASK BEFORE RUNNING: mmBERT held-out genre on the new
labels (~5 h), mDeBERTa provenience learning-rate check (~3.5 h). Not rerun: the 30-epoch
appendix (state it used the earlier labels).

### 12.1 Retrain done; reruns on the new labels (2026-12-14 to 12-16)

**Decisions (user, 2026-12-14):** baselines are character n-grams only (char_wb 2-5 on the
Latin levels, sign 1-3-grams on Unicode; word results archived in
`results/baselines/archive_word_2026-12-14/`); the held-out-project test is dropped from the
paper (unfair: classes concentrated in one project, and the other tasks' labels shift between
projects); Common Crawl coverage left at 97% (480/495 index queries; 15 failed repeatedly on
server errors) and noted in the appendix.

**Retrain** (`results/models/relabel_runner.ps1`): 120 genre + provenance runs at the frozen
LRs (`fixed_lrs.csv`), 2026-12-13 15:54 to 12-16 18:20, no failures. Protocol cost as
reported (180 main runs + the 40 archived genre sweep runs at other LRs): 220 runs, 5.8 days,
45.2 kWh (ByT5 31.6). Best per text: genre mmBERT normalization .851; provenience mmBERT
normalization .617. Changes worth knowing: mmBERT now scores higher on Unicode than on the
transliteration on genre (.810 vs .802), so the Unicode loss is 14 of 15 encoder-task pairs;
mDeBERTa provenience Unicode .242 (all three seeds low, unlike the old labels where one seed
trained normally); on provenience the transliteration/normalization ordering is mixed
(only CANINE significantly prefers the transliteration); ByT5 leads mmBERT in 4/12 rows, none
significantly.

**CPU reruns (all on the new labels):** results_table (char baselines), perclass_text,
bootstrap_ci, score_length_bands, extra_results, error_analysis, confusion_figure,
level_information, project_overlap (probes were rerun on 12-14), all figures,
native tokenizer audit (3 cells change by 1 token), chunk stats (`chunking_by_label.csv` was
stale; recomputed by rerunning chunk_corpus.py to a scratch dir and checking the parquet is
identical), hard_text_review (now keeps existing review notes) + apply_review (unreviewed
texts no longer crash it; Tell Khaiber counted as Babylonia), new
`scripts/analysis/contamination_scores.py` (crawled vs uncrawled, class-standardized accuracy,
encoder gap minus LR gap with paired bootstrap: no encoder exceeds LR significantly).
`lr_figure.py` and `e30_table.py` now read the archived old-label runs / results_all
(`results/models/archive/grid_e10_p3_labels_2026-12-12/`), because the genre sweep and the
30-epoch re-sweep ran on the old labels. Threshold sensitivity rerun with char baselines
(word results archived in `results/sensitivity/archive_word_2026-12-14/`).

**Hard texts on the new predictions:** genre 62 (56 reviewed by the user; 6 new, listed in
`data/label_review/hard_texts_review.csv` with a blank verdict), provenience 158 (99 new: the
test split changed), period 59. Corrected-label genre macro-F1 +1.2 on average.

**mDeBERTa provenience LR check on the new labels** (`results/models/followup2_runner.ps1`,
`scripts/models/percell_select.py`): per-cell sweep on provenience, then seeds 43/44 where the
selected LR differs. Started 2026-12-16 19:42. Main tables keep the genre-selected LRs.
Finished 23:03 (12 runs, 3.4 h).
Selected on provenience: lemmatization 5e-5 and normalization 2e-5 (= genre); transliteration and
Unicode 2e-5 (genre 5e-5). Text macro-F1 (3 seeds): Unicode .242 ±.044 at 5e-5 → .338 ±.032 at
2e-5 (still weakest; CAMeLBERT .462); transliteration .459 ±.013 → .445 ±.035 (no gain). On the
new labels no seed diverges at the genre LR (old labels: SD up to .10, one Unicode seed diverged);
one Unicode seed stays < .14 val for 7 epochs. So the paper's largest Unicode loss (22 points,
mDeBERTa provenience) is partly the LR: 12 points at the provenience-selected rate. Paper: the
appendix paragraph was rewritten, and a pointer was added to the Unicode paragraph in the results.
Abstract/contribution "up to 22 points" left as is (protocol number). `summary.csv` all-run
cost columns now include these runs; the paper's cost (220 runs) does not.
