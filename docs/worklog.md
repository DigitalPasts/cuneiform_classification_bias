# Worklog — Cuneiform Editorial-Bias Study (EACL 2027)

> **Purpose.** Current-state record of the study: goal, decisions + rationale,
> environment, data, and where work stands. With
> [`fable_suggestions_130726.md`](fable_suggestions_130726.md) (the strategic plan)
> this is the **two-file briefing** a fresh session needs. Also collects the
> numbers for the paper's Methods / Dataset sections. Kept pruned to what's
> current — superseded decisions are removed, not archived.

Last updated: **2026-11-19** (Session 7: model envs, tokenizer audit, smoke tests,
chunking of long texts, chunked baselines, eval-memory fix, information analyses,
paper draft).

---

## 0. RESUME HERE (for a new session)

Local repo: `C:\Users\aromach\Documents\GitHub\cuneiform_classification_bias`. The ORACC
data is **not** committed — regenerate it from Zenodo (`scripts/download/download_data.py`);
the full rebuild order is in the README.

- **Env:** `conda activate oracc_bias` (Python 3.12; **`oracc-parser` 0.1.6** from PyPI,
  byte-identical to the upstream repo at `e37ff59`; + pandas, scikit-learn, pyarrow,
  matplotlib, tabulate). Interpreter: `C:/Users/aromach/anaconda3/envs/oracc_bias/python.exe`.
  The transformer grid uses its own env (`MODEL_GRID_GUIDE.md`).
- Run scripts with `PYTHONUTF8=1` on Windows (cuneiform in stdout). 0.1.6 removed the
  package's emoji prints, so this is no longer strictly required for oracc-parser itself.

**State.**
- Corpus rebuilt with oracc-parser 0.1.6 (§2); threshold **lowered to ≥10 real norm
  tokens → 16,571 texts** after the sensitivity check (§6b).
- Labels merged (§3); per-task **splits frozen** (§4); **corpus FROZEN** (§9).
- **Long texts chunked** at line boundaries into ≤100-word units: **30,712 units**,
  5,671 texts split (§2b).
- NB/LR baselines run on both the whole-text and the chunked corpus (§6).
- **Transformer grid** (§9.1) implemented, both model envs built (mDeBERTa needs
  transformers 4), tokenizer audit + smoke tests done (§9.2). ByT5 eval-memory spill
  fixed (§9.2). **mDeBERTa smoke run on the chunked corpus still to redo**: it crashed at
  step 1,074/1,476 because another project's Blender render jobs (SynthCuneiform3D,
  `cusynth` env) were using the GPU at the same time (§11). Check `nvidia-smi` is
  free first.
- **Information analyses done** (§10): mutual information among word levels and
  class–project overlap.
- **Paper draft** started (§11): `docs/ACL_article.tex` + `docs/NLP.bib` (gitignored,
  local / Overleaf only). Intro, related work, methods, information results, and one
  discussion paragraph written; grid results, rest of discussion, conclusion empty.
- **Open:** the sweep/seed budget (`SWEEP_SCOPE`, `SEED_CELLS`).

**Next:** redo the mDeBERTa chunked smoke run (`oracc_models_t4`), fix the budget, run
the grid (`MODEL_GRID_GUIDE.md`), then fill Results/Discussion in the paper.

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

**Data.** oracc-parser 0.1.6, Zenodo record **24336925** (2026-11-18): **139 projects,
43,512 per-text word CSVs** (31 umbrella zips). vs the previous record (20625379): adds
`atae/saab0509` (142 texts; it was dropped by a trailing slash in the package metadata)
and drops the empty `balt/P365637.csv`; every other word CSV is unchanged.
`scripts/download/download_data.py [--check]` regenerates + verifies them against the
pinned list `scripts/download/project_slugs.json`. The on-disk CSVs are already
`oracc-parser` output (schema = `record_to_word_dataframe`); no re-parsing of raw ORACC
JSON is needed.

**Census** (`scripts/census/validate_data.py` → `data/census/data_validation_per_text.csv`):
one row per text with per-break-threshold coverage `nm_cov_{t}/lm_cov_{t}/tl_cov_{t}`
at `t = 0.1…1.0`. Numbers & proper nouns are masked (counted present), matching the
experiments. Parsed corpus = **43,512 texts**.

**Sparsity — a headline dataset fact (paper material):** median normalization
coverage is **0.000 at every break threshold**; mean only ~0.27–0.36. More than half
of all texts (even ≥10 tokens) carry essentially no normalization. The annotation
layer is sparse.

**Corpus filter (DECIDED, revised 2026-11-18):** keep texts with **≥ 10 REAL norm tokens
at `break_t=0.5`** → **16,571 texts**. A *real* token = present-and-unbroken norm token
(non-`X`, non-`UNK`; masked numbers/PNs count present) = `coverage(break_t) ×
total_tokens`. `break_t=0.5` is the *definition of a real token* — a token counts only
if ≤50% of its signs survive. An absolute count gives a clean guarantee (every text has
≥10 usable tokens) with no coverage-ratio knob.

Sweep (real tokens ≥ N, no coverage cutoff; census on the 0.1.6 data):
```
   N   break_t=0.5   break_t=1.0
   5     18,092        18,797
  10     16,571        17,553
  15     14,966        16,214
  20     13,463        14,800
  25     12,080        13,399
  30     10,853        12,201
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
`break_t` changes the parse, so each break level is parsed once (~12 min for all 139
projects on this machine) into `data/flat_cache/flat_break{t}.parquet`; the real-token
filter is then an instant row-select. Writes `data/dataset/dataset_{tag}.csv` (metadata +
`umbrella` column + the four level strings) and `results/figures/labels_{tag}.png`.

---

## 2b. Chunking long texts — DECIDED 2026-11-19 (`scripts/corpus/chunk_corpus.py`)

**Why.** Every model has a fixed input limit: 512 subword tokens, 2,048 CANINE codepoints,
ByT5 bytes. The tokenizer audit showed 9–22% of texts over 512 subword tokens, and the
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
normalization, CANINE and CAMeLBERT never bind. Worst cell per option:

| option | texts split | units | chunks dropped | worst cell over limit |
|---|---:|---:|---:|---|
| cap 80, ByT5 1,024 | 7,190 (43%) | 35,957 | 1,340 | 0.54% (0.20% of tokens lost) |
| **cap 100, ByT5 2,048 (chosen)** | 5,671 (34%) | 30,712 | 760 | ≤0.4% (subword unicode/translit.); ByT5 0.02% |
| cap 120, ByT5 2,048 | 4,546 (27%) | 27,355 | 471 | 2.8% (0.7% of tokens lost) |

ByT5 at 1,024 with cap 100 would truncate 3.9% of unicode chunks, hence 2,048 (batch
2 × accumulation 8, no gradient checkpointing; §9.2).

**Result** (`data/dataset/chunked/`: `corpus_chunked.parquet` [git-tracked],
`CHUNK_CARD.md`, `chunking_by_label.csv`, `chunking_by_split.csv`):
16,571 texts → **30,712 units**; **5,671 texts split (34.2%)** into 19,812 chunks
(median 2, mean 3.5, max 73 per text; 3,024 into 2, 995 into 3, 1,364 into 4+).

**Which texts were split (paper material).** Splitting is very uneven across classes,
because text length is:
- **period:** Parthian 95.5% of texts split, Hellenistic 70.3%, Achaemenid 46.7%,
  Neo-Assyrian 38.0%, vs Neo-Babylonian 16.8%, Old Babylonian 14.4%, Old Assyrian 11.5%.
- **genre:** Ritual/Incantation 69.8%, Literary 67.0%, Laws 60.4%, Scholarly 56.6%, vs
  Administrative 15.2%; Legal 33.8%, Letter 36.4%.
- **provenance:** Kutha 86.1%, Byblos 81.9%, Huzirina 65.4%, Babylon 57.3%, vs Tell
  Rimah 4.0%, Guzana 4.1%, Šibaniba 5.1%.

Consequence: **unit-level class balance shifts toward long-text classes.** For example,
Hellenistic is 7.8% of period texts but 14.2% of units, Parthian 0.7% → 2.9%, and
Administrative 24.2% of genre texts → 16.2% of units. Training therefore sees long-text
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

## 3. Label merging — all rules in `scripts/corpus/label_mapping.py`

`add_normalized_labels(df)` adds `provenance_norm / genre_norm / period_norm`. Run the
module directly (`--label provenance|genre|period`) to emit per-class review CSVs to
`data/label_review/`. Recovery rules that pull from *other* raw catalogue fields are
catalogued in `docs/oracc_parser_gaps.md §5`; since oracc-parser 0.1.6 the package
applies the same fallbacks itself (verified identical on every corpus text, §7).

**Important (0.1.6):** the parser's `genre` output now already falls back to
`genres`/`subgenre`/rules, so `label_mapping` reads the **raw catalogue `genre`**
(attached as `raw_genre`) for the `(source, raw_value)` genre-map lookup.

**Provenance — 29 classes** (+ `Other` 486 + `Uncertain` 1,913, both non-target):
1. *City recovery* (keyed on raw `provenience`): `Babylon (mod. Bābil)→Babylon`,
   `Upi (mod. Opis)→Opis`, `Kish (mod. Tell Ingharra)→Kish`. Now redundant: the 0.1.6
   city table maps all three itself.
2. *Uncertain collapse:* `{CITY NOT MAPPED YET, Uncertain, unknown} → Uncertain`.
3. *Rare-city cutoff:* a city needs **≥20 texts** to be its own class; smaller → `Other`.
   `Other` + `Uncertain` are excluded from the provenance target.
Top: Nineveh 4,795, Uruk 2,549, Assur 1,979, Babylon 1,016, Nimrud 978, Ugarit 680…
New classes vs the ≥20 corpus (crossed the 20-text cutoff): Susa 24, Tell Billa 24,
Kish 23, Persepolis 20. The parser's remaining `CITY NOT MAPPED YET` are nearly all
**regions** (Babylonia, Egypt, Assyria, Persia, Various).

**Genre — 11 target classes.** Effective raw value (`genre → genres → subgenre`) looked
up in the **user-curated `data/label_maps/genre_mapping.csv`** (module only reads it),
plus blank recovery (`recover_blank_genre`) from other catalogue fields: whole-project
`asbp-ninmed`+`ccpo` → **Scholarly**; `balt` by publication (exact leading `designation`
token — note `UCP 9/1`≠`UCP 9/12`, `GCCI 1`≠`GCCI 2`) `VS 3`+`AnOr 08` → **Legal**,
`YOS 17`+`GCCI 1`+`UCP 9/1` → **Administrative**.
Classes: Legal 4,078, Administrative 3,956, Letter 3,503, Royal Inscription 1,839,
Astronomical 1,235, Scholarly 941, Ritual/Incantation 321, Literary 212, Laws 101,
Lexical 101, Treaty 91. Non-target: `Uncertain` 77 + blank 116. 0 unmapped.
The ≥10 corpus brought 19 raw values (22 texts, mostly `tcma` subgenres) not in the map;
they were added by analogy to existing rows and reviewed by the user (2026-11-18; the
rows' `Comments` say so) — 20 texts joined target classes, 2 went to `Uncertain`.

**Period — 9 target classes.** `normalize_period(period, date, goal_year)`: title-case
`achaemenid`/`hellenistic` (now done by 0.1.6 itself); merge **`Seleucid`→`Hellenistic`**;
fold **`Unknown`→`Uncertain`** (added 2026-11-18: at ≥10, `Unknown` reaches the 20-text
cutoff and would otherwise become a target class); blank rescues — `date` "7th century
BC" → Neo-Assyrian (asbp), `goal_year` present → Hellenistic (adsd-adart6, coarse: goal
year ≈ predicted not composition year); rare **≥20 cutoff** → `Other`.
Classes: Neo-Assyrian 7,346, Neo-Babylonian 2,635, Middle Assyrian 2,127, Hellenistic
1,254, Middle Babylonian 995, Achaemenid 901, Old Babylonian 561, Parthian 110, Old
Assyrian 61. Non-target: `Other` 18 + `Uncertain` 93 + `First Millennium` 88 + blank 382.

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
`train|val|test` or `""` (excluded from that task). Sizes: genre **16,378 / 11 cls**
(train 13,102 / val 1,638 / test 1,638), provenance **14,172 / 29 cls** (11,337 / 1,417
/ 1,418), period **15,990 / 9 cls** (12,792 / 1,599 / 1,599). Baselines train on TRAIN,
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

**Results** (≥10 corpus, TEST accuracy / macro-F1; `results/baselines/summary.csv` +
per-class in `results/baselines/perclass/`):
```
task        level            cls  maj    NB acc/f1M     LR acc/f1M
genre       transliteration   11  0.249  0.786/0.635    0.863/0.614
genre       lemmatization     11  0.249  0.816/0.679    0.876/0.598
genre       normalization     11  0.249  0.802/0.656    0.869/0.588
genre       unseg_unicode     11  0.249  0.827/0.679    0.895/0.651
provenance  transliteration   29  0.339  0.603/0.395    0.768/0.391
provenance  lemmatization     29  0.339  0.604/0.398    0.752/0.367
provenance  normalization     29  0.339  0.589/0.411    0.774/0.393
provenance  unseg_unicode     29  0.339  0.662/0.426    0.782/0.367
period      transliteration    9  0.460  0.856/0.701    0.889/0.754
period      lemmatization      9  0.460  0.813/0.666    0.892/0.771
period      normalization      9  0.460  0.846/0.684    0.898/0.784
period      unseg_unicode      9  0.460  0.846/0.720    0.904/0.775
```
**Reading:** genre & period are **easy** (LR acc .86–.90, far above majority .25/.46);
**provenance is the hard task** (29 classes, LR acc ~.77 but macro-F1 only ~.37–.39 —
small cities barely learned). Levels sit within a few points of each other for these
bag-of-ngram models; unseg-unicode has the best accuracy in most task × model cells,
but the macro-F1 ranking is mixed. The
**transformer × level grid is where the editorial-bias signal should show**. Numbers are
not directly comparable with the earlier ≥20 baselines (different test sets: the ≥10
test split includes 10–19-token texts).

**Chunked rerun** (`baseline_clf.py --chunked` → `results/baselines/chunked/`; §2b). Train
and test on the 30,712 chunks; score per chunk, and per text (chunk `predict_proba`
averaged per parent). Same vectorizers and splits. TEST accuracy / macro-F1:
```
task        level            unit   maj    NB acc/f1M     LR acc/f1M
genre       transliteration  chunk  0.198  0.798/0.663    0.873/0.669
genre       transliteration  text   0.249  0.797/0.650    0.877/0.652
genre       lemmatization    chunk  0.198  0.820/0.689    0.881/0.674
genre       lemmatization    text   0.249  0.827/0.673    0.886/0.653
genre       normalization    chunk  0.198  0.814/0.682    0.879/0.669
genre       normalization    text   0.249  0.812/0.662    0.882/0.636
genre       unseg_unicode    chunk  0.198  0.835/0.713    0.893/0.694
genre       unseg_unicode    text   0.249  0.833/0.686    0.900/0.717
provenance  transliteration  chunk  0.322  0.626/0.360    0.774/0.385
provenance  transliteration  text   0.339  0.614/0.368    0.770/0.393
provenance  lemmatization    chunk  0.322  0.608/0.369    0.752/0.356
provenance  lemmatization    text   0.339  0.613/0.379    0.755/0.368
provenance  normalization    chunk  0.322  0.612/0.389    0.766/0.423
provenance  normalization    text   0.339  0.608/0.391    0.781/0.443
provenance  unseg_unicode    chunk  0.322  0.667/0.401    0.783/0.377
provenance  unseg_unicode    text   0.339  0.671/0.394    0.781/0.383
period      transliteration  chunk  0.448  0.802/0.666    0.872/0.748
period      transliteration  text   0.460  0.857/0.705    0.892/0.777
period      lemmatization    chunk  0.448  0.770/0.642    0.861/0.751
period      lemmatization    text   0.460  0.818/0.670    0.894/0.781
period      normalization    chunk  0.448  0.806/0.672    0.877/0.771
period      normalization    text   0.460  0.852/0.695    0.903/0.791
period      unseg_unicode    chunk  0.448  0.805/0.709    0.885/0.771
period      unseg_unicode    text   0.460  0.848/0.721    0.907/0.796
```
**Reading:** text-level scores vs the unchunked baselines above (same 1,638 / 1,418 / 1,599
test texts):
- **Accuracy** is up slightly in 23 of 24 cells (+.001 to +.019; LR
  provenance/unicode −.001).
- **LR macro-F1** is up in all 12 cells (+.001 to +.067, mean +.028; e.g.
  genre/transliteration .614 → .652, provenance/normalization .393 → .443).
- **NB macro-F1** is mixed: it is **down .019–.032 on provenance at every level**
  (smaller cities lose recall), and within −.006 to +.015 elsewhere.

So chunking costs nothing at the text level, and helps LR. At the chunk level, scores
are lower than at the text level for period (NB −.04 to −.05 accuracy) and similar for
genre and provenance. The transformer grid reports both units the same way.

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
  requirements.txt      # core deps (oracc-parser>=0.1.6) + modeling stack
  requirements-models.txt
  README.md             # setup + full rebuild order
  MODEL_GRID_GUIDE.md   # how to run the transformer grid locally (§9)
  scripts/
    download/  download_data.py, project_slugs.json   # regenerate oracc_data/ from Zenodo (139 projects)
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
    dataset/      dataset_b0.5_r10_norm.csv, splits.csv [tracked], frozen/ [TRACKED: corpus_frozen.parquet + DATA_CARD.md],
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
(16,571 × 13; git-TRACKED) + `DATA_CARD.md` (generated; records the threshold,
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

---

## 10. Information analyses (2026-11-19) — paper §3.1.1–3.1.2

Scripts: `scripts/analysis/level_information.py`, `scripts/analysis/project_overlap.py`
(CPU, ~15 min; outputs in `results/information/`, not tracked). Frozen (unchunked)
corpus. Plug-in entropies in bits; label quantities compared with 20 permutations
(labels shuffled across texts; for I(P;W|Y), projects shuffled within classes) and
reported as **excess** = observed − permutation mean (permutation sd ≤ 0.02 bits).

**Alignment.** The levels align word by word within lines: 97.7% of lines (97.2% of
words); the rest are mostly inline `{{ }}` glosses in transliteration. Positions where
any level is a tag (X / UNK / mask) are excluded: 1.05M of 2.14M aligned positions,
leaving 1.09M real word positions.

**Level vs level** (`level_pairs.csv`; H(B|A) = what B says that A doesn't determine):
- H(uni|tr) = 0.02 (unicode is derived from transliteration), but **H(tr|uni) = 1.03**:
  the editor's choice among a sign's readings, about 1 bit per word.
- **H(norm|tr) = 0.54** (the reconstruction), H(tr|norm) = 1.66 (spelling variation
  that normalization removes).
- H(lem|norm) = 0.05: the lemma is almost determined by the normalization.

**Label information** (`label_information.csv`, excess bits per token; genre / period /
provenance):
```
I(Y;tr)        1.133  0.712  0.769      I(Y;norm|tr)   0.112  0.111  0.109
I(Y;lem)       0.918  0.500  0.548      I(Y;tr|norm)   0.043  0.074  0.079
I(Y;norm)      1.202  0.749  0.798      I(Y;tr|uni)    0.019 -0.011  0.007
I(Y;uni)       1.118  0.725  0.768      I(Y;norm|uni)  0.188  0.163  0.163
                                        I(Y;norm|lem)  0.298  0.260  0.260
```
- Normalization carries the most label information per token; lemmatization the least.
- **Normalization adds ~0.11 bits beyond transliteration in every task**: label
  information introduced by the editor's reconstruction (RQ1).
- Transliteration adds ~0 beyond unicode: sign-reading choices don't carry label signal.
- Transliteration adds 0.07–0.08 beyond normalization for period/provenance (0.04 for
  genre): spelling variation, erased by normalization, marks time and place.

**Class–project dependence** (`project_label_dependence.csv`, `project_label_by_class.csv`):
I(P;Y)/H(Y) with sub-projects = **0.76 genre, 0.84 provenance, 0.87 period** (umbrellas:
0.51 / 0.65 / 0.83). Provenance: 7 of 29 cities come from a single project and 13 have
≥ 90% of their texts from one project (Ugarit 98.5% `aemw-ugarit`); period: Parthian is
single-project (`adsd-adart3`); genre: no class has ≥ 90% from one project.

**Project identification** (`project_probe.csv`; LR, 77 projects with ≥ 20 texts, genre
split, majority 0.172): accuracy / macro-F1 translit .665/.467, lemma .668/.451,
norm .685/.473, **unicode .694/.509**. Within classes (`project_probe_within_class.csv`,
pooled): genre .69–.71 vs majority .28; period .68–.70 vs .38; provenance .72–.74 vs .37;
unicode highest, then normalization, in every task. So the editorial unit is highly
identifiable from every level, even among texts with the same label.

**I(P;W|Y)** (`project_information.csv`, excess bits per token; genre / provenance /
period): translit .63 / .79 / .79; lemma .50 / .68 / .74; **norm .68 / .85 / .89**;
unicode .65 / .81 / .83. Per token, normalization carries the most project information
beyond the label (≈21–28% of H(P|Y)); the text-level probe favours unicode n-grams.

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
of H(Y); 2^H = effective number of classes (genre H(Y) = 2.92 bits ≈ 7.6 classes; one
normalized word (1.20 bits) → 3.3). Normalization's extra 0.11 bits/word = 3.5–4.7% of
H(Y), ≈ 8% fewer remaining classes per word; per-word, not additive over a text.

**mDeBERTa chunked smoke crash.** `CUDA error: unspecified launch failure` at step
1,074/1,476 (loss 2.08 → 0.86, healthy until then). Cause: two `make_sign_crops.py`
jobs from the SynthCuneiform3D project started Blender GPU renders at 14:52, the
minute the run died. Not a code bug. Rerun when the GPU is free:
`python scripts/models/train.py --model mdeberta --task period --level unseg_unicode
--lr 2e-5 --epochs 1 --out-dir results/models/smoke_chunked` in `oracc_models_t4`.

**Commits this session (master).** `184ff10` ByT5 eval-memory fix (not yet pushed when
written); then the information analyses, figure script, figures and these notes.
