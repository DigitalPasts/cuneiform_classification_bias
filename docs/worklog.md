# Worklog — Cuneiform Editorial-Bias Study (EACL 2027)

> **Purpose.** Current-state record of the study: goal, decisions + rationale,
> environment, data, and where work stands. With
> [`fable_suggestions_130726.md`](fable_suggestions_130726.md) (the strategic plan)
> this is the **two-file briefing** a fresh session needs. Also collects the
> numbers for the paper's Methods / Dataset sections. Kept pruned to what's
> current — superseded decisions are removed, not archived.

Last updated: **2026-11-18** (Session 6: oracc-parser 0.1.6 rebuild, real-token
sensitivity, threshold lowered to ≥10).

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

**State.** Corpus rebuilt with oracc-parser 0.1.6 (§2); threshold **lowered to ≥10 real
norm tokens → 16,571 texts** after the sensitivity check (§6b); labels merged (§3);
per-task **splits frozen** (§4); **corpus FROZEN** (§9); NB/LR baselines re-run (§6);
**transformer-grid design revised** (§9: mmBERT for XLM-R, ByT5-base, LR sweep + seeds,
per-length-band scoring, energy logging), **implemented in `scripts/models/` but not yet
run**. **Next:** model env + tokenizer audit + smoke tests, then the grid
(`MODEL_GRID_GUIDE.md`); MI stats (§8).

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
    labels/    genre_recovery.py   # DRAFTS genre_mapping.csv (don't overwrite user edits!)
               blank_review.py     # per-project review of still-unrecovered genre/provenance
               unmapped_cities.py  # inspect CITY NOT MAPPED YET -> raw cities
    analysis/  corpus_stats.py     # per-project ID-type + real-length stats
               label_figure.py     # 2x2 normalized-label figure
               baseline_clf.py     # NB/LR difficulty probe (§6)
               sensitivity_real_tokens.py  # real-token threshold sensitivity (§6b)
    models/    config, data, modeling, tokenizer_audit, train, run_grid   # transformer grid (§9)
  data/                 # mostly gitignored; git-tracked: label_maps/*, dataset/{splits.csv,frozen/}
    census/       data_validation_per_text.csv (+ summary.txt)
    flat_cache/   flat_break0.5.parquet, unicode_masked_b0.5.parquet (+ _r5 for the sensitivity check)
    label_maps/   genre_mapping.csv (USER-EDITED; +.bak, +additions)  [tracked]
    label_review/ provenance_cities / *_distribution / *_blank_* / *_unmapped_* / ...
    dataset/      dataset_b0.5_r10_norm.csv, splits.csv [tracked], frozen/ [TRACKED: corpus_frozen.parquet + DATA_CARD.md]
  results/              # gitignored except sensitivity/
    baselines/    summary.csv, perclass/        # NB/LR (§6)
    sensitivity/  real_tokens_*.csv, length_bands_*.csv  [TRACKED; ≥20 reference, §6b]
    models/       summary.csv, tokenizer_audit.csv, <cell>.json  # transformer grid
    figures/      label_figure_b0.5_r10_norm.png/pdf, labels_b0.5_r10_norm.png
  docs/                 # git-TRACKED: worklog.md, worklog_models.md, fable_suggestions_130726.md,
                        #   oracc_parser_gaps.md, oracc_parser_report.md, (PDF)
  oracc_data/           # gitignored; REGENERATE via scripts/download/download_data.py
```

Scripts find the repo root by walking up to `.git`, so subfolder depth is irrelevant;
cross-folder importers add `scripts/corpus` to `sys.path` for `label_mapping` /
`unicode_masked`. (`scripts/models/` is self-contained — depends only on the frozen
parquet + torch/transformers.)

**Next steps.** Done: ~~data~~, ~~census~~, ~~corpus threshold~~ (revised to ≥10),
~~label merges~~, ~~splits~~, ~~unicode fix~~, ~~baselines~~, ~~sensitivity~~, ~~freeze~~,
~~oracc-parser 0.1.6 rebuild~~.
1. Create the `oracc_models` env, run the tokenizer audit and the smoke tests
   (`MODEL_GRID_GUIDE.md` steps 0–2), fix the sweep/seed scope from the measured
   wall-clock (`run_grid.py --plan`), then run the transformer grid locally.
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
- **Not yet run/verified:** the data loader was tested (splits + label ids + unsegment);
  the training scripts are only syntax-checked. Smoke-test one cell first (guide step 2).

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
- Implementation notes: mmBERT needs a `transformers` version with ModernBERT support
  (bump `requirements-models.txt`, currently `>=4.44`); ByT5-base on the 4090 likely needs
  bf16 + gradient checkpointing; `max_len` per family (512 subword / 2048 CANINE / 1024
  ByT5) to be confirmed against the tokenizer audit's truncation numbers.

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
