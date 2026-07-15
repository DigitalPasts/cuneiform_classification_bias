# Worklog — Cuneiform Editorial-Bias Study (EACL 2027)

> **Purpose.** Current-state record of the study: goal, decisions + rationale,
> environment, data, and where work stands. With
> [`fable_suggestions_130726.md`](fable_suggestions_130726.md) (the strategic plan)
> this is the **two-file briefing** a fresh session needs. Also collects the
> numbers for the paper's Methods / Dataset sections. Kept pruned to what's
> current — superseded decisions are removed, not archived.

Last updated: **2026-07-15** (Session 4).

---

## 0. RESUME HERE (for a new session)

Local repo: `C:\Users\user\projects\cuneiform_classification_bias`. The ORACC data
is **not** committed — regenerate it from Zenodo (`scripts/download/download_data.py`).

- **Env:** `conda activate oracc_bias` (Python 3.12; `oracc-parser` 0.1.5; +
  `matplotlib`, `pyarrow`, `scikit-learn`). Interpreter:
  `C:/Users/user/anaconda3/envs/oracc_bias/python.exe`.
- **ALWAYS run oracc-parser scripts with `PYTHONUTF8=1`** on Windows — the package
  prints a 📂 emoji that cp1252 stdout can't encode → `UnicodeEncodeError` aborts.

**State.** Corpus DECIDED (`break_t=0.5`, **≥20 real norm tokens → 13,447 texts**, §2);
all three labels merged (§3); per-task **splits frozen** (§4); **unicode mask/X
alignment fixed** (§5); **NB/LR baselines run** (§6); **corpus FROZEN** (§9) and the
**transformer grid handed to a collaborator** (§9). **Next (ours): MI stats (§8).**

Everything is loaded in code via `label_mapping.load_corpus()` +
`add_normalized_labels()` (the flat cache exists, so this is instant). Rebuild the
materialized corpus/figure with
`PYTHONUTF8=1 python scripts/corpus/build_dataset.py -b 0.5 -r 20`.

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
- **Fresh dataset** (no continuity constraint), ~13k texts.
- **Model grid = tokenizer granularity × pretraining language:** mDeBERTa-v3,
  XLM-R (optional), CAMeLBERT-mix, CANINE-c, ByT5 encoder + NB/LogReg baselines.
- **Mutual-information stats section** separating linguistic signal from editorial
  fingerprints; optional project-leakage probe + cross-project splits.
- Classification targets: **genre / provenance / period**.

---

## 2. Corpus definition — DECIDED

**Data.** 138 projects, 43,371 per-text word CSVs (~532 MB, 31 umbrella zips on
Zenodo). `scripts/download/download_data.py [--check]` regenerates + verifies them.
The on-disk CSVs are already `oracc-parser` output (schema =
`record_to_word_dataframe`); no re-parsing of raw ORACC JSON is needed.

**Census** (`scripts/census/validate_data.py` → `data/census/data_validation_per_text.csv`):
one row per text with per-break-threshold coverage `nm_cov_{t}/lm_cov_{t}/tl_cov_{t}`
at `t = 0.1…1.0`. Numbers & proper nouns are masked (counted present), matching the
experiments. Parsed corpus = **43,370 texts** (43,371 − 1 genuinely-empty
`balt/P365637.csv`).

**Sparsity — a headline dataset fact (paper material):** median normalization
coverage is **0.000 at every break threshold**; mean only ~0.27–0.36. More than half
of all texts (even ≥10 tokens) carry essentially no normalization. The annotation
layer is sparse.

**Corpus filter (DECIDED):** keep texts with **≥ 20 REAL norm tokens at `break_t=0.5`**
→ **13,447 texts**. A *real* token = present-and-unbroken norm token (non-`X`,
non-`UNK`; masked numbers/PNs count present) = `coverage(break_t) × total_tokens`.
`break_t=0.5` is the *definition of a real token* — a token counts only if ≤50% of its
signs survive. This is a clean guarantee (every text has ≥20 usable tokens) with no
coverage-ratio knob.

Sweep (real tokens ≥ N, no coverage cutoff):
```
   N   break_t=0.5   break_t=1.0
  20     13,447        14,779
  25     12,069        13,386
  30     10,847        12,190
```
The baselines (§6) confirm ≥20 gives sensible task difficulty — **staying at ≥20**
(the earlier "maybe bump to ≥25" is resolved: no).

**Builder** (`scripts/corpus/build_dataset.py`, flags `-b break_t -r min_real_tokens`;
`-c/-m` is a legacy coverage-mode path kept only for exploration). `break_t` changes
the parse, so each break level is parsed once (~50 min for all 138 projects) into
`data/flat_cache/flat_break{t}.parquet` (both 0.5 and 1.0 cached); the real-token
filter is then an instant row-select. Writes `data/dataset/dataset_{tag}.csv`
(metadata + `umbrella` column + the four level strings) and
`results/figures/labels_{tag}.png`. Two upstream bugs are worked around here — see §7.

---

## 3. Label merging — all rules in `scripts/corpus/label_mapping.py`

`add_normalized_labels(df)` adds `provenance_norm / genre_norm / period_norm`. Run the
module directly (`--label provenance|genre|period`) to emit per-class review CSVs to
`data/label_review/`. Recovery rules that pull from *other* raw catalogue fields are
catalogued in `docs/oracc_parser_gaps.md §5`.

**Provenance — 154 raw → 27 classes** (25 cities + `Other` 485 + `Uncertain` 1,629):
1. *City recovery* (3 oracc-parser mapping gaps, keyed on raw `provenience`):
   `Babylon (mod. Bābil)→Babylon`, `Upi (mod. Opis)→Opis`, `Kish (mod. Tell Ingharra)→Kish`.
2. *Uncertain collapse:* `{CITY NOT MAPPED YET, Uncertain, unknown} → Uncertain`.
3. *Rare-city cutoff:* a city needs **≥20 texts** to be its own class; smaller → `Other`.
   `Other` + `Uncertain` are excluded from the provenance target → **25 city classes**.
Top: Nineveh 3,705, Uruk 2,042, Assur 1,533, Babylon 955, Nimrud 831…
Still-unmapped review (`scripts/labels/blank_review.py`): 56 texts / 8 raw
proveniences, nearly all **regions** (Babylonia 28, Egypt 10, Assyria 10, Persia 2,
Various 3) — little left to recover.

**Genre — 11 target classes.** Effective raw value (`genre → genres → subgenre`)
looked up in the **user-curated `data/label_maps/genre_mapping.csv`** (0 unmapped;
module only reads it), plus blank recovery (`recover_blank_genre`) from other catalogue
fields: whole-project `asbp-ninmed`+`ccpo` → **Scholarly**; `balt` by publication
(exact leading `designation` token — note `UCP 9/1`≠`UCP 9/12`, `GCCI 1`≠`GCCI 2`)
`VS 3`+`AnOr 08` → **Legal**, `YOS 17`+`GCCI 1`+`UCP 9/1` → **Administrative**.
Classes: Legal 3,600, Administrative 2,945, Letter 2,908, Royal Inscription 1,338,
Astronomical 1,086, Scholarly 754, Ritual/Incantation 267, Literary 192, Lexical 86,
Treaty 84, Laws 84. Non-target: `Uncertain` 47 + blank **56** (was 458 before the
recovery). Residual blanks reviewed in `data/label_review/genre_blank_*`.

**Period — 9 target classes.** `normalize_period(period, date, goal_year)`: title-case
`achaemenid`/`hellenistic`; merge **`Seleucid`→`Hellenistic`**; blank rescues (`period`
is empty for blanks) — `date` "7th century BC" → Neo-Assyrian (108 asbp), `goal_year`
present → Hellenistic (adsd-adart6, coarse: goal year ≈ predicted not composition
year); rare **≥20 cutoff** → `Other`. Classes: Neo-Assyrian 5,743, Neo-Babylonian
2,109, Middle Assyrian 1,714, Hellenistic 1,162 (incl. Seleucid + goal-year),
Achaemenid 851, Middle Babylonian 831, Old Babylonian 450, Parthian 109, Old Assyrian
32. Non-target: `Other` 12 + `Uncertain` 39 + `First Millennium` 80 + blank 315.

**Per-task drop-sets (what's excluded from each classification target):** genre → drop
blank/`Uncertain`; provenance → drop `Other`/`Uncertain`; period → drop
`Other`/`Uncertain`/`First Millennium`/blank. (Encoded as `label_mapping`
constants `PROVENANCE_NON_CITY`, `PERIOD_NON_TARGET`; the paper figure and splits read
them so they can't drift.)

**Leakage notes (paper §5 material).**
- **ID-type ≈ genre/period:** Q-numbers are ~100% royal inscriptions (rinap/riao/ribo),
  X-numbers ~all astronomical diaries (adsd), P-numbers everything else. See
  `scripts/analysis/corpus_stats.py` / `results/corpus_stats_by_project.csv`.
- **Project ≈ label:** many genres are single-project (saao supplies the fine-grained
  letter/report subtypes; adsd the astronomical ones).
- **Damage ↔ label:** admitting more broken / low-coverage texts shifts class balance
  toward fragmentary Neo-Assyrian royal-archive material (top provenance → Nineveh, top
  project → saao, Neo-Assyrian period share up). A clean, quantifiable demonstration of
  the thesis to report.

---

## 4. Splits — `scripts/corpus/make_splits.py` → `data/dataset/splits.csv`

A **separate stratified 80/10/10 split per task** (each stratified on its own label,
seed 42), reused by the baselines *and* the LLMs so their numbers are comparable.
Columns `split_genre / split_provenance / split_period`, each `train|val|test` or `""`
(excluded from that task). Sizes: genre **13,344 / 11 cls**, provenance
**11,333 / 25 cls**, period **13,001 / 9 cls**. Baselines train on TRAIN, evaluate on
TEST; **val is reserved for LLM model-selection**.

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
token while keeping ASCII tags whole. Cache:
`data/flat_cache/unicode_masked_b0.5.parquet`.

Validated: mask/`X`/`UNK` slots align 1:1 with transliteration. Residual diffs are all
benign — frag-internal ATF markup (`{{ }}` erasure, `;`), logogram/mask-name string
collisions (`EN` = *bēlu*), and **unrenderable-sign `X`** (signs with no Unicode
codepoint, stored as `X` — a genuine coverage gap at the unicode layer, on-theme for
the paper). Logged as gap #5 in `docs/oracc_parser_gaps.md`.

---

## 6. Baselines — `scripts/analysis/baseline_clf.py` (RUN)

**Design.** Four word levels — transliteration (the RAW column, with ATF marks),
lemmatization, normalization, unsegmented unicode (§5). Vectorizer:
`token_pattern=r"(?u)\S+"` (whitespace tokens — keeps 1-char tokens, subscripts,
hyphens, `{det}`/`⸢⸣`/`{{}}` marks intact instead of splitting into nonsense),
`lowercase=False`, `ngram_range=(1,3)` all levels, **fit on TRAIN only** (the 2023 code
leaked vocab/IDF across CV folds), sparse. **NB → raw COUNTS, LR → TF-IDF.**
Damage/mask tokens (`X`/`UNK`/`CN`/`NUM`/…) are **kept** (honest; = what the
transformers will see).

**Results** (TEST accuracy / macro-F1; `results/baselines/summary.csv` + per-class in
`results/baselines/perclass/`):
```
task        level            cls  maj    NB acc/f1M     LR acc/f1M
genre       transliteration   11  0.270  0.796/0.652    0.861/0.675
genre       lemmatization     11  0.270  0.840/0.699    0.881/0.686
genre       normalization     11  0.270  0.819/0.684    0.876/0.658
genre       unseg_unicode     11  0.270  0.845/0.706    0.887/0.683
provenance  transliteration   25  0.327  0.631/0.411    0.755/0.369
provenance  lemmatization     25  0.327  0.607/0.400    0.754/0.353
provenance  normalization     25  0.327  0.616/0.408    0.764/0.366
provenance  unseg_unicode     25  0.327  0.653/0.443    0.765/0.368
period      transliteration    9  0.442  0.865/0.734    0.899/0.718
period      lemmatization      9  0.442  0.820/0.680    0.884/0.702
period      normalization      9  0.442  0.855/0.698    0.892/0.737
period      unseg_unicode      9  0.442  0.854/0.734    0.897/0.702
```
**Reading:** genre & period are **easy** (LR acc .86–.90, far above majority .27/.44);
**provenance is the hard task** (25 classes, LR acc ~.76 but macro-F1 only ~.37 — small
cities barely learned; the low macro-F1 flags the class imbalance — revisit the ≥20-city
cutoff / do per-class analysis). Levels sit within a few points of each other for these
bag-of-ngram models — a first hint the representation layer matters less than expected
here; the **transformer × level grid is where the editorial-bias signal should show**.

---

## 7. Upstream `oracc-parser` bugs (→ `docs/oracc_parser_gaps.md`)

Found while building the study; each has a local workaround. Full detail + repro in
the gaps doc (also companion data-journal-paper material):
1. **`parse_project` crashes on one empty word CSV** (kills the whole project) →
   `build_dataset.parse_project_robust` falls back to a file-by-file load.
2. **City-mapping table misses spelling variants** → `CITY NOT MAPPED YET`; recovered
   in `label_mapping` (§3).
3. **`to_mask` flag always `False`** (compares a "yes"/"no" column against `"true"`) —
   latent, harmless (masking uses the explicit `mask_pos` list).
4. **Emoji `print` crashes cp1252 stdout** → run with `PYTHONUTF8=1`.
5. **Unicode level drops masks + word-level X** → rebuilt (§5).
6. **Label fields blank when a sibling catalogue column has the answer** (genre from
   `genres`/`subgenre`; period from `date`/`goal_year`; city variants) → recovered
   downstream (§3).
*Also, a join-key mismatch to watch (not a bug): census ids use the on-disk slug with
dashes (`riao-ria1`); oracc-parser emits slashes (`riao/ria1`) — normalize `/`→`-`.*

---

## 8. Repository layout & next steps

```
C:\Users\user\projects\cuneiform_classification_bias\
  .gitignore            # ignores oracc_data/, docs/, most of data/ + results/
  requirements.txt      # core deps + modeling stack
  README.md
  scripts/
    download/  download_data.py, project_slugs.json   # regenerate oracc_data/ from Zenodo
    census/    validate_data.py                        # per-text coverage census
    corpus/    label_mapping.py    # corpus selector + all label merge rules (§2-3) [shared core]
               build_dataset.py    # build+visualize a corpus (-r real-token, §2)
               unicode_masked.py   # mask/X-aligned unicode rebuild (§5)
               make_splits.py      # per-task 80/10/10 splits (§4)
               freeze_dataset.py   # -> data/dataset/frozen/ (self-contained artifact, §9)
    labels/    genre_recovery.py   # DRAFTS genre_mapping.csv (don't overwrite user edits!)
               blank_review.py     # per-project review of still-unrecovered genre/provenance
               unmapped_cities.py  # inspect CITY NOT MAPPED YET -> raw cities
    analysis/  corpus_stats.py     # per-project ID-type + real-length stats
               label_figure.py     # 2x2 normalized-label figure
               baseline_clf.py     # NB/LR difficulty probe (§6)
    models/    config, data, modeling, tokenizer_audit, train, run_grid   # transformer grid (§9)
  data/                 # mostly gitignored; git-tracked: label_maps/*, dataset/{splits.csv,frozen/}
    census/       data_validation_per_text.csv (+ summary.txt)
    flat_cache/   flat_break0.5/1.0.parquet, unicode_masked_b0.5.parquet
    label_maps/   genre_mapping.csv (USER-EDITED; +.bak, +additions)  [tracked]
    label_review/ provenance_cities / *_distribution / *_blank_* / *_unmapped_* / unmapped_cities / corpus_metadata_temp
    dataset/      dataset_b0.5_r20_norm.csv, splits.csv [tracked], frozen/ [TRACKED: corpus_frozen.parquet + DATA_CARD.md]
  results/              # gitignored; genuine outputs
    baselines/    summary.csv, perclass/        # NB/LR (§6)
    models/       summary.csv, tokenizer_audit.csv, <cell>.json  # transformer grid (collaborator writes these)
    figures/      label_figure_*.png/pdf, labels_b0.5_r20_norm.png
    corpus_stats_by_project.csv
  docs/                 # now git-TRACKED (§9): worklog.md, worklog_models.md, fable_suggestions_130726.md, oracc_parser_gaps.md, (PDF)
  COLLABORATOR_GUIDE.md # handoff instructions for the collaborator running the grid (§9)
  requirements-models.txt
  oracc_data/           # gitignored; REGENERATE via scripts/download/download_data.py
```

Scripts find the repo root by walking up to `.git`, so subfolder depth is irrelevant;
cross-folder importers add `scripts/corpus` to `sys.path` for `label_mapping` /
`unicode_masked`. (`scripts/models/` is self-contained — depends only on the frozen
parquet + torch/transformers.)

**Next steps.** Done: ~~data~~, ~~census~~, ~~corpus threshold~~, ~~label merges~~,
~~splits~~, ~~unicode fix~~, ~~baselines~~, ~~freeze~~, ~~transformer-grid code + handoff~~ (§9).
1. **(Collaborator, in progress)** run the transformer grid on their Mac — see §9.
2. **(Ours)** CPU-only **mutual-information** stats (paper §5), incl. the leakage angles
   in §3 — does NOT depend on the grid, can proceed in parallel.
3. Assemble results (baselines + grid + MI + tokenizer diagnostics) into the paper tables.

See `fable_suggestions_130726.md` §"Work plan" for ordering and the compute budget.

---

## 9. Corpus freeze + transformer-grid handoff (Session 5)

**Freeze.** `scripts/corpus/freeze_dataset.py` → **`data/dataset/frozen/corpus_frozen.parquet`**
(13,447 × 13; git-TRACKED, ~19 MB) + `DATA_CARD.md`. One self-contained row per text:
`id, project, umbrella`, the 4 level strings (`unicode_masked` = word-segmented, aligned
§5), the 3 merged labels, the 3 per-task split columns. Needs nothing else to train on —
no oracc-parser, no flat cache. Per-task usable: genre 13,344/11cls, provenance
11,333/25cls, period 13,001/9cls (train/val/test = 80/10/10).

**Plan change (vs fable §work-plan).** The LLM/transformer grid + tokenizer audit + smoke
test will **not** be run by us — a **collaborator runs them on a Mac M3 Ultra/M4 (MPS)**,
Colab as last resort. We wrote the code for them:
- **`scripts/models/`** — self-contained package (only needs the frozen parquet +
  torch/transformers): `config.py` (the grid + hyperparameters — the single edit point),
  `data.py` (loads frozen → per task/level train/val/test; local `unsegment`),
  `modeling.py` (per-family build; **ByT5 encoder+mean-pool head**; subword **vocab
  extension**), `tokenizer_audit.py` (fertility/UNK/seq-length/%truncated — run first),
  `train.py` (one cell via HF Trainer, MPS-safe, early-stop on val macro-F1, TEST metrics),
  `run_grid.py` (resumable grid → `results/models/summary.csv`).
  Grid: **mDeBERTa-v3, CAMeLBERT-mix, CANINE-c, ByT5(-small default)** + XLM-R optional,
  × 4 levels × 3 tasks. `requirements-models.txt` for deps.
- **`COLLABORATOR_GUIDE.md`** (repo root) — ordered run steps (setup → audit → smoke-test
  one cell → grid → collect), device/memory notes, and the request to keep
  **`docs/worklog_models.md`** (a template) with a highlighted list of what to record for
  the paper (results grid, tokenizer diagnostics, per-class breakdowns esp. provenance,
  config deviations, truncation, compute/env, anomalies).
- **`.gitignore`: `docs/` un-ignored** (so their agent can read the plan/worklogs) and the
  frozen dataset git-tracked.
- **NOT run/verified here** (this env has no torch/GPU): the data loader is tested
  (splits + label ids + unsegment correct); the training scripts are only syntax-checked.
  The collaborator smoke-tests one cell first (guide step 2).
