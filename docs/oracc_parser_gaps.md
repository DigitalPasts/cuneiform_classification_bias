# oracc-parser — upstream-reportable gaps & bugs

Issues found in **`oracc-parser` 0.1.5** while building this study, worth reporting to
the package (repo: `github.com/shaharspencer/oracc-parser`). None currently block us —
each has a local workaround — but they cost real debugging time and some silently affect
data. Kept here so they're easy to find when we open issues / PRs.

> **STATUS 2026-11-18: fixed upstream in oracc-parser 0.1.6** (commit `e37ff59`,
> Zenodo record 24336925), which the corpus is now built with:
> §1 empty-CSV crash, fixed (skipped with a warning; the empty balt CSV is also dropped
> from Zenodo) · §2 city table, fixed (3 rows mapped + lenient lookup; verified our 3
> recovery rules are now redundant) · §3 `to_mask`, fixed · §4 emoji, fixed · §5 genre
> and period fallbacks, fixed (`genre_source`/`period_source`; our 11-class map ships as
> `genre_class`, which agrees with our `genre_norm` on every corpus text; package period
> rules agree with ours on every text) · missing `atae/saab0509`, fixed (adds 142 texts).
> Our local workarounds are kept: they are now no-ops, and `label_mapping` must read the
> RAW catalogue `genre` (`raw_genre`), since the parser's `genre` already falls back.
> The `[study]` merges below remain ours by design.
>
> **Developer-facing version:** [`oracc_parser_report.md`](oracc_parser_report.md)
> (2026-11-17) is the cleaned-up, self-contained report to send upstream, with
> paste-ready table fixes. It also covers the **missing `atae/saab0509` project on
> Zenodo** and offers our **11-class genre merge** (`data/label_maps/genre_mapping.csv`)
> as a reference mapping. The Unicode-level mask/X misalignment (worklog §5) is left out
> of the report on purpose: it's known and intentional upstream. Keep this file as the
> internal tracker.
>
> **Note for the paper:** the package is our infra and is authored by the first author,
> so these fixes are also natural "package validation" material for the companion
> data-journal paper. Keep this list current as we find more.

---

## 1. `parse_project` crashes on a single empty word CSV  — *data-affecting*

**Where:** `io/word_csv.py:289` — `load_word_csvs_from_dir` does
`result[text_id] = load_word_csv(f)` in a loop with no per-file error handling, and
`load_word_csv` (`word_csv.py:254`) calls `pd.read_csv`, which raises
`pandas.errors.EmptyDataError: No columns to parse from file` on an empty CSV.

**Impact:** one 2-byte file (`balt/P365637.csv` in the Zenodo dataset) takes down the
**entire `balt` project** (2,989 texts) when calling `parse_project("balt")`. Silent
unless you check counts — our first full parse produced 40,381 texts / 137 projects
instead of 43,370 / 138.

**Repro:** `parse_project("balt", RunConfig())` → `EmptyDataError`.

**Workaround (ours):** `scripts/build_dataset.py::parse_project_robust` — catch, then
reload file-by-file skipping `EmptyDataError`, into `_parse_from_word_dfs`.

**Suggested fix:** in `load_word_csvs_from_dir`, wrap `load_word_csv(f)` in
try/except `EmptyDataError` (and skip empty/`.empty` frames), matching how
`validate_data.py` already treats genuinely-empty CSVs.

---

## 2. City-mapping table misses common spelling variants → texts lost to "CITY NOT MAPPED YET"  — *data-affecting*

**Where:** `metadata/populate.py:228 _get_city` does an **exact-string** lookup of the
raw catalogue `provenience` in the bundled `raw_provenience → normalized_city` table
(`_build_normalized_cities`). Any variant not an exact key falls through to
`City(city_name="CITY NOT MAPPED YET")` (and logs a per-text ERROR).

**Impact:** real, mappable cities are dropped over spelling/diacritic differences. In our
corpus, **`Babylon (mod. Bābil)` = 276 texts** goes unmapped even though the table already
contains `Babylon`, `Babylon (?)`, `Babylon (Bābili)`, `Bābili (mod. Babylon)` — all →
Babylon. Also `Kish (mod. Tell Ingharra)` unmapped (table has only `Kish (mod. Tell
Uhaimir)`), and `Upi (mod. Opis)` unmapped. *(Correction 2026-11-17: all three raw
strings ARE keys in `provenience.csv` — rows 335–337 — but with a blank
`normalized_city`, so they fall through the same way.)* See `results/unmapped_cities.csv` /
`scripts/unmapped_cities.py`.

**Suggested fix:** add the missing variants to the provenience table, and/or normalize
before lookup (strip/collapse `(mod. …)` parentheticals and diacritics, case-fold). At
minimum, add `Babylon (mod. Bābil) → Babylon`.

---

## 3. `to_mask` flag is always `False` (wrong string compared)  — *latent, currently harmless*

**Where:** `parsing/parse_words.py:35` —
`to_mask = str(row.iloc[3]).lower() == "true" if len(row) > 3 else False`.
The `pos_tags` reference table's mask column holds **`"yes"`/`"no"`**, not
`"true"`/`"false"`, so the comparison is **always `False`**.

**Impact:** currently harmless — masking works because callers pass an explicit
`mask_pos` list rather than relying on this per-row flag. But the flag is dead/misleading
and would bite anyone who trusted it.

**Suggested fix:** compare against `"yes"` (or normalize the column), matching how we
read it in `validate_data.py::build_pos_maps` (`str(r["To mask"]).strip().lower() == "yes"`).

---

## 4. Emoji in `print()` crashes on Windows cp1252 stdout  — *portability*

**Where:** `download/fetch_data.py` prints status lines containing emoji (`📂`, `✅`, `✓`).
On Windows, the default console encoding is cp1252, so the first such `print` raises
`UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f4c2'` and aborts the
run (it killed our first `download_data.py` and first `validate_data.py` runs).

**Workaround (ours):** run everything with `PYTHONUTF8=1` (and scripts call
`sys.stdout.reconfigure(encoding="utf-8")`).

**Suggested fix:** don't emit non-ASCII to stdout by default, or wrap stdout with an
`errors="replace"`/utf-8 writer, or gate emoji behind an encoding check.

---

## 5. Label fields left blank/wrong when a *different* raw catalogue column carries the answer  — *data-affecting*

**Where:** `metadata/populate.py` surfaces exactly one column per target
(`genre`, `period`, and the city derived from `provenience`). When that one column is
empty or unmapped, oracc-parser emits a blank/placeholder even though a sibling
catalogue field (`genres`, `subgenre`, `designation`, `date`, `goal_year`, or a
spelling variant of `provenience`) holds the value. The parser never falls back to
those siblings, so recoverable labels are silently lost.

**Impact (our corpus, `break_t=0.5, ≥20 real tokens` → 13,447 texts).** Recovering
from sibling columns cut the blank-genre count **458 → 56** and eliminated most
blank periods. Because the parser exposes only the primary column, every rule below
had to be applied *downstream* in `scripts/label_mapping.py` keyed on the raw
catalogue, not fixed at parse time.

Below is the **complete set of recovery/merge rules we apply on top of oracc-parser
output**, per target. Rules marked **[gap]** are cases the parser could/should
resolve itself (a sibling column already holds the value); rules marked **[study]**
are editorial merges specific to this paper, listed for completeness. All rules live
in `scripts/label_mapping.py`.

### Provenance  (oracc output: city derived from raw `provenience`)
- **[gap] City-variant recovery** — keyed on raw `provenience`, recovers cities the
  parser leaves as `CITY NOT MAPPED YET` (this is the same defect as §2):
  - `Babylon (mod. Bābil)` → **Babylon**
  - `Upi (mod. Opis)` → **Opis**
  - `Kish (mod. Tell Ingharra)` → **Kish**
- **[study] Uncertain collapse** — parser outputs `{CITY NOT MAPPED YET (leftovers),
  Uncertain, unknown}` → single **`Uncertain`** class.
- **[study] Rare-city cutoff** — a known city needs ≥ 20 texts in-corpus to be its own
  class; smaller → **`Other`**. `Other` + `Uncertain` are excluded from the
  provenance target.

### Genre  (oracc output: `genre` only)
- **[gap] Source fallback** — if `genre` is empty, fall back to `genres`, then
  `subgenre` (`genre_source()`); the effective (source, value) is then looked up in
  the reviewed `results/genre_mapping.csv`. The parser exposes none of this fallback.
- **[gap] Blank recovery from other columns** (`recover_blank_genre()`, for texts with
  no `genre`/`genres`/`subgenre` at all):
  - **Whole-project rule** — every text in the project is one genre:
    - project `asbp-ninmed` (Ashurbanipal medical, Nineveh) → **Scholarly**
    - project `ccpo` (Cuneiform Commentaries Online) → **Scholarly**
  - **Publication rule (project `balt`)** — the leading token of `designation`
    (before the first comma), matched **exactly** (not as a prefix — the catalogue
    contains both `UCP 9/1` and `UCP 9/12`, and both `GCCI 1` and `GCCI 2`):
    - `VS 3` → **Legal**   ·   `AnOr 08` → **Legal**
    - `GCCI 1` → **Administrative**   ·   `UCP 9/1` → **Administrative**   ·   `YOS 17` → **Administrative**
  - *Not recovered (still blank in balt):* `TMH 02-3` (23), `Nbk 079` (1), `GCCI 2`
    (1), `UCP 9/12` (1) — no rule given for these.
- **[study] Merge to ~12 classes** — via the hand-reviewed `results/genre_mapping.csv`
  (case-dupes, Letter/astronomical/legal hierarchies, etc.).

### Period  (oracc output: `period` only)
- **[gap] Blank rescue from other columns** (`normalize_period()`, when `period` is
  empty):
  - raw `date` == `"7th century BC"` → **Neo-Assyrian** (108 asbp texts)
  - `goal_year` present (Seleucid-Era; adsd-adart6 goal-year texts) → **Hellenistic**
    (coarse: goal year ≈ predicted, not composition, year)
- **[gap] Case normalization** — parser emits `achaemenid`/`hellenistic` lowercased →
  **Achaemenid** / **Hellenistic**.
- **[study] Late-period merge** — `Seleucid` → **Hellenistic** (overlapping ranges).
- **[study] Rare-period cutoff** — period needs ≥ 20 texts to be its own class; smaller
  → **`Other`**. `Other` + `Uncertain` + `First Millennium` excluded from the target.

**Suggested fix (upstream):** at minimum, have `metadata/populate.py` fall back to the
sibling columns before emitting a blank — `genres`/`subgenre` for genre, `date`/`goal_year`
for period — and fold the `provenience` spelling variants into the city table (§2). The
`[study]` merges are correctly left to downstream consumers, but the `[gap]` fallbacks
lose data no downstream consumer can recover without re-reading the raw catalogue.
