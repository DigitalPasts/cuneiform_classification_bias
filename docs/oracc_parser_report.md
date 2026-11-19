# oracc-parser: bug report, missing data and mapping fixes

These issues came up while we built a ~13.4k-text classification corpus from the
oracc-parser Zenodo data (genre / provenance / period over the four word levels). For
each one we give the location, the impact we measured, a repro, and a suggested fix.
Where the fix is a change to a bundled reference table, the corrected rows are included
inline and can be pasted straight into the CSV.

**Checked against:** `oracc-parser` 0.1.5 (PyPI). GitHub `main` as of 2026-11-17
(last commit 2026-07-06) is byte-identical for every file cited below. Zenodo
record [`20625379`](https://zenodo.org/records/20625379) (2026-06-10, the latest
version and the URL hard-coded in `settings.py`).

## Summary

| # | Issue | Type | Fix size |
|---|---|---|---|
| 1 | Project `atae/saab0509` (142 texts) is missing from the Zenodo dataset | data missing | metadata 1-char fix + rebuild |
| 2 | `parse_project` crashes on one empty word CSV, so the whole project is lost | data-affecting crash | try/except |
| 3 | `provenience.csv` has unmapped rows for real cities, which become `CITY NOT MAPPED YET` | data-affecting | 3 table rows |
| 4 | Genre/period left blank when a sibling catalogue column holds the value | data-affecting | fallback logic |
| 5 | `period_mapping.csv` canonical names `achaemenid` / `hellenistic` are lowercase | output inconsistency | 2 table rows |
| 6 | Raw genre strings come out with case/whitespace duplicates | suggestion | optional normalization |
| 7 | Reference mapping: our merge of 251 raw genre values into 11 classes | offered mapping | optional table |
| 8 | `to_mask` flag in the POS table is always `False` | latent bug | 1 line |
| 9 | Emoji in `print()` crashes on Windows consoles | portability | small |
| 10 | Project id uses `-` on disk but `/` in parsed output | consistency note | docs or normalize |

---

## 1. Project `atae/saab0509` is missing from the Zenodo dataset

**What's missing:** *ATAE: Private Neo-Assyrian Archives in the Vorderasiatisches
Museum* (`atae/saab0509`, Akkadian). It is listed in the bundled
`enriched_data/projects_metadata.csv` (row 40) with `Is_Text_Folder_Empty = no`, but it
is absent from all three places on Zenodo record 20625379:

| Zenodo file | atae contents | `saab0509` present? |
|---|---|---|
| `atae.zip` (word CSVs) | 22 `atae-*` sub-project folders | no |
| `catalogues.zip` | 22 `atae-*.csv` catalogues (138 total) | no |
| `oracc_jsonzip_all.zip` | 22 `jsonzip/atae-*.zip` | no |

ORACC itself still serves the project: on 2026-11-17,
`http://oracc.museum.upenn.edu/json/atae-saab0509.zip` returned 200 with a 1.4 MB
zip (`atae/saab0509/catalogue.json` with 144 members and 142 `corpusjson` texts).
So the data exists upstream and was dropped somewhere in the dataset build.

**Likely cause:** in `projects_metadata.csv` this is the **only** row whose
`Project_Name` has a trailing slash:

```
ATAE: Private Neo-Assyrian Archives in the Vorderasiatisches Museum,https://oracc.museum.upenn.edu/atae/saab0509/,atae/saab0509/,Akkadian,no,no,14/05/2025
```

`download/oracc_download.py::download_zip` strips the slash when it builds the URL
(line 37, `project.strip('/')`), but not when it builds the filename (line 38,
`project.replace("/", "-")`), so the zip is saved as **`atae-saab0509-.zip`**.
Any later step that expects `atae-saab0509` will not find it. We can't see the
dataset-build script, so please confirm this is where it was lost.

**Suggested fix:**
1. Change the row to `atae/saab0509` (no trailing slash).
2. Normalize defensively in `download_zip`: use `project = project.strip("/")` once,
   before building both the URL and the filename.
3. Rebuild and re-upload `atae.zip`, `catalogues.zip` and `oracc_jsonzip_all.zip`.
4. Optionally, add a build-time check that every `projects_metadata.csv` row with
   `Is_Text_Folder_Empty = no` produced a catalogue and a word-CSV folder.

*Related, probably intentional:* `oracc_jsonzip_all.zip` has three JSON zips with no
catalogue or word CSVs (`aemw` as an umbrella, plus `ckst` and `etcsri`, which are
Sumerian). We assume they are excluded on purpose; please confirm.

---

## 2. `parse_project` crashes on a single empty word CSV

**Where:** `io/word_csv.py`, `load_word_csvs_from_dir` (lines 287–289) calls
`load_word_csv(f)` for each file with no per-file error handling. `load_word_csv`
calls `pd.read_csv`, which raises `pandas.errors.EmptyDataError: No columns to parse
from file` on an empty CSV.

**Impact:** `balt/P365637.csv` in the Zenodo `balt.zip` is a 2-byte file. It takes
down the **entire `balt` project (2,989 texts)**. The failure is easy to miss: a full
parse returned 40,381 texts / 137 projects instead of 43,370 / 138.

**Repro:** `parse_project("balt", RunConfig())` raises `EmptyDataError`.

**Suggested fix:** wrap `load_word_csv(f)` in `try/except pandas.errors.EmptyDataError`
(and skip frames that load as empty), logging a warning with the file name.

---

## 3. City table: real cities left unmapped, so texts become `CITY NOT MAPPED YET`

**Where:** `metadata/populate.py::_get_city` (line 228) does an exact-string lookup of
the raw catalogue `provenience` in `enriched_data/provenience.csv`. Rows 335–337 of
that table already contain these three raw values, but their `normalized_city` is
blank, so they fall through to `CITY NOT MAPPED YET`:

```
Babylon (mod. Bābil),,,,,
Kish (mod. Tell Ingharra),,,,,
Upi (mod. Opis),,,,,
```

**Impact:** `Babylon (mod. Bābil)` alone accounts for **276 texts** in our data, even
though the table maps `Babylon`, `Babylon (?)`, `Babylon (Bābili)` and
`Bābili (mod. Babylon)` to Babylon. A per-text ERROR is also logged for each.

**Corrected rows** (replace rows 335–337). The Babylon and Kish values are copied from
the existing `Babylon` and `Kish` rows of the same table. Opis has no existing row, so
its Pleiades fields are left for you to fill.

```csv
raw_provenience,normalized_city,pleiades_id,pleiades_title,lat,lon
Babylon (mod. Bābil),Babylon,893951,Babylon,32.53729695,44.42497815
Kish (mod. Tell Ingharra),Kish,894028,Kish,32.5460878,44.59316393333333
Upi (mod. Opis),Opis,,,,
```

**Suggested further fix:** normalize before the lookup (case-fold, collapse whitespace,
strip diacritics, and try again without a `(mod. …)` parenthetical) so new spelling
variants don't need their own rows. The table currently has 25 rows with a blank
`normalized_city`. Most are legitimately regions (`Babylonia`, `Assyria`, …), but
it's worth one pass to check for other real cities.

---

## 4. Genre / period left blank when a sibling catalogue column holds the value

**Where:** `metadata/populate.py` fills each target from exactly one catalogue column
(`genre` → genre, `period` → period). When that column is empty, the output is blank,
even when another column in the same catalogue row has the answer. A downstream user
can only recover these by re-reading the raw catalogues.

**Impact (our 13,447-text corpus):** applying the fallbacks below reduced blank genres
from **458 to 56** and removed most blank periods.

**Suggested fallbacks (general, apply to any project):**

| Target | If primary column is empty, use | Notes |
|---|---|---|
| genre | `genres`, then `subgenre` | in that order |
| period | `date` = `7th century BC` → `Neo-Assyrian` | 108 texts in `asbp` |
| period | `goal_year` non-empty → `Hellenistic` | `adsd/adart6` goal-year texts. Coarse: the goal year is a predicted year, not the composition year |

**Optional catalogue-level rules (our editorial judgments, offered in case they're
useful):** these cover texts with no `genre`, `genres` or `subgenre` at all.

```csv
scope,match_on,match_value,genre
project,project,asbp/ninmed,Scholarly
project,project,ccpo,Scholarly
publication,balt designation (leading token before first comma; exact match),VS 3,Legal
publication,balt designation (leading token before first comma; exact match),AnOr 08,Legal
publication,balt designation (leading token before first comma; exact match),GCCI 1,Administrative
publication,balt designation (leading token before first comma; exact match),UCP 9/1,Administrative
publication,balt designation (leading token before first comma; exact match),YOS 17,Administrative
```

Use an exact match, not a prefix match: the `balt` catalogue contains both `UCP 9/1` and
`UCP 9/12`, and both `GCCI 1` and `GCCI 2`. Still blank in `balt` after these rules:
`TMH 02-3` (23 texts), `Nbk 079`, `GCCI 2` and `UCP 9/12` (1 each).

---

## 5. `period_mapping.csv`: two canonical names are lowercase

**Where:** `_get_period` matches case-insensitively, then returns the **canonical name
from the CSV**. That's the right design, but two rows store their canonical name in
lowercase, so every Achaemenid and Hellenistic text is output as `achaemenid` /
`hellenistic`, while every other period is title-cased.

**Corrected rows** (replace rows 20–21):

```csv
period_name,start_year,end_year
Achaemenid,-547,-331
Hellenistic,-323,-63
```

*Minor:* `uncertain` (last row) duplicates `Uncertain`. It's never reached because
matching is case-insensitive and the first row wins, so it can be deleted.

---

## 6. Raw genre strings have case / whitespace duplicates (suggestion)

`genre` / `genres` / `subgenre` are passed through verbatim, so the same label shows up
in several spellings across projects. In our corpus (count of texts per spelling):

```csv
column,variants
genre,Administrative (1347) | administrative (51)
genre,Administrative Record (312) | administrative record (6)
genre,Letter (344) | letter (267)
genre,Royal Inscription (1119) | royal inscription (1)
subgenre,Diplomatic letter (9) | diplomatic letter (4)
subgenre,Disbursement (2) | disbursement (4)
subgenre,Document + envelope (2) | Document  + envelope (2)   [double space]
subgenre,Letter report (26) | letter report (1)
subgenre,Note on receipt (1) | note on receipt (2)
subgenre,Private Letter (3) | Private letter (2)
subgenre,Šulmānu (1) | šulmānu (19)
```

**Suggestion:** keep the raw value, but also expose a normalized one: whitespace
collapsed, with case unified using a canonical spelling per value (e.g. the most
frequent one). The mapping in §7 already folds all of these variants together.

---

## 7. Reference mapping: our merge of raw genre values into 11 classes

This is not a bug. It is the editorial mapping we used to turn the raw genre strings
into a coarse classification target, offered in case it's useful as a seed for a
normalized genre field (e.g. a `genre_class` column next to the raw value).

**How it's keyed:** each text's effective raw value is the first non-empty of
`genre` → `genres` → `subgenre` (the fallback in §4). The lookup key is the pair
(source column, raw value), because the same string can mean different things in
different columns. The table covers **251 distinct (column, value) pairs**, and
every raw value in our corpus is mapped.

**The 11 classes** (text counts are for our final 13,447-text corpus, after the §4
blank recovery):

| Class | Texts | Raw values merged | Most frequent raw values |
|---|---:|---:|---|
| Legal | 3,600 | 75 | `Legal`, `Legal Transaction`, `Loan of lead`, `Loan of barley` |
| Administrative | 2,945 | 61 | `Administrative`, `Note`, `Administrative Record`, `List` |
| Letter | 2,908 | 23 | `Administrative Letter`, `Letter`, `Scholarly Letter`, `letter` |
| Royal Inscription | 1,338 | 10 | `Royal Inscription`, `Royal document`, `Funerary Inscription`, `Dedication Inscription` |
| Astronomical | 1,086 | 6 | `Astronomical Diary`, `Astrological Report`, `Goal-year text`, `planetary text` |
| Scholarly | 754 | 31 | `Omen`, `Extispicy Report`, `Commentary`, `Extispicy Query` |
| Ritual/Incantation | 267 | 10 | `Ritual`, `Incantation-Ritual`, `Royal Ritual`, `Prayer/Incantation` |
| Literary | 192 | 4 | `Literary`, `Literary Work`, `Epic Tiglath-Pileser I` |
| Lexical | 86 | 11 | `Lexical`, `Diri = atru`, `Ea A = nâqu`, `Abul = abullu` |
| Treaty | 84 | 4 | `Treaty`, `Treaty?` |
| Laws | 84 | 8 | `Laws`, `Grant`, `Decree`, `Edict` |
| *Uncertain* (excluded from the target) | 47 | 8 | `Fragment`, `Votive Donation`, `Historical`, `Uncertain`, `Itinerary`, `Instruction`, `plan`, `Official or display` |

**What the merge does:**
- folds case and whitespace duplicates (§6) into one value;
- collapses fine-grained subtypes into their parent class: letter subtypes
  (e.g. letter reports, diplomatic and private letters) → Letter; astronomical diaries,
  goal-year, planetary and lunar texts, and astrological reports → Astronomical;
  contracts, loans, sales and
  similar → Legal; lists, receipts, notes and accounts → Administrative;
- sends raw values that are too vague or mixed to classify (`Fragment`, `Historical`,
  `Votive Donation`, `Uncertain`, …) to `Uncertain`, which we exclude from the target.

Class boundaries reflect our study design (e.g. keeping `Laws` and `Treaty` separate
from `Legal`, and `Royal Inscription` separate from `Literary`), so please treat this as
a reference rather than a proposed canonical scheme.

<details>
<summary>Full mapping (251 rows, CSV)</summary>

`n_texts` counts texts carrying that raw value when the map was drafted, before the
§4 blank recovery, so the column doesn't sum to the class totals above.

```csv
source,raw_value,n_texts,genre_class
genre,Legal,1698,Legal
genre,Legal Transaction,927,Legal
genres,Legal,182,Legal
subgenre,Loan of lead,50,Legal
subgenre,Loan of barley,49,Legal
subgenre,Work contract,31,Legal
subgenre,Loan,23,Legal
subgenre,šulmānu,19,Legal
subgenre,Purchase,18,Legal
subgenre,Contract,10,Legal
subgenre,Obligation,10,Legal
subgenre,Adoption,7,Legal
subgenre,Purchase of a slave,7,Legal
subgenre,Transaction,7,Legal
subgenre,Purchase of land,5,Legal
subgenre,Testament,5,Legal
subgenre,Work contract?,5,Legal
subgenre,Loan of silver,4,Legal
subgenre,Loan?,4,Legal
subgenre,Debt-note,3,Legal
subgenre,Division of inheritance,3,Legal
subgenre,Loan of lead and barley,3,Legal
subgenre,Exchange,2,Legal
subgenre,Gift,2,Legal
subgenre,Land sale,2,Legal
subgenre,Legal document,2,Legal
subgenre,Loan of a sheep,2,Legal
subgenre,Purchase of slave + envelope,2,Legal
subgenre,Sale of land,2,Legal
subgenre,Work-contract,2,Legal
genre,Gift,1,Legal
subgenre,Adoption(?),1,Legal
subgenre,Barley loan,1,Legal
subgenre,Change in contract,1,Legal
subgenre,Collection of loans,1,Legal
subgenre,Contract for barley,1,Legal
subgenre,Contract for lead,1,Legal
subgenre,Contract of cultivation of state land,1,Legal
subgenre,Debt,1,Legal
subgenre,Debt statement,1,Legal
subgenre,Division of inheritance?,1,Legal
subgenre,Division of inheritence,1,Legal
subgenre,Document on marriage,1,Legal
subgenre,Juridical Text,1,Legal
subgenre,Land sale+envelope,1,Legal
subgenre,Lien,1,Legal
subgenre,Loan ?,1,Legal
subgenre,Loan of gold,1,Legal
subgenre,Loan of lead + envelope,1,Legal
subgenre,Loan of oil and wool,1,Legal
subgenre,Loan of onions,1,Legal
subgenre,Loan of sheep,1,Legal
subgenre,Loan of silver and barley,1,Legal
subgenre,Loan of wool,1,Legal
subgenre,Manumission,1,Legal
subgenre,Marriage contract,1,Legal
subgenre,Mixed loan,1,Legal
subgenre,Note on gift,1,Legal
subgenre,Note on loans,1,Legal
subgenre,Note on loans?,1,Legal
subgenre,Ransom,1,Legal
subgenre,Release,1,Legal
subgenre,Sale of real estate,1,Legal
subgenre,Security for a loan,1,Legal
subgenre,Slave redemption,1,Legal
subgenre,Transfer,1,Legal
subgenre,Selfdedication,1,Legal
subgenre,Testimony,1,Legal
subgenre,Testimony?,1,Legal
subgenre,Šulmānu,1,Legal
subgenre,šulmānu(?),1,Legal
subgenre,List of loans?,1,Legal
subgenre,Loan of madder(?),1,Legal
subgenre,Loan of šarbu,1,Legal
subgenre,Sale?,1,Legal
genre,Administrative,1347,Administrative
subgenre,Note,340,Administrative
genres,Administrative,325,Administrative
genre,Administrative Record,312,Administrative
subgenre,List,274,Administrative
subgenre,Document,67,Administrative
subgenre,Receipt,60,Administrative
genre,administrative,51,Administrative
subgenre,Disposition,40,Administrative
subgenre,Delivery,37,Administrative
subgenre,Table,36,Administrative
subgenre,Account,8,Administrative
genre,Receipt,6,Administrative
genre,administrative record,6,Administrative
subgenre,Collection,6,Administrative
subgenre,Receipt for lead,4,Administrative
subgenre,Receipt?,4,Administrative
subgenre,disbursement,4,Administrative
subgenre,Memorandum,3,Administrative
subgenre,Protocol,3,Administrative
subgenre,Receipt for barley,3,Administrative
subgenre,Note on offerings,3,Administrative
subgenre,Disbursement,2,Administrative
subgenre,"Document  + envelope",2,Administrative
subgenre,Document + envelope,2,Administrative
subgenre,Envelope,2,Administrative
subgenre,Envelope(?),2,Administrative
subgenre,Inventory,2,Administrative
subgenre,Label,2,Administrative
subgenre,Note on use,2,Administrative
subgenre,Receipt + envelope,2,Administrative
subgenre,note on receipt,2,Administrative
subgenre,Delivery?,2,Administrative
subgenre,List of deliveries,2,Administrative
genres,Receipt,1,Administrative
subgenre,Account?,1,Administrative
subgenre,Allocation,1,Administrative
subgenre,Cencus list of fields(?),1,Administrative
subgenre,Census list of buildings,1,Administrative
subgenre,Disposition for work,1,Administrative
subgenre,Distribution agency,1,Administrative
subgenre,List + envelope,1,Administrative
subgenre,List of priests,1,Administrative
subgenre,Lists,1,Administrative
subgenre,Note + envelope,1,Administrative
subgenre,Note on partial payment,1,Administrative
subgenre,Note on receipt,1,Administrative
subgenre,Note on receipt?,1,Administrative
subgenre,Note?,1,Administrative
subgenre,Order for collecting barley,1,Administrative
subgenre,Partial payment,1,Administrative
subgenre,Partial receipt,1,Administrative
subgenre,Payment of customs,1,Administrative
subgenre,Receipt for šarbu,1,Administrative
subgenre,Receipt(?),1,Administrative
subgenre,Record of barley allocations,1,Administrative
subgenre,Reimbursement,1,Administrative
subgenre,Work assignment,1,Administrative
subgenre,Duplicate of T 96-017,1,Administrative
subgenre,Calendar,1,Administrative
subgenre,List of tribute,1,Administrative
genre,Administrative Letter,865,Letter
genre,Letter,344,Letter
genre,Scholarly Letter,270,Letter
genre,letter,267,Letter
genres,Letter,223,Letter
genre,Priestly Letter,129,Letter
subgenre,Letter order,66,Letter
subgenre,Letter report,26,Letter
subgenre,Diplomatic letter,9,Letter
subgenre,Summon,7,Letter
subgenre,Letter order + envelope,5,Letter
subgenre,diplomatic letter,4,Letter
subgenre,Letter,3,Letter
subgenre,Private Letter,3,Letter
subgenre,Private letter,2,Letter
subgenre,Historic letter,1,Letter
subgenre,Letter fragment,1,Letter
subgenre,Letter order(?),1,Letter
subgenre,Letter report + envelope,1,Letter
subgenre,Letter report(?),1,Letter
subgenre,Letter(?),1,Letter
subgenre,letter report,1,Letter
subgenre,Report,1,Letter
genre,Royal Inscription,1119,Royal Inscription
subgenre,Royal document,9,Royal Inscription
subgenre,Funerary Inscription,4,Royal Inscription
subgenre,Dedication Inscription,3,Royal Inscription
genre,Building Inscription,2,Royal Inscription
subgenre,Monumental,2,Royal Inscription
subgenre,Royal inscription,2,Royal Inscription
genre,Royal/Monumental,1,Royal Inscription
genre,royal inscription,1,Royal Inscription
subgenre,Monumental Inscription,1,Royal Inscription
genre,Astronomical Diary,396,Astronomical
genre,Astrological Report,356,Astronomical
genre,Goal-year text,157,Astronomical
genre,planetary text,51,Astronomical
genre,lunar text,46,Astronomical
genre,Astronomical,24,Astronomical
genre,Omen,82,Scholarly
genre,Extispicy Report,36,Scholarly
genres,Commentary,32,Scholarly
genre,Extispicy Query,27,Scholarly
genres,Divination,17,Scholarly
genre,technical procedure,16,Scholarly
genre,Medical,14,Scholarly
genre,Scholarly,13,Scholarly
genre,Eponym List,12,Scholarly
genre,Hemerological,12,Scholarly
subgenre,Hippology,12,Scholarly
subgenre,Perfume recipe,9,Scholarly
genre,Astrological,7,Scholarly
genre,Mathematical,6,Scholarly
subgenre,Note on delivery,5,Scholarly
genre,Metrological,5,Scholarly
genre,Prophecy,5,Scholarly
subgenre,Chronicle,4,Scholarly
subgenre,Delivery note,4,Scholarly
subgenre,Extispicy,4,Scholarly
genre,scholarly work,3,Scholarly
genres,Scholarly or scientific,3,Scholarly
genre,Eponym Chronicle,2,Scholarly
genre,Scholarly or scientific,2,Scholarly
subgenre,Hippology commentary,2,Scholarly
subgenre,ana ittišu,2,Scholarly
genre,School,2,Scholarly
subgenre,Therapeutic + incantation,1,Scholarly
subgenre,Colophon,1,Scholarly
subgenre,Glass Recipe,1,Scholarly
subgenre,List of eponyms,1,Scholarly
genre,Ritual,53,Ritual/Incantation
genre,Incantation-Ritual,49,Ritual/Incantation
genre,Royal Ritual,21,Ritual/Incantation
genre,Prayer/Incantation,20,Ritual/Incantation
genre,Hymn-Prayer,11,Ritual/Incantation
subgenre,Ritual,10,Ritual/Incantation
subgenre,Incantation,2,Ritual/Incantation
genres,Prayer,1,Ritual/Incantation
subgenre,Ritual for the selection of eponym,1,Ritual/Incantation
subgenre,Prayer,1,Ritual/Incantation
genre,Literary,105,Literary
genre,Literary Work,21,Literary
genres,Literary,12,Literary
subgenre,Epic Tiglath-Pileser I,1,Literary
genre,Lexical,66,Lexical
subgenre,Diri = atru,2,Lexical
subgenre,Ea A = nâqu,2,Lexical
subgenre,Abul = abullu,1,Lexical
subgenre,Erim-ḫuš = anantu,1,Lexical
subgenre,Godlist,1,Lexical
subgenre,Izi = išātu,1,Lexical
subgenre,Lexical List,1,Lexical
subgenre,Sign list of measures,1,Lexical
subgenre,UR₅.RA = ḫubullu,1,Lexical
genres,Lexical,1,Lexical
genres,Treaty,63,Treaty
genre,Treaty,4,Treaty
subgenre,Treaty,1,Treaty
subgenre,Treaty?,1,Treaty
subgenre,Laws,13,Laws
genre,Grant,9,Laws
genre,Decree,5,Laws
subgenre,Edict,4,Laws
subgenre,Decree,3,Laws
genre,Appointment,1,Laws
subgenre,Edict?,1,Laws
subgenre,Partial duplicate of MAL B,1,Laws
subgenre,Fragment,14,Uncertain
genre,Votive Donation,8,Uncertain
genre,Historical,5,Uncertain
genre,Uncertain,5,Uncertain
subgenre,Itinerary,3,Uncertain
subgenre,Instruction,1,Uncertain
genre,plan,1,Uncertain
genre,Official or display,1,Uncertain
```

</details>

---

## 8. `to_mask` flag is always `False`

**Where:** `parsing/parse_words.py:35`:
`to_mask=str(row.iloc[3]).lower() == "true" if len(row) > 3 else False`.
The `pos_tags.csv` mask column holds `"yes"` / `"no"`, so this is always `False`.

**Impact:** currently harmless, because masking is driven by the explicit `mask_pos`
list. But the per-row flag is dead and would mislead anyone who relies on it.

**Fix:** compare against `"yes"` (e.g. `str(row.iloc[3]).strip().lower() == "yes"`).

---

## 9. Emoji in `print()` crashes on Windows

**Where:** `download/fetch_data.py` prints status lines with emoji (`📂`, `✅`, `✓`;
7 occurrences). The default Windows console encoding is cp1252, so the first such print
raises `UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f4c2'` and
aborts the download.

**Workaround for users:** set `PYTHONUTF8=1`.

**Fix:** use ASCII status markers, or log through `logging`, or reconfigure stdout with
`errors="replace"`.

---

## 10. Project id separator differs between disk and parsed output (note)

On disk (Zenodo folders, catalogue filenames) project ids use dashes (`riao-ria1`),
while parsed records use slashes (`riao/ria1`). This is not a bug, but anyone joining
the catalogues or word-CSV folders against parsed output has to convert `/` to `-`.
A sentence in the docs, or a `project_slug` field on each record, would save users
some time.
