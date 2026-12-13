"""
Label normalization / merge rules for the classification targets.

Post-processes oracc-parser's metadata output into the merged label classes the
experiments use. One place for every hand-curated merge decision, so the dataset is
reproducible and the rules are reviewable. Import `add_normalized_labels(df)` from
`build_dataset.py` once the maps are settled; run this file directly to emit a
review CSV of the current provenance classes.

    PYTHONUTF8=1 python scripts/corpus/label_mapping.py            # chosen dataset -> data/label_review/provenance_cities.csv
    PYTHONUTF8=1 python scripts/corpus/label_mapping.py -b 1.0 -c 0.8 -m 10

Extend the GENRE and PERIOD sections below as those maps are decided.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import pandas as pd

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
DATA = REPO_ROOT / "data"
CENSUS_CSV = DATA / "census" / "data_validation_per_text.csv"

# census coverage-column prefix per level
LEVEL_TAG = {"norm": "nm", "lemma": "lm", "translit": "tl"}

# ===========================================================================
# PROVENANCE
# ===========================================================================

# (a) City recovery — real cities oracc-parser leaves as "CITY NOT MAPPED YET"
#     because its city table lacks these exact raw-`provenience` spellings
#     (see docs/oracc_parser_gaps.md #2). Keyed on the RAW catalogue string,
#     since oracc-parser's *output* for all of them is the same placeholder.
PROVENANCE_RECOVERY: dict[str, str] = {
    "Babylon (mod. Bābil)": "Babylon",
    "Upi (mod. Opis)": "Opis",
    "Kish (mod. Tell Ingharra)": "Kish",
}

# (b) Uncertain collapse — oracc-parser *output* values folded into one class.
#     "CITY NOT MAPPED YET" here = the leftovers after (a): regions/multi-site/
#     genuinely unknown provenances we are not recovering for now.
PROVENANCE_PLACEHOLDER = "CITY NOT MAPPED YET"
# (a2) One site under two names (added 2026-12-13 after the hard-text review and the
#      Pleiades/CDLI audit, scripts/labels/provenance_audit.py). Different projects spell
#      the catalogue entry differently and oracc-parser's city table maps the spellings to
#      different cities; these share a Pleiades id (or the coordinates of one mound).
#      Applied to the parser's city output, before the rare-city cutoff.
PROVENANCE_SAME_SITE: dict[str, str] = {
    "Tell Billa": "Šibaniba",            # 'Tell Billa (Šibaniba)' vs 'Šibaniba (mod. Tell Billa)'; Pleiades 237391811
    "Cutha": "Kutha",                    # 'Cutha' vs 'Kutha (mod. Tell Ibrahim)'; Pleiades 893977
    "Tell Fakhariyah": "Tell Fekheriye", # same mound (0 km); both under the 20-text cutoff
}

# (a3) Tell Khaiber (added 2026-12-13, CDLI provenience audit,
#      scripts/labels/provenance_audit_cdli.py). The Ur Region Archaeology Project (urap)
#      gives excavation units as provenience ('TK1 Room 300-N', ...); oracc-parser maps them
#      to Ur, but they are from Tell Khaiber, a separate site ~20 km from Ur (CDLI:
#      'uncertain (mod. Tell Khaiber)'). Keyed on the raw string.
PROVENANCE_TELL_KHAIBER_PREFIX = "TK1 "

PROVENANCE_UNCERTAIN: set[str] = {
    PROVENANCE_PLACEHOLDER, "Uncertain", "uncertain", "unknown", "Unknown",
}
UNCERTAIN_LABEL = "Uncertain"

# (c) Rare-city cutoff (decided Session 3): a known city needs at least this many
#     texts *in the corpus* to be its own class; smaller ones fold into `Other`.
#     `Other` and `Uncertain` are the two "non-city" buckets — kept in the dataset
#     (they still carry genre/period labels) but BOTH excluded from the provenance
#     classification task itself. Cutoff is PROVISIONAL — revisit after the
#     NB/LogReg baselines show how hard provenance is.
PROVENANCE_MIN_TEXTS = 20
PROVENANCE_RARE_LABEL = "Other"
# Buckets dropped when building the provenance classification target:
PROVENANCE_NON_CITY = {UNCERTAIN_LABEL, PROVENANCE_RARE_LABEL}


def normalize_provenance(oracc_city: str, raw_provenience: str = "") -> str:
    """Map (oracc-parser city output, raw catalogue provenience) -> merged class.

    Order matters: recover specific cities first (from the raw string), then
    collapse the uncertain/unmapped bucket, else keep oracc-parser's city. The
    rare-city cutoff is applied separately (see `apply_provenance_rare_merge`)
    because it depends on corpus-wide counts, not a single string.
    """
    city = (oracc_city or "").strip()
    raw = (raw_provenience or "").strip()
    if raw in PROVENANCE_RECOVERY:
        return PROVENANCE_RECOVERY[raw]
    if raw.startswith(PROVENANCE_TELL_KHAIBER_PREFIX):
        return "Tell Khaiber"
    if city in PROVENANCE_UNCERTAIN:
        return UNCERTAIN_LABEL
    return PROVENANCE_SAME_SITE.get(city, city)


def apply_provenance_rare_merge(df: pd.DataFrame,
                                min_texts: int = PROVENANCE_MIN_TEXTS,
                                col: str = "provenance_norm") -> pd.DataFrame:
    """Fold known cities with < `min_texts` texts into PROVENANCE_RARE_LABEL.

    `Uncertain` and `Other` are never folded. Counts are taken on the passed df,
    so pass the corpus you intend to model.
    """
    df = df.copy()
    counts = df[col].value_counts()
    rare = {c for c, n in counts.items()
            if n < min_texts and c not in PROVENANCE_NON_CITY}
    df.loc[df[col].isin(rare), col] = PROVENANCE_RARE_LABEL
    return df


# ===========================================================================
# GENRE
# ===========================================================================
# The genre class of a text = its effective raw value (genre -> genres fallback ->
# subgenre fallback) looked up in the hand-reviewed medium map. That single CSV
# encodes BOTH the blank recovery and the merge to ~12 classes; edit the CSV, not
# code. `genre_mapping.csv` is user-owned — this module only reads it.
GENRE_MAP_CSV = DATA / "label_maps" / "genre_mapping.csv"
GENRE_UNMAPPED = "«UNMAPPED»"  # sentinel prefix for a raw value not in the CSV
_genre_map: dict[tuple[str, str], str] | None = None


def _load_genre_map() -> dict[tuple[str, str], str]:
    """(source, raw_value) -> merged category, from the reviewed CSV."""
    global _genre_map
    if _genre_map is None:
        if not GENRE_MAP_CSV.exists():
            raise FileNotFoundError(
                f"{GENRE_MAP_CSV} missing — run genre_recovery.py to draft it, then review.")
        m = pd.read_csv(GENRE_MAP_CSV, dtype=str, keep_default_na=False)
        _genre_map = {(r["source"], r["raw_value"]): r["suggested_category"].strip()
                      for _, r in m.iterrows()}
    return _genre_map


def genre_source(genre: str, genres: str = "", subgenre: str = "") -> tuple[str, str]:
    """Effective (source, raw_value): genre -> genres -> subgenre -> (none, '')."""
    g, gs, sg = (genre or "").strip(), (genres or "").strip(), (subgenre or "").strip()
    if g:
        return ("genre", g)
    if gs:
        return ("genres", gs)
    if sg:
        return ("subgenre", sg)
    return ("none", "")


def normalize_genre(genre: str, genres: str = "", subgenre: str = "") -> str:
    """Merged genre class for a text. Blank if no genre source; the raw value
    tagged with GENRE_UNMAPPED if it isn't in the reviewed CSV (so new values the
    added texts introduce are visible instead of silently dropped)."""
    src, val = genre_source(genre, genres, subgenre)
    if src == "none":
        return ""
    m = _load_genre_map()
    return m.get((src, val), f"{GENRE_UNMAPPED}:{src}:{val}")


# --- Blank-genre recovery from OTHER catalogue columns (decided Session 4) ---
# Some texts carry no genre/genres/subgenre at all (genre_source -> "none"), so
# normalize_genre returns "". The genre is still recoverable from other raw
# catalogue fields that oracc-parser does not fold into `genre`. Applied only to
# rows that are still blank after the genre map (see `recover_blank_genre`).
#
#   (a) Whole-project rule — every text in these projects is one genre:
GENRE_PROJECT_RECOVERY: dict[str, str] = {
    "asbp-ninmed": "Scholarly",   # Ashurbanipal medical corpus (Nineveh)
    "ccpo": "Scholarly",          # Cuneiform Commentaries (Online) — all scholarly
}
#   (b) balt — the publication (leading token of `designation`, before the first
#       comma) fixes the genre. EXACT token match, not prefix: the catalogue
#       contains both "UCP 9/1" and "UCP 9/12", and both "GCCI 1" and "GCCI 2",
#       and only the first of each pair is specified below.
#       (User spec said "AnOr 8"; the catalogue spells that volume "AnOr 08".)
GENRE_DESIGNATION_RECOVERY: dict[str, str] = {
    "VS 3": "Legal",             # Vorderasiatische Schriftdenkmäler 3
    "AnOr 08": "Legal",          # Analecta Orientalia 8
    "GCCI 1": "Administrative",  # Goucher College Cuneiform Inscriptions 1
    "UCP 9/1": "Administrative", # Univ. of California Publications 9/1
    "YOS 17": "Administrative",  # Yale Oriental Series 17
}


def _publication(designation: str) -> str:
    """Leading publication token of a designation: 'VS 3, 001' -> 'VS 3'."""
    return (designation or "").split(",")[0].strip()


def recover_blank_genre(project: str, designation: str = "") -> str:
    """Genre for a text with no genre/genres/subgenre, from project or
    publication. Returns "" if not recoverable (keep the text blank)."""
    proj = (project or "").strip().replace("/", "-")
    if proj in GENRE_PROJECT_RECOVERY:
        return GENRE_PROJECT_RECOVERY[proj]
    return GENRE_DESIGNATION_RECOVERY.get(_publication(designation), "")


# ===========================================================================
# PERIOD
# ===========================================================================
# Cosmetic case fix (oracc-parser emits these two lowercased):
PERIOD_CASE = {"achaemenid": "Achaemenid", "hellenistic": "Hellenistic"}
# Merge overlapping late periods: Seleucid ⊂ Hellenistic (user, Session 3).
# `Unknown` is not a period: fold it into `Uncertain` (a non-target bucket), as
# provenance does. Needed once the corpus went to >= 10 real tokens, where `Unknown`
# reaches the 20-text rare cutoff and would otherwise become a target class.
PERIOD_MERGE = {"Seleucid": "Hellenistic", "Unknown": "Uncertain"}
# Blank-period rescues (raw `period` is empty for the blanks, so no city-style
# recovery; these other catalogue columns help):
#   - raw `date` "7th century BC" -> Neo-Assyrian (108 asbp = Ashurbanipal/Nineveh)
#   - `goal_year` present (Seleucid-Era, only in adsd-adart6 goal-year texts) ->
#     Hellenistic (coarse; goal year ≈ predicted year, so exact Seleucid/Parthian
#     split is unreliable — user chose one coarse Hellenistic label).
PERIOD_DATE_RESCUE = {"7th century BC": "Neo-Assyrian"}

# Rare-period cutoff (user, Session 3): mirror provenance — a period needs >= 20
# texts to be its own class; smaller -> `Other`. `Other`, `Uncertain`, and
# `First Millennium` (a vague catch-all) are the non-period buckets: kept in the
# dataset but EXCLUDED from the period classification target.
PERIOD_MIN_TEXTS = 20
PERIOD_RARE_LABEL = "Other"
PERIOD_NON_TARGET = {PERIOD_RARE_LABEL, "Uncertain", "First Millennium"}


def _canon_period(p: str) -> str:
    p = PERIOD_CASE.get(p, p)
    return PERIOD_MERGE.get(p, p)


def normalize_period(period: str, date: str = "", goal_year: str = "") -> str:
    p = (period or "").strip()
    if p:
        return _canon_period(p)
    if (date or "").strip() in PERIOD_DATE_RESCUE:
        return PERIOD_DATE_RESCUE[(date or "").strip()]
    if (goal_year or "").strip():          # adsd-adart6 goal-year texts
        return "Hellenistic"
    return ""


def apply_period_rare_merge(df: pd.DataFrame, min_texts: int = PERIOD_MIN_TEXTS,
                            col: str = "period_norm") -> pd.DataFrame:
    """Fold periods with < min_texts into PERIOD_RARE_LABEL (blank/Uncertain exempt)."""
    df = df.copy()
    counts = df[col].value_counts()
    rare = {c for c, n in counts.items()
            if n < min_texts and c not in (PERIOD_RARE_LABEL, "Uncertain", "")}
    df.loc[df[col].isin(rare), col] = PERIOD_RARE_LABEL
    return df


# ===========================================================================
# Application helpers
# ===========================================================================

CATALOGUE_FIELDS = ("provenience", "genre", "genres", "subgenre", "designation", "date",
                    "goal_year")
# Raw catalogue columns renamed on attach, so they can't collide with (or be
# confused for) oracc-parser's processed output columns of similar name.
CATALOGUE_RENAME = {"provenience": "raw_provenience", "genre": "raw_genre"}


def attach_catalogue_fields(df: pd.DataFrame,
                            fields: tuple[str, ...] = CATALOGUE_FIELDS) -> pd.DataFrame:
    """Attach raw ORACC catalogue columns needed by the recovery rules.

    `provenience` is renamed `raw_provenience` (keyed on by the city-recovery
    rules); `genre` is renamed `raw_genre` — since oracc-parser 0.1.6 the parser's
    own `genre` output already applies the genres/subgenre/rule fallbacks, so our
    (source, raw_value) genre-map lookup must read the RAW catalogue column.
    `genres`/`subgenre` feed the same lookup. Joins on (project slug in dash
    form, text_id).
    """
    import oracc_parser.settings as settings
    frames = []
    for c in sorted(settings.catalogue_dir().glob("*.csv")):
        cat = pd.read_csv(c, dtype=str, keep_default_na=False)
        if "text_id" not in cat.columns:
            continue
        cols = ["text_id"] + [f for f in fields if f in cat.columns]
        sub = cat[cols].copy()
        sub["_proj"] = c.stem
        frames.append(sub)
    look = pd.concat(frames, ignore_index=True)
    for f in fields:
        if f not in look.columns:
            look[f] = ""
    look = look.drop_duplicates(subset=["_proj", "text_id"], keep="first")
    look = look.rename(columns=CATALOGUE_RENAME)

    df = df.copy()
    df["_proj"] = df["project"].astype(str).str.replace("/", "-", regex=False)
    df = df.merge(look, on=["_proj", "text_id"], how="left").drop(columns="_proj")
    for f in fields:
        col = CATALOGUE_RENAME.get(f, f)
        df[col] = df[col].fillna("")
    return df


def attach_raw_provenience(df: pd.DataFrame) -> pd.DataFrame:
    """Back-compat: attach only `raw_provenience`."""
    return attach_catalogue_fields(df, fields=("provenience",))


def add_normalized_labels(df: pd.DataFrame, rare_merge: bool = True) -> pd.DataFrame:
    """Add `provenance_norm` / `genre_norm` / `period_norm`.

    With `rare_merge` (default), the corpus-count-dependent rare-city cutoff is
    applied after string normalization — so counts reflect the passed corpus.
    """
    if not {"raw_provenience", "raw_genre", "genres", "subgenre", "date", "goal_year",
            "designation"}.issubset(df.columns):
        df = attach_catalogue_fields(df)
    else:
        df = df.copy()
    df["provenance_norm"] = [
        normalize_provenance(c, r)
        for c, r in zip(df["provenance"], df["raw_provenience"])
    ]
    if rare_merge:
        df = apply_provenance_rare_merge(df)
    # RAW catalogue genre, not oracc-parser's `genre` (which, since 0.1.6, already
    # holds the genres/subgenre/rule fallback and would miss the source-keyed map).
    df["genre_norm"] = [normalize_genre(g, gs, sg)
                        for g, gs, sg in zip(df["raw_genre"], df["genres"], df["subgenre"])]
    # Recover still-blank genres from project / publication (designation).
    desig = df["designation"] if "designation" in df.columns else pd.Series([""] * len(df))
    df["genre_norm"] = [recover_blank_genre(p, d) if gn == "" else gn
                        for gn, p, d in zip(df["genre_norm"], df["project"], desig)]
    period = df["period"] if "period" in df.columns else pd.Series([""] * len(df))
    df["period_norm"] = [normalize_period(p, d, gy)
                         for p, d, gy in zip(period, df["date"], df["goal_year"])]
    if rare_merge:
        df = apply_period_rare_merge(df)
    return df


# ===========================================================================
# CLI: review CSV of the current provenance classes
# ===========================================================================

# --- Chosen corpus: break_t=0.5, >= 10 REAL norm tokens ----------------------
# "real" = present-and-unbroken norm tokens (non-X, non-UNK; masked count present)
# = coverage * total. No coverage-ratio cutoff. See worklog §2.
# Lowered 20 -> 10 on 2026-11-18 after the real-token sensitivity check
# (scripts/analysis/sensitivity_real_tokens.py): models trained on >= 20 lose
# 14-19 accuracy points on 5-9-token texts, and training on shorter texts recovers
# much of that while leaving scores on long texts unchanged.
CHOSEN_BREAK_T = 0.5
CHOSEN_MIN_REAL_TOKENS = 10


def select_corpus_ids(census: pd.DataFrame, break_t: float = CHOSEN_BREAK_T,
                      min_real_tokens: int = CHOSEN_MIN_REAL_TOKENS,
                      level: str = "norm") -> set[str]:
    """Text ids with >= min_real_tokens real tokens at break_t."""
    eff = real_token_counts(census, break_t, level)
    return set(eff.index[eff >= min_real_tokens])


def real_token_counts(census: pd.DataFrame, break_t: float = CHOSEN_BREAK_T,
                      level: str = "norm") -> pd.Series:
    """id -> number of REAL tokens (present and unbroken at break_t) = coverage × total.
    The single definition used by the corpus filter and the frozen `real_tokens` column."""
    col = f"{LEVEL_TAG[level]}_cov_{break_t:.1f}"
    eff = (census[col] * census["n_tokens"]).round().astype(int)
    return pd.Series(eff.values, index=census["id"].values, name="real_tokens")


# --- Unicode normalization + duplicates (decided 2026-11-27, worklog §2c) -------------
# NFC: ORACC mixes precomposed and combining diacritics (two byte-different but identical
# "qīpu"); NFC makes identical words identical bytes for every model.
NFC_LEVELS = ("transliteration", "lemmatization", "normalization")
# Duplicates: the same tablet is edited in more than one ORACC project (RINAP 5 vs 5p1,
# RIBo vs RINAP, ...), and some distinct ids carry identical text. Copies in different
# splits leak test texts into training, so the corpus keeps ONE row per group, where a
# group links rows sharing a tablet id (P/Q/X number) OR an identical string at any of
# DEDUP_LEVELS (transitively).
DEDUP_LEVELS = NFC_LEVELS


def nfc(s):
    import unicodedata
    return unicodedata.normalize("NFC", s) if isinstance(s, str) else s


def duplicate_groups(df: pd.DataFrame, real: pd.Series) -> pd.DataFrame:
    """Rows of `df` that belong to a duplicate group, with the one kept per group.

    Kept = most real tokens, then most total tokens, then the alphabetically first id.
    Returns columns id, project, text_id, real_tokens, kept (bool), kept_id, reason
    ("same tablet" if any other group member shares the text_id, else "identical text").
    """
    n = len(df)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in [df["text_id"].astype(str)] + [df[c] for c in DEDUP_LEVELS]:
        first: dict = {}
        for i, k in enumerate(key.tolist()):
            if not isinstance(k, str) or not k.strip():
                continue
            if k in first:
                ra, rb = find(first[k]), find(i)
                if ra != rb:
                    parent[rb] = ra
            else:
                first[k] = i
    out = pd.DataFrame({
        "id": df["id"].values, "project": df["project"].values,
        "text_id": df["text_id"].astype(str).values,
        "real_tokens": df["id"].map(real).fillna(0).astype(int).values,
        "total_tokens": df["total_tokens"].values if "total_tokens" in df else 0,
        "group": [find(i) for i in range(n)],
    })
    out = out[out.groupby("group")["id"].transform("size") > 1]
    out = out.sort_values(["group", "real_tokens", "total_tokens", "id"],
                          ascending=[True, False, False, True])
    out["kept"] = ~out["group"].duplicated()
    out["kept_id"] = out.groupby("group")["id"].transform("first")
    shared_tablet = out.groupby(["group", "text_id"])["id"].transform("size") > 1
    out["reason"] = shared_tablet.map({True: "same tablet", False: "identical text"})
    return out.drop(columns=["group", "total_tokens"]).reset_index(drop=True)


def load_corpus(break_t: float = CHOSEN_BREAK_T,
                min_real_tokens: int = CHOSEN_MIN_REAL_TOKENS,
                level: str = "norm", dedupe: bool = True) -> pd.DataFrame:
    """The corpus at (break_t, min_real_tokens): NFC-normalized word levels, and (by
    default) one row per duplicate group (`duplicate_groups`)."""
    cache = DATA / "flat_cache" / f"flat_break{break_t:.1f}.parquet"
    if not cache.exists():
        sys.exit(f"Flat cache not found: {cache}. Run build_dataset.py at break_t={break_t}.")
    census = pd.read_csv(CENSUS_CSV)
    keep = select_corpus_ids(census, break_t, min_real_tokens, level)
    flat = pd.read_parquet(cache).copy()
    flat["id"] = flat["id"].astype(str).str.replace("/", "-", regex=False)
    flat["project"] = flat["project"].astype(str).str.replace("/", "-", regex=False)
    corp = flat[flat["id"].isin(keep)].reset_index(drop=True)
    for c in NFC_LEVELS:
        corp[c] = corp[c].map(nfc)
    if dedupe:
        corp = _dedupe_nested(corp, real_token_counts(census, break_t, level))
    return corp


def _dedupe_nested(corp: pd.DataFrame, real: pd.Series) -> pd.DataFrame:
    """Drop duplicates so that the >= CHOSEN_MIN_REAL_TOKENS part of the corpus is the
    same at every lower threshold (the sensitivity analysis relies on it): groups are
    formed among texts with >= CHOSEN tokens first; shorter texts (present only when
    min_real_tokens < CHOSEN) are then dropped if they duplicate a kept text, and
    deduplicated among themselves otherwise. Without this, a short text can link two
    groups transitively and change which long copy is kept (1 text at N=5)."""
    r = corp["id"].map(real).fillna(0)
    hi, lo = corp[r >= CHOSEN_MIN_REAL_TOKENS], corp[r < CHOSEN_MIN_REAL_TOKENS]
    dup = duplicate_groups(hi, real)
    hi = hi[~hi["id"].isin(dup.loc[~dup["kept"], "id"])]
    if lo.empty:
        return hi.reset_index(drop=True)
    both = pd.concat([hi, lo], ignore_index=True)
    g = duplicate_groups(both, real)
    hi_ids = set(hi["id"])
    g["has_hi"] = g["id"].isin(hi_ids).groupby(g["kept_id"]).transform("any")
    drop = g.loc[~g["id"].isin(hi_ids) & (g["has_hi"] | ~g["kept"]), "id"]
    return both[~both["id"].isin(drop)].reset_index(drop=True)


# back-compat alias
def _load_corpus(break_t: float = CHOSEN_BREAK_T, *_ignored, **_kw) -> pd.DataFrame:
    return load_corpus(break_t)


LABEL_RAW = {"provenance": "provenance", "genre": "genre", "period": "period"}
DEFAULT_OUT = {"provenance": "provenance_cities.csv"}  # else {label}_distribution.csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", choices=list(LABEL_RAW), default="provenance",
                    help="which label's class distribution to emit")
    ap.add_argument("-b", "--break-t", type=float, default=CHOSEN_BREAK_T)
    ap.add_argument("-r", "--min-real-tokens", type=int, default=CHOSEN_MIN_REAL_TOKENS)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    label = args.label
    out_path = args.out or (DATA / "label_review"
                            / DEFAULT_OUT.get(label, f"{label}_distribution.csv"))

    corp = load_corpus(args.break_t, args.min_real_tokens)
    corp = add_normalized_labels(corp)
    corp["umbrella"] = corp["project"].astype(str).str.split("-").str[0]

    norm_col = f"{label}_norm"
    corp[norm_col] = corp[norm_col].replace("", "(blank)")

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n_texts": len(g),
            "n_projects": g["project"].nunique(),
            "n_umbrellas": g["umbrella"].nunique(),
            "umbrellas": "; ".join(sorted(g["umbrella"].unique())),
        })

    out = (corp.groupby(norm_col).apply(agg, include_groups=False)
               .reset_index().rename(columns={norm_col: label})
               .sort_values("n_texts", ascending=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8")

    print(f"Corpus: break_t={args.break_t}, real_tokens>={args.min_real_tokens} "
          f"-> {len(corp):,} texts")
    raw_classes = corp[LABEL_RAW[label]].fillna("").replace("", "(blank)").nunique()
    print(f"  {label}: {raw_classes} raw classes -> {out.shape[0]} after mapping")
    if label == "genre":
        n_unmapped = int(corp["genre_norm"].astype(str).str.startswith(GENRE_UNMAPPED).sum())
        print(f"  UNMAPPED genre values (need adding to genre_mapping.csv): {n_unmapped}")
    if label == "provenance":
        recovered = int(corp["raw_provenience"].isin(PROVENANCE_RECOVERY).sum())
        rare = int((corp["provenance_norm"] == PROVENANCE_RARE_LABEL).sum())
        unc = int((corp["provenance_norm"] == UNCERTAIN_LABEL).sum())
        cities = out.shape[0] - sum(b in out[label].values for b in PROVENANCE_NON_CITY)
        print(f"  recovered from CITY NOT MAPPED YET: {recovered} "
              f"({', '.join(sorted(set(PROVENANCE_RECOVERY.values())))})")
        print(f"  Other (<{PROVENANCE_MIN_TEXTS} texts): {rare:,} | Uncertain: {unc:,} "
              f"| real city classes: {cities}")
    print(f"\nWrote {out_path}\n")
    with pd.option_context("display.width", 200, "display.max_colwidth", 50):
        print(out.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
