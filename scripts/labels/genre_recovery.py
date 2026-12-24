"""
Genre-recovery review artifacts for the chosen corpus.

Produces two CSVs:

1. data/label_maps/genre_mapping.csv  — EDITABLE. One row per distinct raw genre-source
   value (from `genre`, else the `genres` fallback, else `subgenre`), with a
   `suggested_category` you can overwrite. Suggestions target a *medium* set of
   ~14 classes: Letter, Administrative, Legal, Treaty, Royal Inscription,
   Astronomical, Divination, Ritual/Incantation, Lexical, Chronicle, Literary,
   Scholarly, Medical, Uncertain. Suggestions are keyword heuristics — review them
   (sort by suggested_category). Once edited, we load this file back into
   label_mapping.py to finalize the genre map.

2. data/label_review/corpus_metadata_temp.csv — per-text metadata for the whole corpus with
   the ORIGINAL `genre` and `subgenre` preserved (+ designation/provenance/period),
   so texts can be checked manually.

    PYTHONUTF8=1 python scripts/labels/genre_recovery.py
"""
from __future__ import annotations

import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import pandas as pd

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO_ROOT / "scripts" / "corpus"))
import label_mapping as lm

MAP_CSV = REPO_ROOT / "data" / "label_maps" / "genre_mapping.csv"
META_CSV = REPO_ROOT / "data" / "label_review" / "corpus_metadata_temp.csv"

# Chosen corpus
BREAK_T, COVERAGE, MIN_TOKENS = 0.5, 0.5, 20


def suggest_category(value: str) -> str:
    """Heuristic medium-merge genre category for a raw genre/subgenre value."""
    v = (value or "").lower().strip()
    if not v:
        return ""

    def has(*ks: str) -> bool:
        return any(k in v for k in ks)

    if has("medical", "therapeut", "pharmac", "prescription", "diagnos"):
        return "Medical"
    if has("letter"):
        return "Letter"
    if has("treaty"):
        return "Treaty"
    if has("inscription", "monumental", "funerary") or v in ("royal document", "royal decree"):
        return "Royal Inscription"
    if has("astronomical", "diary", "goal-year", "goal year", "planetary",
            "lunar", "eclipse", "almanac", "ephemer"):
        return "Astronomical"
    if has("astrolog", "omen", "extispicy", "divinat", "liver", "celestial",
            "prognost", "hemerolog", "apodos"):
        return "Divination"
    if has("ritual", "incantation", "prayer", "hymn", "namburbi", "offering",
            "cultic", "festival", "lament"):
        return "Ritual/Incantation"
    if has("lexical", "sign list", "god list", "godlist", "syllabary",
            "vocabulary", "= ", "list of measures", "list of signs"):
        return "Lexical"
    if has("chronicle", "itinerary", "annals", "eponym", "king list",
            "date list", "historic"):
        return "Chronicle"
    if has("commentary", "scholarly", "scientific", "hippolog", "recipe",
            "perfume", "glass", "procedure", "technical", "instruction", "diagram"):
        return "Scholarly"
    if has("loan", "contract", "purchase", "sale", "adoption", "testament",
            "inherit", "debt", "obligation", "lien", "manumission", "marriage",
            "edict", "decree", "juridical", "legal", "transaction", "transfer",
            "ransom", "redemption", "exchange", "gift", "division", "deed",
            "release", "pledge", "security", "law", "litigation", "verdict",
            "conveyance", "lease", "dowry", "slave", "court", "settlement"):
        return "Legal"
    if has("note", "list", "receipt", "delivery", "disposition", "table",
            "account", "memorandum", "inventory", "record", "label",
            "distribution", "allocation", "disbursement", "payment",
            "reimbursement", "summon", "protocol", "register", "ledger",
            "document", "assignment", "ration", "census", "administrative",
            "envelope", "order for", "collection", "memo"):
        return "Administrative"
    if has("literary", "epic", "myth", "legend", "story", "narrative",
            "wisdom", "proverb", "fable"):
        return "Literary"
    return "Uncertain"


def main() -> None:
    # Guard: genre_mapping.csv is user-owned once reviewed. Never clobber it.
    if MAP_CSV.exists() and "--force" not in sys.argv:
        sys.exit(f"REFUSING to overwrite {MAP_CSV} (user-edited). "
                 f"Pass --force to regenerate the draft, or delete the file first.")
    corp = lm.load_corpus()
    corp = lm.attach_catalogue_fields(corp)  # raw_provenience, raw_genre, genres, subgenre, designation
    corp["umbrella"] = corp["project"].astype(str).str.split("-").str[0]
    for col in ("raw_genre", "genres", "subgenre", "designation"):
        corp[col] = corp[col].fillna("").astype(str).str.strip()

    # Effective genre source per text: genre -> genres -> subgenre -> (none).
    # Uses the RAW catalogue genre; oracc-parser >=0.1.6's `genre` already falls back.
    def eff(row):
        if row["raw_genre"]:
            return ("genre", row["raw_genre"])
        if row["genres"]:
            return ("genres", row["genres"])
        if row["subgenre"]:
            return ("subgenre", row["subgenre"])
        return ("none", "")
    corp[["src", "raw_value"]] = corp.apply(lambda r: pd.Series(eff(r)), axis=1)

    # ---- 1. editable mapping CSV ----
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n_texts": len(g),
            "n_projects": g["project"].nunique(),
            "example_ids": "; ".join(g["id"].head(3)),
        })

    grp = (corp[corp["src"] != "none"].groupby(["src", "raw_value"])
           .apply(agg, include_groups=False).reset_index()
           .rename(columns={"src": "source"}))
    grp["suggested_category"] = grp["raw_value"].map(suggest_category)
    mapping = (grp[["source", "raw_value", "n_texts", "n_projects",
                    "suggested_category", "example_ids"]]
               .sort_values(["suggested_category", "n_texts"],
                            ascending=[True, False]))
    MAP_CSV.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(MAP_CSV, index=False, encoding="utf-8")

    # ---- 2. temp metadata dump ----
    meta_cols = ["id", "project", "umbrella", "text_id", "designation",
                 "genre", "genres", "subgenre", "provenance", "period"]
    corp[meta_cols].to_csv(META_CSV, index=False, encoding="utf-8")

    # ---- summary ----
    n = len(corp)
    src_counts = corp["src"].value_counts()
    print(f"Corpus: {n:,} texts (break_t={BREAK_T}, cov>={COVERAGE:.0%}, min_tokens>={MIN_TOKENS})")
    print("\nGenre source per text:")
    for s in ("genre", "genres", "subgenre", "none"):
        c = int(src_counts.get(s, 0))
        print(f"  {s:9}: {c:>6,} ({c/n:.0%})")
    print(f"\n[1] Editable mapping  -> {MAP_CSV}  ({len(mapping)} rows)")
    print("    suggested medium categories (n_texts covered):")
    cat = (corp[corp["src"] != "none"].assign(
              cat=corp["raw_value"].map(suggest_category))
           .groupby("cat").size().sort_values(ascending=False))
    for k, v in cat.items():
        print(f"      {k:20} {v:>6,}")
    print(f"\n[2] Temp metadata     -> {META_CSV}  ({n:,} rows)")


if __name__ == "__main__":
    main()
