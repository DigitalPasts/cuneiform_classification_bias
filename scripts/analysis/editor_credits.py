"""
Per-text editors from the ORACC catalogues' `credits` field.

Most credits name two editorial layers separately:
- source:     the print edition the transliteration was adapted from (e.g. "Hermann Hunger,
              Astrological Reports to Assyrian Kings (State Archives of Assyria, 8)"); when a
              text was created directly for ORACC ("Created by X", "Edited by X"), the source
              is that creator;
- lemmatizer: who lemmatized the ORACC edition (and so produced the lemma and normalization
              layers), as a '+'-joined list of surnames (e.g. "Luukko", "Luukko+Zamazalová").
              BALT is lemmatized automatically: "BALT-auto".

Texts whose catalogue has no credits (adsd, ccpo, cmawro, csik, ctij, obabat, obta, urap,
rimanum, aemw-ugarit, most of hbtin) get lemmatizer = source = "" and
editor_unit = "[<sub-project>]" (the finest unit we know for them).

    PYTHONUTF8=1 python scripts/analysis/editor_credits.py

Writes results/projects/text_editors.csv (id, project, umbrella, has_credits, source,
lemmatizer, editor_unit, rule) and prints coverage and the editors per umbrella.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
CATALOGUES = REPO / "oracc_data" / "catalogues"
OUT = REPO / "results" / "projects" / "text_editors.csv"

# a name token: an initial ("A.", "J.N.", "A"), a capitalised word, or a particle
_TOK = r"(?:[A-Z]\.(?:[A-Z]\.)*|[A-ZÀ-ÖØ-Þ][\w’'\-]+|[A-Z]\b|van|de|Van)"
NAME = rf"{_TOK}(?:[ \t]{_TOK})*"
NAMES = rf"(?P<names>{NAME}(?:(?:,\s*and\s+|,\s*|\s+and\s+){NAME})*)"

ALIASES = {"Jeremie Peterson": "Peterson", "Jamie Novonty": "Novotny",
           "Frauke Weierhäuser": "Weiershäuser", "Greta VanBuylaere": "Van Buylaere",
           "Greta Van Buylaere": "Van Buylaere", "Jacob Jan de Ridder": "de Ridder",
           "Rocío Da Riva": "Da Riva", "Benji de Almeida Newton": "Newton"}
YEAR = re.compile(r"\b(?:18|19|20)\d\d\b")

# lemmatizer rules, in order (name, regex); the first match wins
LEMM_RULES = [
    ("balt_auto", re.compile(r"automatically lemmatized")),
    ("completed_by", re.compile(r"lemmatization of this text has been completed by " + NAMES)),
    ("lemm_paren", re.compile(r";\s*" + NAMES + r"\s*\(lemmatisation")),
    ("lemmatized_by", re.compile(r"[Ll]emmati[sz](?:ed|e)\b[^.;]*?\bby\s+" + NAMES)),
    ("prepared_by", re.compile(r"Prepared for ORACC by " + NAMES)),
    ("adapted_by", re.compile(r"\b[Aa]dapted by " + NAMES)),
    ("by_paren", re.compile(r",?\s\bby " + NAMES + r"(?=\s*(?:\(|,?\s*\d|\s+for\b))")),
    ("created_by", re.compile(r"(?:Created|Edited)(?: and lemmatized)? by " + NAMES)),
    ("edition_by", re.compile(r"Edition(?: and translation)?(?: by)? " + NAMES)),
    ("translation_by", re.compile(r"translation by " + NAMES)),
]
SOURCE_RULE = re.compile(
    r"(?:Adapted from|adapted from|Based on a transliteration by|Based on the edition of|Based on|"
    r"based on|originally published by|After|See also|Copyright)\s+(?P<src>.+)", re.S)
SELF_RULE = re.compile(r"(?:Created|Edited|Edition(?: and translation)?)(?: by)?\s+(?P<src>.+)", re.S)


def surname(full: str) -> str:
    full = full.strip()
    if full in ALIASES:
        return ALIASES[full]
    parts = full.split()
    return parts[-1] if parts else ""


def split_names(names: str) -> list[str]:
    out = []
    for n in re.split(r",\s*and\s+|,\s*|\s+and\s+", names):
        n = n.strip()
        if n and not n.startswith("the "):
            out.append(surname(n))
    return out


def clean(s: str) -> str:
    s = re.sub(r"Please cite this page as \S+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def lemmatizer(s: str) -> tuple[str, str]:
    for rule, rx in LEMM_RULES:
        m = rx.search(s)
        if not m:
            continue
        if rule == "balt_auto":
            return "BALT-auto", rule
        names = [n for n in split_names(m.group("names")) if n != "NN"]  # NN: unnamed
        if names:
            return "+".join(sorted(set(names))), rule
    return "", "none"


def source(s: str) -> str:
    m = SOURCE_RULE.search(s) or SELF_RULE.search(s)
    if not m:
        return ""
    src = m.group("src")
    y = YEAR.search(src)
    src = src[: y.start()] if y else src
    src = re.split(r";| for the | by [A-Z]|, pp\.|(?<=[a-z]{2})\. | \(transliteration\)", src)[0]
    src = re.sub(r"[\s,.(:]+$", "", src).strip()
    src = re.sub(r"\(RINAP\) Project", "Project", src)
    return src[:140]


def load_credits() -> pd.DataFrame:
    rows = []
    for f in sorted(CATALOGUES.glob("*.csv")):
        c = pd.read_csv(f, dtype=str, low_memory=False)
        if "credits" not in c:
            continue
        tid = c["id_text"] if "id_text" in c else pd.Series(index=c.index, dtype=str)
        if "text_id" in c:
            tid = tid.fillna(c["text_id"])
        rows.append(pd.DataFrame({"id": f.stem + "_" + tid.astype(str), "credits": c["credits"]}))
    return pd.concat(rows).dropna().drop_duplicates("id")


def load_texts() -> pd.DataFrame:
    """Frozen corpus labels + editors (text_editors.csv) + teams + content cell.

    cell = "genre | period | provenience" when the text is in all three tasks (so none of
    its labels is Uncertain/Other/excluded), else ""."""
    from project_label_shares import TEAMS_BROAD, TEAMS_NARROW
    cols = ["id", "genre_norm", "period_norm", "provenance_norm",
            "split_genre", "split_period", "split_provenance"]
    d = pd.read_parquet(FROZEN, columns=cols).merge(pd.read_csv(OUT, keep_default_na=False), on="id")
    d["team_broad"] = d.umbrella.map(lambda u: TEAMS_BROAD.get(u, u))
    d["team_narrow"] = d.umbrella.map(lambda u: TEAMS_NARROW.get(u, u))
    ok = (d.split_genre != "") & (d.split_period != "") & (d.split_provenance != "")
    d["cell"] = (d.genre_norm + " | " + d.period_norm + " | " + d.provenance_norm).where(ok, "")
    d["has_credits"] = d.has_credits.astype(str).str.lower() == "true"
    return d


def main() -> None:
    d = pd.read_parquet(FROZEN, columns=["id", "project", "umbrella"])
    d = d.merge(load_credits(), on="id", how="left")
    d["credits"] = d.credits.fillna("").map(clean)
    lr = d.credits.map(lemmatizer)
    d["lemmatizer"] = [x[0] for x in lr]
    d["rule"] = [x[1] for x in lr]
    d["source"] = d.credits.map(source)
    # "Created by" with nobody named (hbtin): treat as no credits
    d["has_credits"] = d.lemmatizer != ""
    d.loc[~d.has_credits, ["source", "rule"]] = ["", "none"]
    d["editor_unit"] = d.lemmatizer.where(d.has_credits, "[" + d.project + "]")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d[["id", "project", "umbrella", "has_credits", "source", "lemmatizer", "editor_unit", "rule"]] \
        .to_csv(OUT, index=False)
    lemmatizer_tables(d)

    print(f"{len(d)} texts; credits with a lemmatizer: {d.has_credits.sum()} "
          f"({d.has_credits.mean():.1%}); with a source: {(d.source != '').sum()}")
    print("rules:", d.rule.value_counts().to_dict())
    print(f"\n{d.editor_unit.nunique()} editor units; {d.source[d.source != ''].nunique()} sources\n")
    for u, g in d.groupby("umbrella"):
        lem = g.editor_unit.value_counts()
        print(f"{u:9} {len(g):5}  lemmatizers: " + "; ".join(f"{k} {v}" for k, v in lem.items()))
        if (g.source != "").any():
            src = g.source[g.source != ""].value_counts()
            print(f"{'':15} {len(src)} sources, top: " +
                  "; ".join(f"{k[:50]} {v}" for k, v in src.head(4).items()))


def lemmatizer_tables(d: pd.DataFrame) -> None:
    """lemmatizer_map.csv: one row per editor unit (lemmatizer, or [sub-project] without
    credits) with its umbrellas, teams and print sources; lemmatizer_sources.csv: the
    long table unit x umbrella x source with text counts and labels."""
    from project_label_shares import TEAMS_BROAD
    lab = pd.read_parquet(FROZEN, columns=["id", "genre_norm", "period_norm", "provenance_norm"])
    d = d.merge(lab, on="id")
    d["team"] = d.umbrella.map(lambda u: TEAMS_BROAD.get(u, u))

    def counts(s: pd.Series, k: int = 99) -> str:
        return "; ".join(f"{a} ({b})" for a, b in s[s != ""].value_counts().head(k).items())

    rows = []
    for u, g in d.groupby("editor_unit"):
        rows.append({"editor_unit": u, "has_credits": bool(g.has_credits.iloc[0]),
                     "persons": len(u.split("+")) if g.has_credits.iloc[0] else 0,
                     "n_texts": len(g), "teams": counts(g.team), "umbrellas": counts(g.umbrella),
                     "n_sources": g.source[g.source != ""].nunique(),
                     "sources": counts(g.source.str.slice(0, 80), 6),
                     "genres": counts(g.genre_norm, 4), "periods": counts(g.period_norm, 3),
                     "proveniences": counts(g.provenance_norm, 4)})
    m = pd.DataFrame(rows).sort_values(["has_credits", "n_texts"], ascending=[False, False])
    m.to_csv(OUT.parent / "lemmatizer_map.csv", index=False)
    (d.groupby(["editor_unit", "team", "umbrella", "source"]).size().rename("n_texts").reset_index()
     .sort_values(["editor_unit", "n_texts"], ascending=[True, False])
     .to_csv(OUT.parent / "lemmatizer_sources.csv", index=False))


if __name__ == "__main__":
    main()
