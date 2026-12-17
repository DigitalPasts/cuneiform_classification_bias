"""
Review sheet for the hard test texts (paper Appendix app:errors), with a CDLI cross-check.

A text is *hard* for a task if at least 75% of the 28 systems (7 models x 4 word levels)
misclassify it (scripts/analysis/error_analysis.py -> results/errors/text_errors.csv).
Some of these may be catalogue errors rather than model errors. For every hard text this
script lists:

- the error statistics (gold, modal wrong label, how many systems, project majority);
- the raw ORACC catalogue fields the label was derived from, and WHICH rule produced the
  gold label (catalogue value through the genre map / parser city table, or one of our
  recovery rules in scripts/corpus/label_mapping.py);
- the CDLI catalogue entry for the same P-number (cdli.earth API), with CDLI's genre,
  provenience and period mapped through the SAME rules as our labels, and a flag where
  CDLI's mapped label differs from our gold label;
- CDLI's publication history (other editions of the text, e.g. a later legal-text
  edition of a tablet catalogued as administrative);
- links to ORACC and CDLI, and empty columns for the review.

Q (composite) and X numbers have no CDLI artifact entry and are left blank there.
CDLI responses are cached as JSON in data/cdli_cache/ (gitignored; delete to refetch).

Writes data/label_review/hard_texts_review.csv (UTF-8 with BOM, opens in Excel).

    PYTHONUTF8=1 python scripts/labels/hard_text_review.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO / "scripts" / "corpus"))
import label_mapping as lm  # noqa: E402

ERRORS = REPO / "results" / "errors" / "text_errors.csv"
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
CACHE = REPO / "data" / "cdli_cache"
OUT = REPO / "data" / "label_review" / "hard_texts_review.csv"
CDLI_API = "https://cdli.earth/artifacts/{n}.json"
FIELDS = ("provenience", "genre", "genres", "subgenre", "designation", "date", "goal_year",
          "period")


# --------------------------------------------------------------------------- CDLI
def fetch_cdli(pnum: str) -> dict | None:
    """CDLI artifact record for a P-number (cached). None if not found / not a P-number."""
    if not pnum.startswith("P"):
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{pnum}.json"
    if not f.exists():
        url = CDLI_API.format(n=int(pnum[1:]))
        req = urllib.request.Request(url, headers={"User-Agent": "research-script",
                                                   "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                f.write_bytes(r.read())
        except Exception as e:  # noqa: BLE001
            print(f"  CDLI {pnum}: {e}")
            return None
        time.sleep(0.5)  # be polite to the CDLI server
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if isinstance(d, list):
        d = d[0] if d else None
    return d if isinstance(d, dict) else None


def cdli_fields(d: dict | None) -> dict:
    """Raw genre / provenience / period / publications from a CDLI record."""
    if d is None:
        return {"cdli_found": False}
    genres = [g.get("genre", {}).get("genre", "") for g in d.get("genres") or []]
    gcomm = [str(g.get("comments") or "").strip() for g in d.get("genres") or []]
    prov = (d.get("provenience") or {}).get("provenience", "") or ""
    per = d.get("period") or {}
    pubs = []
    for p in d.get("publications") or []:
        pub = p.get("publication") or {}
        ref = str(p.get("exact_reference") or "").strip()
        title = str(pub.get("title") or "").strip()
        pubs.append(f"{pub.get('designation', '')} {ref} [{p.get('publication_type', '')}]"
                    + (f" ({title})" if title else ""))
    return {"cdli_found": True,
            "cdli_designation": str(d.get("designation") or "").strip(),
            "cdli_genre_raw": "; ".join(g for g in genres if g),
            "cdli_genre_comments": "; ".join(c for c in gcomm if c),
            "cdli_provenience_raw": prov,
            "cdli_period_raw": per.get("period", "") or "",
            "cdli_period_name": per.get("name", "") or "",
            "cdli_publications": " | ".join(pubs)}


# ------------------------------------------------------------- label derivations
def city_of(raw_prov: str) -> str:
    """oracc-parser's city for a raw provenience string, then our provenance rules."""
    from oracc_parser.metadata import populate
    populate._ensure_loaded()
    city = populate._get_city(raw_prov, "cdli", "check").city_name if raw_prov else ""
    return lm.normalize_provenance(city, raw_prov)


def map_to_classes(label: str, targets: set[str]) -> str:
    """A derived label, marked if it is not one of the task's target classes."""
    if not label:
        return ""
    return label if label in targets else f"(non-target) {label}"


def genre_label_source(r: pd.Series) -> str:
    src, val = lm.genre_source(r.raw_genre, r.genres, r.subgenre)
    if src != "none":
        return f"catalogue {src}='{val}' -> genre map"
    proj = str(r.project).replace("/", "-")
    if proj in lm.GENRE_PROJECT_RECOVERY:
        return f"RULE: whole project {proj} -> {lm.GENRE_PROJECT_RECOVERY[proj]}"
    pub = lm._publication(r.designation)
    if pub in lm.GENRE_DESIGNATION_RECOVERY:
        return f"RULE: publication '{pub}' -> {lm.GENRE_DESIGNATION_RECOVERY[pub]}"
    return "?"


def prov_label_source(r: pd.Series) -> str:
    raw = r.raw_provenience
    if raw in lm.PROVENANCE_RECOVERY:
        return f"RULE: city recovery '{raw}' -> {lm.PROVENANCE_RECOVERY[raw]}"
    return f"catalogue provenience='{raw}' -> parser city table"


def period_label_source(r: pd.Series) -> str:
    if str(r.period).strip():
        p = str(r.period).strip()
        canon = lm._canon_period(p)
        return f"catalogue period='{p}'" + (f" -> merged to {canon}" if canon != p else "")
    if str(r.date).strip() in lm.PERIOD_DATE_RESCUE:
        return f"RULE: date '{r.date}' -> {lm.PERIOD_DATE_RESCUE[str(r.date).strip()]}"
    if str(r.goal_year).strip():
        return "RULE: goal_year present -> Hellenistic"
    return "?"


def _place_tokens(s: str) -> set[str]:
    """Ancient and modern names in a provenience string, diacritics and spacing removed:
    'Šibaniba (mod. Tell Billa)' -> {'sibaniba', 'tellbilla'}. 'Tall' is read as 'Tell'."""
    import re
    import unicodedata
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    parts = re.split(r"[()]|mod\.", s)
    out = set()
    for p in parts:
        p = re.sub(r"\btall\b", "tell", p)
        p = re.sub(r"[^a-z]", "", p)
        if len(p) >= 4 and p not in ("uncertain", "unknown"):
            out.add(p)
    return out


def same_place(cdli_raw: str, oracc_raw: str, gold: str) -> bool:
    """True if CDLI's provenience names the same place as the ORACC string or gold city
    (spelling variants the parser's city table does not list)."""
    c = _place_tokens(cdli_raw)
    return bool(c & (_place_tokens(oracc_raw) | _place_tokens(gold)))


def oracc_url(project: str, umbrella: str, text_id: str) -> str:
    slug = project if project == umbrella else f"{umbrella}/{project[len(umbrella) + 1:]}"
    return f"https://oracc.museum.upenn.edu/{slug}/{text_id}"


# --------------------------------------------------------------------------- main
def main() -> None:
    err = pd.read_csv(ERRORS)
    targets = {t: set(err.loc[err.task == t, "gold"]) for t in err.task.unique()}
    hard = err[err.hard].copy()

    corpus = pd.read_parquet(FROZEN, columns=["id", "project", "umbrella", "genre_norm",
                                              "provenance_norm", "period_norm"])
    hard = hard.merge(corpus[["id", "umbrella", "genre_norm", "provenance_norm",
                              "period_norm"]], on="id", how="left")
    hard["text_id"] = hard["id"].str.split("_").str[-1]
    hard = lm.attach_catalogue_fields(hard, fields=FIELDS)

    srcfun = {"genre": genre_label_source, "provenance": prov_label_source,
              "period": period_label_source}
    hard["gold_label_source"] = [srcfun[t](r) for t, (_, r) in zip(hard.task, hard.iterrows())]

    print(f"Fetching CDLI records for {hard.text_id.str.startswith('P').sum()} rows "
          f"({hard.loc[hard.text_id.str.startswith('P'), 'text_id'].nunique()} P-numbers)...")
    cd = {pid: cdli_fields(fetch_cdli(pid)) for pid in sorted(hard.text_id.unique())}
    cdf = pd.DataFrame.from_dict(cd, orient="index")
    hard = hard.merge(cdf, left_on="text_id", right_index=True, how="left")

    # CDLI values mapped through our rules, for all three tasks
    gmap = lm._load_genre_map()
    def cdli_genre(raw: str) -> str:
        if not isinstance(raw, str) or not raw:
            return ""
        out = []
        for g in raw.split("; "):
            m = gmap.get(("genre", g), gmap.get(("genres", g), gmap.get(("subgenre", g))))
            out.append(m if m else f"(unmapped) {g}")
        return "; ".join(dict.fromkeys(out))
    hard["cdli_genre"] = [";".join(map_to_classes(x, targets["genre"]) for x in cdli_genre(g).split(";")) if cdli_genre(g) else ""
                          for g in hard.cdli_genre_raw]
    hard["cdli_provenance"] = [map_to_classes(city_of(p), targets["provenance"])
                               if isinstance(p, str) and p else "" for p in hard.cdli_provenience_raw]
    hard["cdli_period"] = [map_to_classes(lm._canon_period(p), targets["period"])
                           if isinstance(p, str) and p else "" for p in hard.cdli_period_name]

    def differs(r: pd.Series) -> str:
        if not r.get("cdli_found", False) or r.get("cdli_found") is False:
            return "no CDLI record"
        col = {"genre": "cdli_genre", "provenance": "cdli_provenance", "period": "cdli_period"}[r.task]
        v = r[col]
        if not v:
            return "CDLI blank"
        if r.gold in [x.strip() for x in v.split(";")]:
            return "same"
        if r.task == "provenance" and same_place(r.cdli_provenience_raw, r.raw_provenience, r.gold):
            return "same (spelling variant)"
        return "DIFFERENT"
    hard["cdli_vs_gold"] = hard.apply(differs, axis=1)
    hard["cdli_agrees_with_modal_wrong"] = [
        (isinstance(r[c], str) and r.modal_wrong in [x.strip() for x in r[c].split(";")])
        for (_, r), c in zip(hard.iterrows(),
                             hard.task.map({"genre": "cdli_genre", "provenance": "cdli_provenance",
                                            "period": "cdli_period"}))]

    hard["oracc_url"] = [oracc_url(p, u, t) for p, u, t in zip(hard.project, hard.umbrella, hard.text_id)]
    hard["cdli_url"] = [f"https://cdli.earth/{t}" if t.startswith("P") else "" for t in hard.text_id]
    hard["unanimous"] = hard.modal_share == 1.0
    for c in ("review_verdict", "corrected_label", "review_notes"):
        hard[c] = ""
    # Keep the manual review of texts that were already in the sheet (a rerun after new
    # predictions must not wipe it); texts that are no longer hard are dropped from the sheet
    # but their notes stay in hard_texts_review_notes.json.
    if OUT.exists():
        prev = pd.read_csv(OUT, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        prev = prev.set_index(["task", "id"])
        for c in ("review_verdict", "corrected_label", "review_notes"):
            if c in prev:
                hard[c] = [prev[c].get((t, i), "") for t, i in zip(hard.task, hard.id)]

    cols = ["task", "id", "designation", "project", "gold", "modal_wrong", "n_wrong",
            "n_systems", "modal_share", "unanimous", "consistent", "project_majority",
            "project_share_gold", "gold_label_source",
            "cdli_vs_gold", "cdli_agrees_with_modal_wrong",
            "cdli_genre", "cdli_provenance", "cdli_period",
            "genre_norm", "provenance_norm", "period_norm",
            "raw_genre", "genres", "subgenre", "raw_provenience", "period", "date",
            "cdli_designation", "cdli_genre_raw", "cdli_genre_comments",
            "cdli_provenience_raw", "cdli_period_raw", "cdli_publications",
            "real_tokens", "broken_share", "oracc_url", "cdli_url",
            "review_verdict", "corrected_label", "review_notes"]
    # Within each task: texts where CDLI differs first, then by how many systems err.
    order = {"DIFFERENT": 0, "CDLI blank": 1, "same (spelling variant)": 2, "same": 3,
             "no CDLI record": 4}
    hard = hard[cols]
    hard = hard.sort_values(["task", "cdli_vs_gold", "n_wrong", "modal_share"],
                            key=lambda s: s.map(order) if s.name == "cdli_vs_gold" else s,
                            ascending=[True, True, False, False])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    hard.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"wrote {OUT.relative_to(REPO)} ({len(hard)} rows, {hard.id.nunique()} texts)")
    print(pd.crosstab(hard.task, hard.cdli_vs_gold).to_string())
    d = hard[hard.cdli_vs_gold == "DIFFERENT"]
    print(f"CDLI label = modal wrong prediction: {int(d.cdli_agrees_with_modal_wrong.sum())} "
          f"of {len(d)} differing rows")
    print("gold labels from our recovery RULES:",
          hard.gold_label_source.str.startswith("RULE").groupby(hard.task).sum().to_dict())


if __name__ == "__main__":
    main()
