"""
Provenience audit against the full CDLI provenience list (https://cdli.earth/proveniences,
746 entries): do two of our city labels name the same CDLI place?

Each name (our raw catalogue spellings and CDLI's 'Ancient (mod. Modern)' entries) is
reduced to keys, one per part (ancient name, modern name): diacritics, ʿ/ʾ, hyphens and
spaces removed, c -> k, doubled letters collapsed, 'tall' -> 'tell'. A raw spelling
matches a CDLI provenience if they share a key (exact) or two keys of >= 5 letters have a
similarity >= FUZZY (fuzzy; reviewed by hand). CDLI places matched by two or more of our
city labels (before the 20-text cutoff) are flagged, with the merged text count and
whether a provenience class is involved or the merge would reach the cutoff.

Inputs: data/label_review/provenance_audit.csv (provenance_audit.py: one row per city
label x raw spelling, with text counts) and the CDLI list, downloaded to
data/cdli_cache/proveniences_all.json if missing.
Writes data/label_review/provenance_audit_cdli.csv.

    PYTHONUTF8=1 python scripts/labels/provenance_audit_cdli.py
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
AUDIT = REPO / "data" / "label_review" / "provenance_audit.csv"
CACHE = REPO / "data" / "cdli_cache" / "proveniences_all.json"
OUT = REPO / "data" / "label_review" / "provenance_audit_cdli.csv"
FUZZY = 0.85
MIN = 20
STOP = {"uncertain", "unknown", "unclear", "various", "mod", ""}


def download() -> list[dict]:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    rows, page = [], 1
    while True:
        req = urllib.request.Request(f"https://cdli.earth/proveniences.json?page={page}&limit=100",
                                     headers={"User-Agent": "research-script", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
        except Exception:  # noqa: BLE001  (past the last page the server returns no JSON)
            break
        if not d:
            break
        rows += [{"id": x["id"], "provenience": x["provenience"],
                  "region": (x.get("region") or {}).get("region")} for x in d]
        page += 1
        time.sleep(1)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def keys(name: str) -> set[str]:
    s = unicodedata.normalize("NFKD", name or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    out = set()
    for part in re.split(r"[()/,;]|\bmod\.|\?", s):
        part = re.sub(r"\b(tall|tel)\b", "tell", part)
        raw = re.sub(r"[^a-z]", "", part)
        if raw in STOP:                       # before c->k ('uncertain' -> 'unkertain')
            continue
        k = re.sub(r"(.)\1+", r"\1", raw.replace("c", "k"))
        if len(k) >= 3:
            out.add(k)
    return out


def main() -> None:
    cdli = download()
    a = pd.read_csv(AUDIT, keep_default_na=False)
    ck = [(r["id"], r["provenience"], keys(r["provenience"])) for r in cdli]
    rows = []
    for r in a.itertuples():
        rk = keys(r.raw) | keys(r.city)
        for cid, cname, kk in ck:
            exact = rk & kk
            fuzzy = {f"{x}~{y}" for x in rk for y in kk if x != y and len(x) >= 5 and len(y) >= 5
                     and difflib.SequenceMatcher(None, x, y).ratio() >= FUZZY}
            if exact or fuzzy:
                rows.append({"city": r.city, "label": r.label, "raw": r.raw, "n_texts": r.n_texts,
                             "cdli_id": cid, "cdli_provenience": cname,
                             "match": "exact" if exact else "fuzzy",
                             "keys": ",".join(sorted(exact)) or ",".join(sorted(fuzzy))})
    m = pd.DataFrame(rows)
    m.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"CDLI proveniences: {len(cdli)}; our raw spellings: {len(a)} "
          f"({a.city.nunique()} city labels); matched to CDLI: {m.raw.nunique()} spellings")
    unmatched = a[~a.raw.isin(m.raw)]
    print(f"spellings without any CDLI match: {len(unmatched)} "
          f"({unmatched.n_texts.sum()} texts): {sorted(unmatched.city.unique())}")

    city_n = a.groupby("city").n_texts.sum()
    city_lab = a.groupby("city").label.agg(lambda s: s.mode().iat[0])
    flags = []
    for (cid, cname), g in m.groupby(["cdli_id", "cdli_provenience"]):
        cities = sorted(g.city.unique())
        if len(cities) < 2:
            continue
        labs = {c: city_lab[c] for c in cities}
        n = int(sum(city_n[c] for c in cities))
        flags.append({"cdli_id": cid, "cdli_provenience": cname,
                      "match": ",".join(sorted(g.match.unique())),
                      "cities": " | ".join(f"{c} [{labs[c]}, {city_n[c]}]" for c in cities),
                      "class_involved": any(l != "Other" for l in labs.values()),
                      "merged_texts": n, "reaches_cutoff": n >= MIN})
    fl = pd.DataFrame(flags)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 160)
    if fl.empty:
        print("no CDLI provenience is matched by two of our city labels")
        return
    fl = fl.sort_values(["class_involved", "reaches_cutoff", "merged_texts"], ascending=False)
    fl.to_csv(OUT.with_name("provenance_audit_cdli_flags.csv"), index=False, encoding="utf-8-sig")
    print(f"\nCDLI proveniences matched by two or more of our city labels: {len(fl)}")
    print(fl.to_string(index=False))


if __name__ == "__main__":
    main()
