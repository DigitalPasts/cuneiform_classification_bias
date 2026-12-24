"""
Audit the provenience labels for places that appear under more than one name.

Found by the hard-text review: Tell Billa and Šibaniba (one site) were two classes,
because two projects spell the catalogue entry differently and oracc-parser's city table
maps the two spellings to different cities. This script looks for other such cases among
ALL city labels, before the rare-city cutoff (so small cities folded into 'Other' are
included: two spellings of one site might together pass the 20-text threshold).

Evidence per city label (corpus texts only):
  1. Pleiades IDs: from oracc-parser's city table (per raw spelling) and from the ORACC
     catalogue field pleiades_id (per text). Labels sharing a Pleiades ID are flagged.
  2. Coordinates (city table): label pairs closer than MAX_KM are flagged.
  3. CDLI: for one sample text (P-number) per raw spelling, CDLI's provenience record
     (id and name); labels sharing a CDLI provenience id are flagged.
  4. Pleiades titles for every ID involved (pleiades.stoa.org JSON), to read the flags.

Writes data/label_review/provenance_audit.csv (one row per label x raw spelling) and
data/label_review/provenance_audit_flags.csv; caches downloads in data/cdli_cache/ and
data/pleiades_cache/.

    PYTHONUTF8=1 python scripts/labels/provenance_audit.py
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO / "scripts" / "corpus"))
sys.path.insert(0, str(REPO / "scripts" / "labels"))
import label_mapping as lm  # noqa: E402
from hard_text_review import fetch_cdli  # noqa: E402

FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT = REPO / "data" / "label_review"
PCACHE = REPO / "data" / "pleiades_cache"
MAX_KM = 5.0
UA = {"User-Agent": "research-script"}


def city_table() -> pd.DataFrame:
    import oracc_parser
    p = Path(oracc_parser.__file__).parent / "enriched_data" / "provenience.csv"
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def parser_city(raw: str) -> str:
    from oracc_parser.metadata import populate
    populate._ensure_loaded()
    return populate._get_city(raw, "audit", "audit").city_name if raw else ""


def pleiades(pid: str) -> str:
    pid = (pid or "").strip()
    if not pid.isdigit():
        return ""
    PCACHE.mkdir(parents=True, exist_ok=True)
    f = PCACHE / f"{pid}.json"
    if not f.exists():
        try:
            req = urllib.request.Request(f"https://pleiades.stoa.org/places/{pid}/json", headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                f.write_bytes(r.read())
            time.sleep(0.5)
        except Exception as e:  # noqa: BLE001
            return f"(error {e.__class__.__name__})"
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("title", "")
    except Exception:  # noqa: BLE001
        return ""


def km(a, b) -> float:
    (la1, lo1), (la2, lo2) = a, b
    r = 6371.0
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def main() -> None:
    df = pd.read_parquet(FROZEN, columns=["id", "project", "provenance_norm", "split_provenance"])
    df["text_id"] = df.id.str.split("_").str[-1]
    df = lm.attach_catalogue_fields(df, fields=("provenience", "pleiades_id", "pleiades_coord"))
    df["raw"] = df.raw_provenience.fillna("")
    raws = sorted(df.raw.unique())
    pc = {r: parser_city(r) for r in raws}
    df["city"] = [lm.normalize_provenance(pc[r], r) for r in df.raw]   # before rare cutoff
    ct = city_table().drop_duplicates("raw_provenience").set_index("raw_provenience")

    rows = []
    for (city, raw), g in df.groupby(["city", "raw"]):
        if city in ("Uncertain", ""):
            continue
        tab = ct.loc[raw] if raw in ct.index else None
        sample = next((t for t in g.text_id if t.startswith("P")), "")
        rec = fetch_cdli(sample) if sample else None
        prov = (rec or {}).get("provenience") or {}
        rows.append({"city": city, "label": g.provenance_norm.mode().iat[0], "raw": raw,
                     "n_texts": len(g), "projects": ",".join(sorted(g.project.unique())),
                     "table_pleiades": (tab["pleiades_id"].strip() if tab is not None else ""),
                     "table_lat": (tab["lat"] if tab is not None else ""),
                     "table_lon": (tab["lon"] if tab is not None else ""),
                     "cat_pleiades": ",".join(sorted({p.strip() for p in g.pleiades_id if p.strip()})),
                     "cdli_sample": sample, "cdli_prov_id": str(prov.get("id", "")),
                     "cdli_prov": prov.get("provenience", "")})
    a = pd.DataFrame(rows)
    ids = sorted({p for col in ("table_pleiades", "cat_pleiades") for v in a[col] for p in str(v).split(",") if p.strip().isdigit()})
    titles = {p: pleiades(p) for p in ids}
    a["pleiades_titles"] = [", ".join(sorted({titles.get(p, "") for p in (str(r.table_pleiades) + "," + str(r.cat_pleiades)).split(",") if p.strip().isdigit()})) for r in a.itertuples()]
    a.to_csv(OUT / "provenance_audit.csv", index=False, encoding="utf-8-sig")

    flags = []
    # 1. shared Pleiades id across city labels
    pid_city: dict[str, set] = {}
    for r in a.itertuples():
        for p in (str(r.table_pleiades) + "," + str(r.cat_pleiades)).split(","):
            if p.strip().isdigit():
                pid_city.setdefault(p.strip(), set()).add(r.city)
    for p, cs in pid_city.items():
        if len(cs) > 1:
            flags.append({"evidence": "same Pleiades id", "key": f"{p} ({titles.get(p, '')})",
                          "cities": " | ".join(sorted(cs))})
    # 2. coordinates
    co = {}
    for r in a.itertuples():
        try:
            co.setdefault(r.city, (float(r.table_lat), float(r.table_lon)))
        except ValueError:
            pass
    for c1, c2 in itertools.combinations(sorted(co), 2):
        d = km(co[c1], co[c2])
        if d < MAX_KM:
            flags.append({"evidence": f"coordinates {d:.1f} km apart", "key": "",
                          "cities": f"{c1} | {c2}"})
    # 3. CDLI provenience id shared
    for pid, g in a[a.cdli_prov_id != ""].groupby("cdli_prov_id"):
        if g.city.nunique() > 1:
            flags.append({"evidence": "same CDLI provenience", "key": f"{pid} ({g.cdli_prov.iat[0]})",
                          "cities": " | ".join(sorted(g.city.unique()))})
    fl = pd.DataFrame(flags).drop_duplicates()
    fl.to_csv(OUT / "provenance_audit_flags.csv", index=False, encoding="utf-8-sig")
    cnt = df[~df.city.isin(["Uncertain", ""])].groupby("city").size()
    print(f"{a.city.nunique()} city labels before the cutoff ({(cnt >= 20).sum()} with >= 20 texts), "
          f"{len(a)} label x spelling rows, {len(ids)} Pleiades ids")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(fl.to_string(index=False))
    for cs in fl.cities:
        for c in cs.split(" | "):
            print(f"  {c}: {cnt.get(c, 0)} texts")


if __name__ == "__main__":
    main()
