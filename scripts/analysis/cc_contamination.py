"""
Pretraining-contamination check: were ORACC / CDLI text pages of our corpus crawled by
Common Crawl (the source of FineWeb2 and DCLM, which make up 90% of mmBERT's first
pretraining phase)?

A crawl capture is necessary, not sufficient, for a text to be in a pretraining corpus:
the page must also pass language identification and quality filtering. FineWeb2 used
GlotLID with no Akkadian or Sumerian label (cuneiform script -> und_Xsux), so Akkadian
pages are either dropped or assigned to another language; English-language ORACC pages
with transliteration could enter English web data (DCLM / FineWeb). The count below is
therefore an upper bound on exposure through web pretraining data.

For every Common Crawl snapshot up to CC-MAIN-2024-18 (FineWeb2 covers summer 2013 to
April 2024), queries the public CDX index for the ORACC and CDLI domains, keeps captures
with HTTP 200, and extracts P/Q/X text numbers from their URLs. Resumable: one JSON file
of ids per (snapshot, domain) in results/contamination/cdx/.

    PYTHONUTF8=1 python scripts/analysis/cc_contamination.py
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT = REPO / "results" / "contamination"
CDX = OUT / "cdx"
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
LAST = "CC-MAIN-2024-18"
DOMAINS = ["oracc.museum.upenn.edu", "oracc.org", "cdli.ucla.edu",
           "cdli.mpiwg-berlin.mpg.de", "cdli.earth"]
ID_RE = re.compile(r"(?<![A-Za-z0-9])([PQX]\d{6})(?!\d)")
UA = {"User-Agent": "research-script"}


PAUSE = 8      # seconds between index requests; the CC index rate-limits fast clients


def get(url: str, tries: int = 6) -> str | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:          # no captures for this domain in this snapshot
                return ""
            # 429/503 = slow down: back off much longer than for other errors
            time.sleep((60 if e.code in (429, 503) else 10) * (k + 1))
        except Exception:  # noqa: BLE001
            time.sleep(10 * (k + 1))
    return None


def snapshots() -> list[str]:
    info = json.loads(get("https://index.commoncrawl.org/collinfo.json"))
    ids = sorted(c["id"] for c in info if c["id"].startswith("CC-MAIN-"))
    return [s for s in ids if s <= LAST]


def query(snap: str, dom: str) -> set[str] | None:
    base = f"https://index.commoncrawl.org/{snap}-index?url={dom}/*"
    meta = get(base + "&showNumPages=true")
    if meta is None:
        return None
    if not meta.strip():
        return set()
    try:
        pages = json.loads(meta)["pages"]
    except Exception:  # noqa: BLE001
        return None
    ids: set[str] = set()
    for p in range(pages):
        txt = get(base + f"&output=json&fl=url,status&page={p}")
        if txt is None:
            return None
        for line in txt.splitlines():
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:   # truncated response: retry this query later
                return None
            if r.get("status") == "200":
                ids.update(ID_RE.findall(r["url"]))
        time.sleep(PAUSE)
    return ids


def main() -> None:
    CDX.mkdir(parents=True, exist_ok=True)
    snaps = snapshots()
    print(f"{len(snaps)} snapshots up to {LAST}", flush=True)
    for s in snaps:
        for d in DOMAINS:
            f = CDX / f"{s}__{d}.json"
            if f.exists():
                continue
            ids = query(s, d)
            if ids is None:
                print(f"  {s} {d}: FAILED (rerun to retry)", flush=True)
                continue
            f.write_text(json.dumps(sorted(ids)))
            print(f"  {s} {d}: {len(ids)} ids", flush=True)
            time.sleep(PAUSE)

    rows = []
    for f in sorted(CDX.glob("*.json")):
        s, d = f.stem.split("__")
        for i in json.loads(f.read_text()):
            rows.append({"snapshot": s, "domain": d, "text_id": i})
    allids = pd.DataFrame(rows)
    corpus = pd.read_parquet(FROZEN, columns=["id", "split_genre", "split_provenance",
                                              "split_period"])
    corpus["text_id"] = corpus["id"].str.split("_").str[-1]
    seen = allids.groupby("text_id").agg(n_snapshots=("snapshot", "nunique"),
                                         domains=("domain", lambda x: ",".join(sorted(set(x)))))
    corpus = corpus.merge(seen, on="text_id", how="left")
    corpus["crawled"] = corpus["n_snapshots"].notna()
    corpus["oracc_crawled"] = corpus["domains"].fillna("").str.contains("oracc")
    corpus["cdli_crawled"] = corpus["domains"].fillna("").str.contains("cdli")
    corpus.to_csv(OUT / "crawled_texts.csv", index=False)
    done = len(list(CDX.glob("*.json")))
    summ = {"snapshots": len(snaps), "queries_done": done,
            "queries_total": len(snaps) * len(DOMAINS),
            "corpus_texts": len(corpus), "crawled_any": int(corpus.crawled.sum()),
            "crawled_oracc": int(corpus.oracc_crawled.sum()),
            "crawled_cdli": int(corpus.cdli_crawled.sum())}
    for t in ("genre", "provenance", "period"):
        te = corpus[corpus[f"split_{t}"] == "test"]
        summ[f"test_{t}"] = len(te)
        summ[f"test_{t}_crawled"] = int(te.crawled.sum())
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
