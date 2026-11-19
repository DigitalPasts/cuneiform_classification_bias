"""
Calibrate the chunk size (normalization words per chunk) for chunk_corpus.py.

For each candidate cap: chunk the frozen corpus, tokenize every chunk with every model's
tokenizer AS TRAINED (subword vocab extension applied, extension words taken from the
genre TRAIN chunks), and report the share of chunks still longer than the model's
max_len at each level. The chosen cap is the largest one where every model x level has
<= 1% of chunks over its limit. Tokenizers only (CPU); no models are loaded.

    python scripts/models/calibrate_chunk_cap.py [--caps 120 150 180 200]
Writes data/dataset/chunked/cap_calibration.csv (tracked: it documents the decision).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C
import data as D

sys.path.insert(0, str(C.REPO_ROOT / "scripts" / "corpus"))
import chunk_corpus as CC

LIMIT_SHARE = 0.01


def extended_tokenizer(model_key: str, train_texts: list[str]):
    """The tokenizer as train.py sees it (same rule as modeling.maybe_extend_vocab)."""
    from transformers import AddedToken, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODELS[model_key]["hf"])
    if C.EXTEND_VOCAB and C.MODELS[model_key]["family"] == "subword":
        cnt = Counter(w for t in train_texts for w in t.split())
        new = []
        for w, f in cnt.most_common():
            if f < C.MIN_TOKEN_FREQ:
                break
            p = tok.tokenize(w)
            if len(p) > 1 or (tok.unk_token is not None and tok.unk_token in p):
                new.append(w)
                if len(new) >= C.MAX_NEW_TOKENS:
                    break
        tok.add_tokens([AddedToken(w, single_word=True) for w in new])
    return tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", type=int, nargs="*", default=[120, 150, 180, 200])
    ap.add_argument("--models", nargs="*", default=list(C.MODELS))
    ap.add_argument("--levels", nargs="*", default=list(C.LEVELS))
    ap.add_argument("--extra-max-len", nargs="*", default=[], metavar="MODEL=N",
                    help="also score these alternative limits, e.g. byt5=2048")
    ap.add_argument("--out", type=Path,
                    default=C.REPO_ROOT / "data" / "dataset" / "chunked" / "cap_calibration.csv")
    args = ap.parse_args()
    extra = {}
    for kv in args.extra_max_len:
        k, v = kv.split("=")
        extra.setdefault(k, []).append(int(v))

    frozen = pd.read_parquet(C.FROZEN)
    rows = []
    for cap in args.caps:
        ch, info = CC.chunk_corpus(frozen, cap)
        n_split = ch.loc[ch["split_into"] > 1, "parent_id"].nunique()
        print(f"\n== cap {cap}: {len(ch):,} units, {n_split:,} texts split, "
              f"{info['n_dropped_chunks']} chunks dropped", flush=True)
        for level in args.levels:
            col, unseg = C.LEVELS[level]
            texts = ch[col].fillna("").astype(str)
            if unseg:
                texts = texts.map(D.unsegment)
            texts = texts.tolist()
            train = [t for t, s in zip(texts, ch["split_genre"]) if s == "train"]
            for mk in args.models:
                tok = extended_tokenizer(mk, train)
                lens = np.array([len(x) for x in tok(texts, truncation=False)["input_ids"]])
                for ml in [C.MODELS[mk]["max_len"], *extra.get(mk, [])]:
                    over = float((lens > ml).mean())
                    lost = float(np.clip(lens - ml, 0, None).sum() / lens.sum())
                    rows.append({"cap": cap, "level": level, "model": mk, "max_len": ml,
                                 "configured": ml == C.MODELS[mk]["max_len"],
                                 "n_units": len(texts), "n_texts_split": n_split,
                                 "n_dropped_chunks": info["n_dropped_chunks"],
                                 "p50": int(np.median(lens)),
                                 "p99": int(np.percentile(lens, 99)), "max": int(lens.max()),
                                 "share_over_limit": round(over, 4),
                                 "share_tokens_lost": round(lost, 4)})
                    print(f"  {level:15} {mk:9} p50={rows[-1]['p50']:<5} "
                          f"p99={rows[-1]['p99']:<5} over {ml}: {over:6.2%}  "
                          f"tokens lost: {lost:6.2%}", flush=True)

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8")
    # the verdict uses each model's CONFIGURED max_len only (--extra-max-len rows are
    # for comparison)
    worst = out[out["configured"]].groupby("cap")["share_over_limit"].max()
    ok = worst[worst <= LIMIT_SHARE]
    print("\nworst model x level share over the configured limit, per cap:", worst.to_dict())
    print(f"largest cap with every cell <= {LIMIT_SHARE:.0%} over: "
          f"{ok.index.max() if len(ok) else 'none'}")


if __name__ == "__main__":
    main()
