"""
Apply the manual review of the hard test texts (2026-12-13) and analyse the error
patterns it points to (paper Appendix app:errors).

Inputs: data/label_review/hard_texts_review.csv (hard_text_review.py) and
data/label_review/hard_texts_review_notes.json (the reviewer's notes, verbatim, and the
verdict / corrected label derived from them for every hard genre text).

1. Writes the notes, verdicts and corrected labels into hard_texts_review.csv.
2. Corrected-label evaluation (cf. Northcutt et al. 2021): the predictions are unchanged;
   only the gold labels of the test set are corrected, so the corrected scores show how
   much the label errors in the test set cost each system. Corrections:
   - genre: the reviewed hard texts (corrected_label; 'Uncertain' drops the text), and the
     genre-map errors the review found, applied to EVERY test text with those raw values
     (subgenre 'Delivery note' -> Administrative; 'Work contract', 'Work Contract',
     'Work-contract', 'Collection of loans' -> Administrative);
   - provenience: 'Tell Billa' and 'Šibaniba' are one site (Šibaniba = modern Tell Billa),
     split into two classes by the city mapping; merged in gold and predictions.
   Training labels are NOT corrected (that needs a rebuild and retraining).
3. Period and provenience confusion patterns of the hard texts (continuous periods;
   neighbouring cities; canonical, i.e. copied, genres).

Writes results/errors/corrected_scores.csv, results/errors/review_patterns.json, and
results/errors/corrected_genre_table.tex; prints the numbers quoted in the paper.

    PYTHONUTF8=1 python scripts/labels/apply_review.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.insert(0, str(REPO / "scripts" / "corpus"))
import label_mapping as lm  # noqa: E402

REV = REPO / "data" / "label_review" / "hard_texts_review.csv"
NOTES = REPO / "data" / "label_review" / "hard_texts_review_notes.json"
ERR = REPO / "results" / "errors" / "text_errors.csv"
RUN_DIR = REPO / "results" / "models" / "runs"
BASE_DIR = REPO / "results" / "baselines" / "chunked" / "preds"
SEL = REPO / "results" / "models" / "selected_lr.csv"
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT = REPO / "results" / "errors"
MODELS = ["nb", "lr", "mmbert", "camelbert", "mdeberta", "canine", "byt5"]
NAMES = {"nb": "NB", "lr": "LR", "mmbert": "mmBERT", "camelbert": "CAMeLBERT",
         "mdeberta": "mDeBERTa", "canine": "CANINE", "byt5": "ByT5"}
LEVELS = [("transliteration", "Translit."), ("lemmatization", "Lemma."),
          ("normalization", "Normal."), ("unseg_unicode", "Unicode")]

MAP_FIX = {"Delivery note": "Administrative", "Work contract": "Administrative",
           "Work Contract": "Administrative", "Work-contract": "Administrative",
           "Collection of loans": "Administrative"}
SAME_SITE = {"Tell Billa": "Šibaniba"}
CANONICAL = {"Literary", "Scholarly", "Astronomical", "Lexical", "Royal Inscription",
             "Ritual/Incantation"}
CHAIN = {"Neo-Babylonian", "Achaemenid", "Hellenistic"}
ASSYRIA = {"Assur", "Nineveh", "Nimrud", "Kār-Tukultī-Ninurta", "Šibaniba", "Tell Billa",
           "Tell Rimah", "Dur-Katlimmu", "Huzirina", "Guzana", "Balāwāt", "Tell 'Ali",
           "Tell Chuera", "Ma'allanate", "Marqasu", "Dur-Sharrukin"}
BABYLONIA = {"Babylon", "Borsippa", "Kish", "Kutha", "Larsa", "Nippur", "Sippar", "Ur", "Uruk",
             "Tell Khaiber"}


def region(city: str) -> str:
    return "Assyria" if city in ASSYRIA else "Babylonia" if city in BABYLONIA else "other"


def preds(task: str) -> dict[tuple[str, str], list[pd.Series]]:
    sel = pd.read_csv(SEL).set_index(["model", "task", "level"])["selected_lr"]
    out = {}
    for m in MODELS:
        for lv, _ in LEVELS:
            if m in ("nb", "lr"):
                fs = [BASE_DIR / f"{m}_{task}_{lv}_test_text_preds.csv"]
            else:
                lr = sel[(m, task, lv)]
                fs = sorted(RUN_DIR.glob(f"{m}_{task}_{lv}_lr{lr:.0e}_s*_test_text_preds.csv"))
                assert len(fs) == 3
            out[(m, lv)] = [pd.read_csv(f, keep_default_na=False).set_index("id")["pred"]
                            for f in fs]
    return out


def score(gold: pd.Series, systems, relabel=None) -> dict:
    res = {}
    for key, ps in systems.items():
        vals = []
        for p in ps:
            p = p.loc[gold.index]
            if relabel:
                p = p.replace(relabel)
            vals.append(f1_score(gold, p, average="macro", zero_division=0))
        res[key] = float(np.mean(vals))
    return res


def main() -> None:
    rev = pd.read_csv(REV, keep_default_na=False)
    js = json.loads(NOTES.read_text(encoding="utf-8"))
    notes, gv = js["notes"], js["genre"]
    key = rev.task + "|" + rev.id
    rev["review_notes"] = key.map(notes).fillna(rev["review_notes"])
    g = rev.task == "genre"
    # texts that became hard only after a rerun may not be reviewed yet (blank verdict)
    rev.loc[g, "review_verdict"] = rev.loc[g, "id"].map(lambda i: gv.get(i, ["", ""])[0])
    rev.loc[g, "corrected_label"] = rev.loc[g, "id"].map(lambda i: gv.get(i, ["", ""])[1])
    todo = rev.loc[g & ~rev.id.isin(gv), "id"].tolist()
    if todo:
        print(f"!! {len(todo)} hard genre texts not reviewed yet: {todo}")
    rev.to_csv(REV, index=False, encoding="utf-8-sig")
    print(f"notes written for {int(key.isin(notes).sum())} rows")

    # ---- genre review summary
    gr = rev[g].copy()
    gr = gr[gr.review_verdict != ""]
    gr["kind"] = gr.review_verdict.str.split(":").str[0]
    print("\ngenre verdicts:", gr.kind.value_counts().to_dict())
    print(gr.review_verdict.value_counts().to_string())
    wrong = gr[gr.kind.str.startswith("wrong")]
    print("wrong labels by project:", wrong.project.value_counts().to_dict())
    print("wrong: gold -> corrected:", (wrong.gold + " -> " + wrong.corrected_label).value_counts().to_dict())
    print("wrong among unanimous/consistent:", int(wrong.unanimous.astype(str).eq("True").sum()),
          int(wrong.consistent.astype(str).eq("True").sum()), "of", len(wrong))
    print("corrected label = modal wrong prediction:",
          int((wrong.corrected_label == wrong.modal_wrong).sum()), "of", len(wrong))
    for col in ("unanimous", "consistent"):
        sub = gr[gr[col].astype(str) == "True"]
        print(f"  among {col} ({len(sub)}): wrong label {int(sub.kind.str.startswith('wrong').sum())}")

    # ---- corrected-label evaluation
    corpus = pd.read_parquet(FROZEN, columns=["id", "project"])
    corpus["text_id"] = corpus.id.str.split("_").str[-1]
    cat = lm.attach_catalogue_fields(corpus, fields=("genre", "genres", "subgenre"))
    raw = {r.id: lm.genre_source(r.raw_genre, r.genres, r.subgenre) for r in cat.itertuples()}
    rows = []
    # genre
    sys_g = preds("genre")
    first = next(iter(sys_g.values()))[0]
    gold0 = pd.read_csv(BASE_DIR / "lr_genre_transliteration_test_text_preds.csv",
                        keep_default_na=False).set_index("id")["gold"]
    gold1 = gold0.copy()
    n_map = 0
    for i in gold1.index:
        src, val = raw.get(i, ("none", ""))
        if src == "subgenre" and val in MAP_FIX and gold1[i] != MAP_FIX[val]:
            gold1[i] = MAP_FIX[val]
            n_map += 1
    rc = gr.set_index("id")["corrected_label"]
    n_rev = 0
    for i, c in rc.items():
        if c and i in gold1.index and gold1[i] != c:
            gold1[i] = c
            n_rev += 1
    keep = gold1 != "Uncertain"
    print(f"\ngenre test texts relabelled: {n_map} by the map fix, {n_rev} by review; "
          f"dropped {int((~keep).sum())}; changed in all {int((gold1 != gold0).sum())} of {len(gold0)}")
    s0 = score(gold0, sys_g)
    s1 = score(gold1[keep], sys_g)
    for k in s0:
        rows.append({"task": "genre", "model": k[0], "level": k[1], "original": s0[k],
                     "corrected": s1[k]})
    # provenience: merge the two names of one site
    sys_p = preds("provenance")
    gp0 = pd.read_csv(BASE_DIR / "lr_provenance_transliteration_test_text_preds.csv",
                      keep_default_na=False).set_index("id")["gold"]
    gp1 = gp0.replace(SAME_SITE)
    p0 = score(gp0, sys_p)
    p1 = score(gp1, sys_p, relabel=SAME_SITE)
    for k in p0:
        rows.append({"task": "provenance", "model": k[0], "level": k[1], "original": p0[k],
                     "corrected": p1[k]})
    cs = pd.DataFrame(rows)
    cs["delta"] = cs.corrected - cs.original
    cs.to_csv(OUT / "corrected_scores.csv", index=False)
    for t in ("genre", "provenance"):
        x = cs[cs.task == t]
        enc = x[~x.model.isin(["nb", "lr"])]
        print(f"{t}: delta all {x.delta.min():+.3f}..{x.delta.max():+.3f}, mean {x.delta.mean():+.3f}; "
              f"encoders mean {enc.delta.mean():+.3f}; baselines mean {x[x.model.isin(['nb','lr'])].delta.mean():+.3f}")
        # does the best model per level change?
        for lv, _ in LEVELS:
            y = x[x.level == lv]
            b0, b1 = y.loc[y.original.idxmax(), "model"], y.loc[y.corrected.idxmax(), "model"]
            if b0 != b1:
                print(f"   best model changes at {lv}: {b0} -> {b1}")
    gx = cs[cs.task == "genre"].pivot_table(index="model", columns="level", values="delta")
    print("genre delta by model x level:\n", gx.round(3))

    # LaTeX: corrected genre macro-F1 (change)
    x = cs[cs.task == "genre"].set_index(["model", "level"])
    out = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
           r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
           "Model & " + " & ".join(n for _, n in LEVELS) + r" \\", r"\midrule"]
    for m in MODELS:
        cells = []
        for lv, _ in LEVELS:
            r = x.loc[(m, lv)]
            d = r.corrected - r.original
            cells.append(f"{r.corrected:.3f} ({'+' if d >= 0 else '$-$'}{abs(d):.3f})".replace("0.", ".", 1).replace("(+0.", "(+.").replace("($-$0.", "($-$."))
        out.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Genre test macro-F1 per text with corrected test labels (change from "
            r"Table~\ref{tab:main} in parentheses). The predictions are those of the main "
            r"grid; only the gold labels of the test set are corrected.}",
            r"\label{tab:corrected}", r"\end{table}"]
    (OUT / "corrected_genre_table.tex").write_text("\n".join(out), encoding="utf-8")

    # ---- period / provenience patterns of the hard texts
    err = pd.read_csv(ERR)
    gen = pd.read_parquet(FROZEN, columns=["id", "genre_norm"]).set_index("id")["genre_norm"]
    pat = {}
    h = err[(err.task == "period") & err.hard].copy()
    h["genre"] = h.id.map(gen).fillna("")
    h["chain"] = h.gold.isin(CHAIN) & h.modal_wrong.isin(CHAIN)
    h["na_nb"] = h[["gold", "modal_wrong"]].apply(set, axis=1) == {"Neo-Assyrian", "Neo-Babylonian"}
    h["ma_na"] = h[["gold", "modal_wrong"]].apply(set, axis=1) == {"Middle Assyrian", "Neo-Assyrian"}
    h["canon"] = h.genre.isin(CANONICAL)
    rest = h[~h.chain]
    pat["period"] = {"hard": len(h), "chain_NB_Ach_Hel": int(h.chain.sum()),
                     "chain_pairs": (h[h.chain].gold + " -> " + h[h.chain].modal_wrong).value_counts().to_dict(),
                     "NA_NB": int(h.na_nb.sum()), "MA_NA": int(h.ma_na.sum()),
                     "rest": len(rest), "rest_canonical": int(rest.canon.sum()),
                     "rest_canonical_by_genre": rest[rest.canon].genre.value_counts().to_dict(),
                     "rest_noncanonical_pairs": (rest[~rest.canon].gold + " -> " + rest[~rest.canon].modal_wrong).value_counts().to_dict(),
                     "chain_canonical": int(h[h.chain].canon.sum()),
                     "all_canonical": int(h.canon.sum()),
                     "test_canonical_share": float(err[err.task == "period"].id.map(gen).isin(CANONICAL).mean())}
    h = err[(err.task == "provenance") & err.hard].copy()
    h["genre"] = h.id.map(gen).fillna("")
    h["rg"], h["rw"] = h.gold.map(region), h.modal_wrong.map(region)
    h["same"] = (h.rg == h.rw) & (h.rg != "other")
    h["canon"] = h.genre.isin(CANONICAL)
    rest = h[~h.same]
    pat["provenance"] = {"hard": len(h), "same_region": int(h.same.sum()),
                         "same_region_by_region": h[h.same].rg.value_counts().to_dict(),
                         "same_site_billa": int(((h.gold == "Tell Billa") & (h.modal_wrong == "Šibaniba")).sum()
                                                + ((h.gold == "Šibaniba") & (h.modal_wrong == "Tell Billa")).sum()),
                         "cross_region": len(rest),
                         "cross_region_pairs": (rest.rg + " -> " + rest.rw).value_counts().to_dict(),
                         "cross_region_canonical": int(rest.canon.sum()),
                         "cross_region_canonical_by_genre": rest[rest.canon].genre.value_counts().to_dict(),
                         "same_region_canonical": int(h[h.same].canon.sum()),
                         "all_canonical": int(h.canon.sum()),
                         "test_canonical_share": float(err[err.task == "provenance"].id.map(gen).isin(CANONICAL).mean())}
    (OUT / "review_patterns.json").write_text(json.dumps(pat, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + json.dumps(pat, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
