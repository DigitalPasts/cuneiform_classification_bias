"""
Tables and numbers for the held-out-project evaluation (paper Sec. res-heldout and
Appendix app:heldout).

Reads results/heldout/{project,umbrella}_{summary,perclass,preds}.csv (NB/LR,
heldout_projects.py) and results/heldout/mmbert/<scheme>_f<k>_<level>/*_test_text_preds.csv
(mmBERT on genre, heldout_projects_mmbert.py; pooled over the 5 folds of each scheme),
and writes results/heldout/heldout_table.tex. Prints the numbers quoted in the text.

    PYTHONUTF8=1 python scripts/analysis/heldout_table.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
H = REPO / "results" / "heldout"
LEVELS = [("transliteration", "Translit."), ("lemmatization", "Lemma."),
          ("normalization", "Normal."), ("unseg_unicode", "Unicode")]
TASKS = [("genre", "Genre"), ("provenance", "Provenience"), ("period", "Period")]


def mmbert_rows() -> pd.DataFrame:
    rows = []
    folds = pd.read_csv(H / "mmbert" / "folds.csv")
    classes = sorted(folds["genre_norm"].unique())
    for scheme in ("random", "grouped"):
        for lv, _ in LEVELS:
            fs = sorted((H / "mmbert").glob(f"{scheme}_f*_{lv}/*_test_text_preds.csv"))
            if len(fs) < 5:
                continue
            p = pd.concat([pd.read_csv(f, keep_default_na=False) for f in fs])
            assert p["id"].is_unique and len(p) == len(folds), (scheme, lv, len(p))
            rows.append({"task": "genre", "level": lv, "group": "project", "scheme": scheme,
                         "model": "mmbert", "n_texts": len(p),
                         "accuracy": accuracy_score(p.gold, p.pred),
                         "f1_macro": f1_score(p.gold, p.pred, labels=classes, average="macro",
                                              zero_division=0)})
    return pd.DataFrame(rows)


def main() -> None:
    s = pd.read_csv(H / "project_summary.csv")
    m = mmbert_rows()
    allr = pd.concat([s, m], ignore_index=True)
    w = allr.pivot_table(index=["task", "level", "model"], columns="scheme",
                         values="f1_macro").reset_index()
    w["drop"] = w["random"] - w["grouped"]
    print(w.round(3).to_string(index=False))
    for t, _ in TASKS:
        x = w[(w.task == t) & w.model.isin(["nb", "lr"])]
        print(f"{t}: NB/LR drop {x['drop'].min():.3f}--{x['drop'].max():.3f}; "
              f"grouped {x.grouped.min():.3f}--{x.grouped.max():.3f}")
    meta = s.groupby("task")[["n_texts", "n_classes", "n_groups", "n_unseen_class"]].max()
    print(meta)
    if (H / "umbrella_summary.csv").exists():
        u = pd.read_csv(H / "umbrella_summary.csv")
        uw = u.pivot_table(index=["task", "level", "model"], columns="scheme",
                           values="f1_macro").reset_index()
        uw["drop"] = uw["random"] - uw["grouped"]
        print("umbrella:\n", uw.round(3).to_string(index=False))
        print(u.groupby("task")[["n_texts", "n_classes", "n_groups"]].max())

    # per-class drops (LR, mean over levels)
    pc = pd.read_csv(H / "project_perclass.csv")
    pc = pc[pc.model == "lr"].pivot_table(index=["task", "label"], columns="scheme",
                                          values="f1").reset_index()
    pc["drop"] = pc["random"] - pc["grouped"]
    for t, _ in TASKS:
        x = pc[pc.task == t].sort_values("drop", ascending=False)
        print(t, "largest per-class drops (LR, mean over levels):",
              x.head(4)[["label", "random", "grouped", "drop"]].round(2).to_dict("records"))

    # LaTeX: rows task x level; columns NB, LR (and mmBERT on genre): random / grouped
    out = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
           r" & & NB & LR & mmBERT \\", r"\midrule"]
    for t, tn in TASKS:
        for i, (lv, ln) in enumerate(LEVELS):
            cells = []
            for mdl in ("nb", "lr", "mmbert"):
                r = w[(w.task == t) & (w.level == lv) & (w.model == mdl)]
                if r.empty:
                    cells.append("--")
                else:
                    r = r.iloc[0]
                    cells.append(f"{r.random:.2f} / {r.grouped:.2f}".replace("0.", "."))
            out.append((tn if i == 0 else "") + f" & {ln} & " + " & ".join(cells) + r" \\")
        out.append(r"\addlinespace")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Macro-F1 per text with 5-fold cross-validation, folds stratified by label "
            r"(random) / folds that keep each ORACC project in one fold (grouped). Same texts "
            r"and classes in both; classes drawn from at least two projects only. mmBERT: genre, "
            r"one seed.}",
            r"\label{tab:heldout}", r"\end{table}"]
    (H / "heldout_table.tex").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
