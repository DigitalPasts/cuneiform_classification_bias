"""
Embedding-initialization follow-up (2026-12-23): scores and embedding diagnostics of the
added vocabulary on the Unicode level, after Zwebner et al. (2026, INLG) and Land &
Bartolo (2024).

Inputs: results/models/init_<init>/runs/*.json and *_emb.pt (run_grid.py --init ...),
and results/models/runs.csv (the main grid, "mean" init, no embeddings saved).

Per run, from <tag>_emb.pt (added rows + 1,000 fixed pretrained rows, before and after
training; the "after" weights are the best epoch's, the ones tested):
  drift_new / drift_base   median cosine similarity between a row's initial and final
                           vector, for the added tokens and for the pretrained sample
                           (how far fine-tuning moves an ordinary embedding)
  drift_new_rare/_freq     drift_new for the added tokens below / above the median
                           training frequency (all added tokens occur in training)
  norm_ratio_new / _base   median final/initial L2 norm
  pair_new_init/_final     median cosine similarity of 500 random pairs of distinct added
                           rows (1.0 at init under "mean": all added rows are identical)
  pair_base_final          the same for pairs of pretrained rows: the reference

Writes results/models/init_followup/{runs,scores,drift}.csv and prints both tables.

    python scripts/analysis/embedding_drift.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO / "results" / "models"
OUT = MODELS_DIR / "init_followup"
LEVEL = "unseg_unicode"
N_PAIRS = 500


def _pairs(x: torch.Tensor, seed: int) -> float:
    n = x.shape[0]
    g = torch.Generator().manual_seed(seed)
    i = torch.randint(0, n, (N_PAIRS * 2,), generator=g)
    j = torch.randint(0, n, (N_PAIRS * 2,), generator=g)
    keep = (i != j).nonzero().squeeze(1)[:N_PAIRS]
    return float(torch.nn.functional.cosine_similarity(x[i[keep]], x[j[keep]]).median())


def drift_row(pt: Path) -> dict:
    s = torch.load(pt)
    cos = torch.nn.functional.cosine_similarity
    d_new = cos(s["new_init"], s["new_final"])
    freq = s["train_freq"].float()
    med = freq.median()
    return {
        "n_new": len(s["tokens"]),
        "drift_new": float(d_new.median()),
        "drift_new_rare": float(d_new[freq < med].median()) if (freq < med).any() else None,
        "drift_new_freq": float(d_new[freq >= med].median()),
        "drift_base": float(cos(s["base_init"], s["base_final"]).median()),
        "norm_ratio_new": float((s["new_final"].norm(dim=1) / s["new_init"].norm(dim=1)).median()),
        "norm_ratio_base": float((s["base_final"].norm(dim=1) / s["base_init"].norm(dim=1)).median()),
        "pair_new_init": _pairs(s["new_init"], 0),
        "pair_new_final": _pairs(s["new_final"], 0),
        "pair_base_final": _pairs(s["base_final"], 1),
    }


def load_init_runs() -> pd.DataFrame:
    rows = []
    for d in sorted(MODELS_DIR.glob("init_*/runs")):
        if d.parent.name == OUT.name:
            continue
        for p in sorted(d.glob("*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            row = {k: r.get(k) for k in ("tag", "model", "task", "level", "lr", "seed",
                                         "test_text_f1_macro", "best_epoch", "wall_clock_s")}
            row["init"] = d.parent.name.removeprefix("init_")
            st = r.get("emb_init_stats") or {}
            row["init_covered"] = st.get("from_init")
            pt = p.with_name(p.stem + "_emb.pt")
            if pt.exists():
                row.update(drift_row(pt))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    runs = load_init_runs()
    if runs.empty:
        sys.exit("no runs in results/models/init_*/runs yet")
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "runs.csv", index=False, encoding="utf-8")

    # main grid at its fixed LRs: the "mean" condition on Unicode (all seeds), and the
    # transliteration, the level the Unicode is derived from
    main = pd.read_csv(MODELS_DIR / "runs.csv")
    fixed = pd.read_csv(MODELS_DIR / "fixed_lrs.csv")
    main = main.merge(fixed[["model", "task", "level", "lr"]], on=["model", "task", "level", "lr"])
    models = sorted(runs["model"].unique())
    main = main[main["model"].isin(models)]
    ref = (main[main["level"].isin([LEVEL, "transliteration"])]
           .groupby(["model", "task", "level"])["test_text_f1_macro"].agg(["mean", "std", "count"]))

    rows = []
    for (m, t), cell in runs.groupby(["model", "task"]):
        row = {"model": m, "task": t}
        for lvl, name in ((LEVEL, "grid_mean"), ("transliteration", "grid_translit")):
            if (m, t, lvl) in ref.index:
                r = ref.loc[(m, t, lvl)]
                row[f"{name}"], row[f"{name}_sd"], row[f"{name}_n"] = r["mean"], r["std"], r["count"]
        for init, c in cell.groupby("init"):
            row[init] = c["test_text_f1_macro"].mean()
            row[f"{init}_sd"] = c["test_text_f1_macro"].std(ddof=1) if len(c) > 1 else None
            row[f"{init}_n"] = len(c)
        rows.append(row)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False, encoding="utf-8")

    dcols = [c for c in ("drift_new", "drift_new_rare", "drift_new_freq", "drift_base",
                         "norm_ratio_new", "norm_ratio_base", "pair_new_init",
                         "pair_new_final", "pair_base_final") if c in runs]
    drift = runs.groupby(["model", "init", "task"])[dcols].mean().reset_index()
    drift.to_csv(OUT / "drift.csv", index=False, encoding="utf-8")

    with pd.option_context("display.width", 220, "display.max_columns", 40,
                           "display.float_format", "{:.3f}".format):
        print("Test macro-F1 per text (mean over seeds); grid_* = main grid at its fixed LRs")
        print(scores.to_string(index=False))
        print("\nEmbedding diagnostics (mean over seeds)")
        print(drift.to_string(index=False))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
