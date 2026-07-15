"""
Per-project descriptive stats for a chosen (break x coverage x min-length) corpus.

Reports, for the filtered corpus (default = the chosen dataset break_t=0.5,
coverage>=0.5, min_tokens>=20), broken down by project:

  1. ID-type counts — how many text_ids are P- / Q- / X-numbers.
     (ORACC/CDLI convention: P = published physical artifact, Q = composite/
     reconstructed text, X = ORACC-internal id with no CDLI number.)

  2. Average text length AFTER filtering broken + UNK tokens — i.e. the count of
     tokens that survive both filters at this break level (present-and-unbroken =
     has a real normalization value or is masked, AND break_perc <= break_t). This
     is coverage * total, read from the census, so it matches everything else.
     Reported alongside the raw total-token length for comparison.

All quantities come from the census (data/census/data_validation_per_text.csv), so no
re-parsing is needed. Writes results/corpus_stats_by_project.csv and prints a
corpus-wide summary.

    PYTHONUTF8=1 python scripts/analysis/corpus_stats.py                    # chosen dataset
    PYTHONUTF8=1 python scripts/analysis/corpus_stats.py -b 1.0 -c 0.8 -m 10 --level norm
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import pandas as pd

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
CENSUS_CSV = REPO_ROOT / "data" / "census" / "data_validation_per_text.csv"
OUT_CSV = REPO_ROOT / "results" / "corpus_stats_by_project.csv"
LEVEL_TAG = {"norm": "nm", "lemma": "lm", "translit": "tl"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--break-t", type=float, default=0.5)
    ap.add_argument("-c", "--coverage", type=float, default=0.5)
    ap.add_argument("-m", "--min-tokens", type=int, default=20)
    ap.add_argument("--level", choices=list(LEVEL_TAG), default="norm")
    args = ap.parse_args()

    if not CENSUS_CSV.exists():
        sys.exit(f"Census not found: {CENSUS_CSV}. Run scripts/census/validate_data.py first.")
    census = pd.read_csv(CENSUS_CSV)

    cov_col = f"{LEVEL_TAG[args.level]}_cov_{args.break_t:.1f}"
    df = census[(census["n_tokens"] >= args.min_tokens)
                & (census[cov_col] >= args.coverage - 1e-9)].copy()

    # 1. ID type = first char of text_id (P / Q / X, else Other).
    first = df["text_id"].astype(str).str[0].str.upper()
    df["id_type"] = first.where(first.isin(["P", "Q", "X"]), "Other")

    # 2. Effective length = tokens surviving broken+UNK filter = coverage * total.
    df["eff_len"] = df[cov_col] * df["n_tokens"]

    df["umbrella"] = df["project"].astype(str).str.split("-").str[0]

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "umbrella": g["umbrella"].iloc[0],
            "n_texts": len(g),
            "n_P": int((g["id_type"] == "P").sum()),
            "n_Q": int((g["id_type"] == "Q").sum()),
            "n_X": int((g["id_type"] == "X").sum()),
            "n_other": int((g["id_type"] == "Other").sum()),
            "avg_total_tokens": round(g["n_tokens"].mean(), 1),
            "avg_eff_len": round(g["eff_len"].mean(), 1),
            "median_eff_len": round(g["eff_len"].median(), 1),
        })

    by_proj = (df.groupby("project").apply(agg, include_groups=False)
                 .reset_index().sort_values("n_texts", ascending=False))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    by_proj.to_csv(OUT_CSV, index=False, encoding="utf-8")

    # ---- corpus-wide summary ----
    n = len(df)
    it = df["id_type"].value_counts()
    print(f"Corpus: break_t={args.break_t}, coverage>={args.coverage:.0%}, "
          f"min_tokens>={args.min_tokens}, level={args.level}")
    print(f"  {n:,} texts across {df['project'].nunique()} projects "
          f"({df['umbrella'].nunique()} umbrellas)\n")
    print("[1] ID types (whole corpus):")
    for t in ("P", "Q", "X", "Other"):
        c = int(it.get(t, 0))
        if c:
            print(f"    {t}: {c:>6,}  ({c/n:.1%})")
    print(f"\n[2] Text length (level={args.level}):")
    print(f"    avg total tokens          : {df['n_tokens'].mean():.1f}")
    print(f"    avg effective (post-filter): {df['eff_len'].mean():.1f}  "
          f"(median {df['eff_len'].median():.1f})")
    print(f"    -> avg retained fraction   : {df['eff_len'].sum()/df['n_tokens'].sum():.1%}")
    print(f"\nPer-project table -> {OUT_CSV}  ({len(by_proj)} projects)")
    print("\nTop 20 projects by size:")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(by_proj.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
