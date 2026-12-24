"""
Paper table for the real-token threshold sensitivity (Appendix app:sensitivity).

Logistic regression, macro-F1 averaged over the four word levels, on the length-banded
test set (sensitivity_real_tokens.py --test-set length-bands): rows = training threshold
N >= 10, columns = task x test band (10-14 and 25+ real tokens). The paper reports only
thresholds and test lengths inside the corpus definition (>= 10 real tokens); the CSVs also
hold N = 5 and the 5-9 band. Also prints the numbers quoted in the appendix text.

Reads results/sensitivity/rerun_r10/{length_bands,real_tokens}_summary.csv.
Writes results/sensitivity/rerun_r10/sensitivity_table.tex.

    PYTHONUTF8=1 python scripts/analysis/sensitivity_table.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
DIR = REPO / "results" / "sensitivity" / "rerun_r10"
TASKS = [("genre", "Genre"), ("provenance", "Provenience"), ("period", "Period")]
BANDS = ["10-14", "25+"]
MODEL = "lr"
MIN_N = 10   # the paper reports only thresholds and test lengths inside the corpus (>= 10)


def main() -> None:
    b = pd.read_csv(DIR / "length_bands_summary.csv")
    b = b[(b["model"] == MODEL) & (b["N"] >= MIN_N)]
    m = b.groupby(["task", "band", "N"])["f1_macro"].mean()
    ns = sorted(b["N"].unique())

    out = [r"\begin{table}[h]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}c" + "cc" * len(TASKS) + "@{}}", r"\toprule",
           " & ".join([""] + [rf"\multicolumn{{2}}{{c}}{{{t}}}" for _, t in TASKS]) + r" \\",
           "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(TASKS))),
           " & ".join([r"$N_{\text{train}}$"] + [bd.replace("-", "--") for _ in TASKS for bd in BANDS]) + r" \\",
           r"\midrule"]
    for n in ns:
        cells = [f"{m[(t, bd, n)]:.3f}".lstrip("0") for t, _ in TASKS for bd in BANDS]
        out.append(" & ".join([str(n)] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Sensitivity to the real-token threshold: macro-F1 of logistic "
            r"regression (mean over the four word levels) by the minimum length of the training "
            r"texts ($N_{\text{train}}$, rows), on the test texts with 10--14 and with 25+ real "
            r"tokens ($N_{\text{test}}$, columns) from the length-banded test set.}",
            r"\label{tab:sensitivity}", r"\end{table}"]
    (DIR / "sensitivity_table.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    # numbers quoted in the text
    f = pd.read_csv(DIR / "real_tokens_summary.csv")
    f = f[f["N"] >= MIN_N]
    rng = f.groupby(["task", "level", "model"])["f1_macro"].agg(lambda v: v.max() - v.min())
    print(f"frozen25: test texts per task {f.groupby('task')['n_test'].first().to_dict()}; "
          f"macro-F1 range over N per cell: median {rng.median():.3f}, max {rng.max():.3f}")
    for t, _ in TASKS:
        short, long_ = m[(t, "10-14")], m[(t, "25+")]
        print(f"{t:11} N=10: 10-14 {short[10]:.3f} vs 25+ {long_[10]:.3f} "
              f"(gap {long_[10] - short[10]:+.3f}); 10-14 gain N=20->10 "
              f"{short[10] - short[20]:+.3f}; 25+ range over N {long_.max() - long_.min():.3f}")
    maj = b[b["N"] == 10].groupby(["task", "band"])["band_majority_share"].first()
    print("band majority share (10-14 vs 25+):",
          {t: (round(maj[(t, '10-14')], 2), round(maj[(t, '25+')], 2)) for t, _ in TASKS})
    print(f"Wrote {(DIR / 'sensitivity_table.tex').relative_to(REPO)}")


if __name__ == "__main__":
    main()
