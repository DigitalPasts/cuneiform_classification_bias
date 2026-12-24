"""
Paper table of native tokenizer statistics (Appendix app:tokenizers, Table tab:tokenizers).

Per model and word level: fertility (tokens per whitespace word), unknown-token rate,
95th-percentile sequence length and the share of training units over the model's input
limit, all for the NATIVE tokenizers (results/models/tokenizer_audit.csv, written by
scripts/models/tokenizer_audit.py on the chunked training units; mDeBERTa under
transformers 4.57.6), plus the number of vocabulary items added for training (genre task,
from results/models/runs.csv; the other tasks differ by a few items).

Writes results/models/tokenizer_table.tex and prints the range of added items over tasks.

    PYTHONUTF8=1 python scripts/analysis/tokenizer_table.py
"""
from __future__ import annotations

import pandas as pd

import fig_style as S

AUDIT = S.REPO_ROOT / "results" / "models" / "tokenizer_audit.csv"
RUNS = S.REPO_ROOT / "results" / "models" / "runs.csv"
OUT = S.REPO_ROOT / "results" / "models" / "tokenizer_table.tex"
ORDER = ["mdeberta", "mmbert", "camelbert", "canine", "byt5"]
NAMES = {k: lab for k, lab, *_ in S.MODELS}
SHORT = {"transliteration": "Translit.", "lemmatization": "Lemma.",
         "normalization": "Normal.", "unseg_unicode": "Unicode"}


def main() -> None:
    a = pd.read_csv(AUDIT).set_index(["model", "level"])
    r = pd.read_csv(RUNS)
    added = r.groupby(["model", "task", "level"])["vocab_added"].first()
    spread = added.groupby(["model", "level"]).agg(lambda v: v.max() - v.min())
    print("added items: max difference between tasks per model x level:", int(spread.max()))
    out = [r"\begin{table}[h]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
           r"Model & Level & Fert. & UNK & p95 & Over & Added \\", r"\midrule"]
    for i, m in enumerate(ORDER):
        if i:
            out.append(r"\addlinespace")
        for j, (lv, short) in enumerate(SHORT.items()):
            x = a.loc[(m, lv)]
            out.append(" & ".join([
                NAMES[m] if j == 0 else "", short, f"{x['fertility']:.2f}",
                f"{100 * x['unk_rate']:.1f}\\%", f"{int(x['seq_p95']):,}",
                f"{100 * x['pct_truncated']:.1f}\\%",
                f"{int(added[(m, 'genre', lv)]):,}"]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Native tokenizer statistics on the training units: tokens per "
            r"whitespace word (Fert.), share of tokens that are the unknown token (UNK), "
            r"95th-percentile length in tokens (p95), and share of units longer than the "
            r"model's input limit (Over; 512 for the subword models, 2,048 for CANINE and "
            r"ByT5). Added: vocabulary items added for training (genre task; the other tasks "
            r"differ by at most " + str(int(spread.max())) + r" items).}",
            r"\label{tab:tokenizers}", r"\end{table}"]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(S.REPO_ROOT)}")


if __name__ == "__main__":
    main()
