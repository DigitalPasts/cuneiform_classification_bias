"""
Regenerate the paper's tables and figures, in dependency order.

Stages (run from the repository root, in the analysis environment, requirements.txt):

    python scripts/reproduce.py                  # analyses: every table and figure from the
                                                 # committed run outputs (CPU, no training)
    python scripts/reproduce.py --skip-slow      # the same without the class-project
                                                 # overlap analysis and the cross-editor test
    python scripts/reproduce.py baselines        # refit the n-gram baselines, then analyses
    python scripts/reproduce.py data             # rebuild the dataset from ORACC (network,
                                                 # ~1 h), then the real-token sensitivity check
    python scripts/reproduce.py --dry-run [...]  # print the commands without running them

The transformer grid (GPU) is not run from here: see README.md, "Training the transformers".
Its per-run outputs are committed under results/models/, so the analyses need no GPU.

Figure 1 (the four word levels) needs a cuneiform font that is not distributed with the
repository; pass --cuneiform-font path/to/Assurbanipal.ttf to include it (see
scripts/analysis/word_levels_figure.py for the font and its credit line).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# (script, arguments, what it produces in the paper)
DATA = [
    ("scripts/download/download_data.py", [], "ORACC projects from the pinned Zenodo record -> oracc_data/"),
    ("scripts/census/validate_data.py", ["--fresh"], "per-text coverage census -> data/census/"),
    ("scripts/corpus/build_dataset.py", ["-b", "0.5", "-r", "10"], "parsed corpus -> data/dataset/, data/flat_cache/"),
    ("scripts/corpus/unicode_masked.py", [], "mask-aligned Unicode level -> data/flat_cache/"),
    # The splits are NOT redrawn: freeze_dataset.py reads the committed data/dataset/splits.csv
    # (the provenience split was redrawn after a label fix, scripts/corpus/resplit_provenance.py).
    ("scripts/corpus/freeze_dataset.py", [], "frozen corpus -> data/dataset/frozen/"),
    ("scripts/corpus/chunk_corpus.py", [], "chunked corpus -> data/dataset/chunked/"),
    ("scripts/analysis/sensitivity_real_tokens.py", [], "real-token sensitivity -> results/sensitivity/"),
    ("scripts/analysis/sensitivity_real_tokens.py", ["--test-set", "length-bands"], "same, length-banded test set"),
]

BASELINES = [
    ("scripts/analysis/baseline_clf.py", ["--chunked"], "NB/LR baselines -> results/baselines/chunked/"),
]

ANALYSES = [
    # first: results_table.py and results_figure.py read its project-majority scores
    ("scripts/analysis/project_controls.py", [], "Table tab:project-controls (project-majority baseline, "
     "label information given the project) -> results/information/"),
    ("scripts/analysis/results_table.py", [], "Table tab:main, tab:chunk -> results/results_tables.tex"),
    ("scripts/analysis/results_figure.py", [], "Figure fig:results"),
    ("scripts/analysis/bootstrap_ci.py", [], "Appendix test-sampling CIs -> results/bootstrap/"),
    ("scripts/analysis/bootstrap_figure.py", [], "Figure fig:boot-pairs"),
    ("scripts/analysis/error_analysis.py", [], "Figure fig:errors, Table tab:errors -> results/errors/"),
    ("scripts/analysis/confusion_figure.py", [], "Figure fig:confusions"),
    ("scripts/analysis/perclass_text.py", [], "per-class scores -> results/perclass/"),
    ("scripts/analysis/extra_results.py", [], "Figures fig:bands, fig:perclass"),
    ("scripts/analysis/cost_figure.py", [], "Figure fig:cost"),
    ("scripts/analysis/lr_figure.py", [], "Figure fig:lr"),
    ("scripts/analysis/e30_table.py", [], "Tables tab:e30, tab:e30-lr"),
    ("scripts/analysis/init_compare.py", [], "Table tab:init"),
    ("scripts/analysis/tokenizer_table.py", [], "Table tab:tokenizers"),
    ("scripts/analysis/sensitivity_table.py", [], "Table tab:sensitivity"),
    ("scripts/analysis/contamination_scores.py", [], "Appendix pretraining data"),
    ("scripts/analysis/class_figure.py", [], "Figure fig:classes"),
    ("scripts/analysis/chunking_figure.py", [], "Figure fig:chunking"),
    ("scripts/analysis/project_label_shares.py", [], "Figure fig:shares"),
    ("scripts/analysis/level_information.py", [], "Table tab:mi (label information per level)"),
    ("scripts/analysis/heldout_information.py", [], "Table tab:heldout-information (label information on unseen texts)"),
    ("scripts/analysis/prediction_checks.py", [], "accuracy against the project majority, encoders' lead on Unicode, "
     "classes missing from resamples -> results/bootstrap/"),
    ("scripts/analysis/near_duplicates.py", [], "near-duplicates across the splits (Limitations)"),
]

SLOW = [
    ("scripts/analysis/project_overlap.py", [], "class-project overlap (~12 min)"),
    ("scripts/analysis/cross_editor.py", [], "cross-editor test, n-gram baselines; cells of tab:editor-cells (~20 min on 12 cores) "
     "-> results/heldout/"),
    ("scripts/analysis/cross_editor_stats.py", [], "Table tab:editors "
     "-> results/heldout/cross_editor_table.tex"),
]


def run(steps: list[tuple[str, list[str], str]], dry: bool) -> None:
    env = {**os.environ, "PYTHONUTF8": "1"}
    for script, args, what in steps:
        cmd = [sys.executable, script, *args]
        print(f"\n=== {what}\n$ python {script} {' '.join(args)}".rstrip(), flush=True)
        if dry:
            continue
        t0 = time.time()
        r = subprocess.run(cmd, cwd=REPO, env=env)
        if r.returncode != 0:
            sys.exit(f"FAILED ({r.returncode}): {script}")
        print(f"--- done in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", choices=["analyses", "baselines", "data"], default="analyses",
                    help="analyses (default); baselines = refit baselines + analyses; "
                         "data = rebuild the dataset + sensitivity check, then baselines + analyses")
    ap.add_argument("--skip-slow", action="store_true", help="skip the class-project overlap analysis (~12 min) and the cross-editor test (~20 min)")
    ap.add_argument("--cuneiform-font", type=Path, default=None,
                    help="cuneiform font for Figure 1 (scripts/analysis/word_levels_figure.py)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args()

    steps: list[tuple[str, list[str], str]] = []
    if args.stage == "data":
        steps += DATA
    if args.stage in ("data", "baselines"):
        steps += BASELINES
    steps += ANALYSES
    if not args.skip_slow:
        steps += SLOW
    if args.cuneiform_font:
        steps.append(("scripts/analysis/word_levels_figure.py",
                      ["--cuneiform-font", str(args.cuneiform_font)], "Figure 1 / tab:levels"))
    run(steps, args.dry_run)
    print("\nAll steps finished. Figures: docs/figures/; tables: results/ (see README.md).")


if __name__ == "__main__":
    main()
