"""
Data-availability census for the ORACC bias study.

Question answered
-----------------
"How many texts do we have with all word levels *mostly intact* (esp.
normalization + lemmatization)?" — swept across break-tolerance thresholds and
with numbers / proper nouns masked (so their lack of norm/lemma does not count
against a text, since they will be masked in the experiments anyway).

Coverage definition (per text, per level, at break threshold t)
---------------------------------------------------------------
    coverage(t) = ( #tokens present AND break_perc <= t ) / total_tokens

    present(norm)  = norm  is non-empty  OR  token POS is masked (number/PN/...)
    present(lemma) = lemma is non-empty  OR  token POS is masked
    present(tl)    = transliteration non-empty OR masked   (deduped by ref)

This is exactly oracc-parser's ``words_to_text`` ``tokens_without_broken /
total_tokens`` when called with ``mask_pos`` = the maskable set, so:
  * numbers & proper nouns are counted as PRESENT (masked -> not held against);
  * unknown-POS words (raw_pos='u') and words broken beyond t are counted
    AGAINST the text (they are genuine gaps and stay in the denominator).

The maskable POS set is read from oracc-parser's own ``pos_tags`` reference
table (rows flagged ``To mask == yes``), collapsed to their normalized
(``Update to``) tags -> {NUM, PN, DN, GN, CN, RN, MN}. We do NOT hardcode it.

Fidelity: the fast vectorized counter here is asserted equal to the package's
``words_to_text`` on a sample of texts across all thresholds (``--verify`` runs
that check on every processed project; the smoke test does it by default).

Robustness / performance
------------------------
* Word CSVs load file-by-file; an empty/unparseable one (e.g. the 2-byte
  balt/P365637.csv) is skipped, not fatal to the project.
* Per-project results are checkpointed to LOCAL disk (system temp), so the run
  is resumable and never writes big files straight to the Google-Drive path
  (which intermittently throws OSError [Errno 22]). The final CSV is built
  locally then copied into data/census/.

Run from the repo root (so oracc-parser's DATA_DIR resolves to ./oracc_data):

    python scripts/census/validate_data.py                      # all projects (resumable)
    python scripts/census/validate_data.py --limit-projects 3   # smoke test (+verify)
    python scripts/census/validate_data.py --summary-only       # re-aggregate checkpoints
    python scripts/census/validate_data.py --fresh              # recompute checkpoints
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError
from tqdm import tqdm

from oracc_parser import reference_data
from oracc_parser.io.word_csv import load_word_csv
from oracc_parser.parsing.text_builder import words_to_text
import oracc_parser.settings as settings

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
DEFAULT_OUT = REPO_ROOT / "data" / "census" / "data_validation_per_text.csv"
CHECKPOINT_DIR = Path(tempfile.gettempdir()) / "oracc_bias_validation" / "per_project"

# Break-tolerance sweep: keep words whose broken-sign fraction <= t.
BREAK_THRESHOLDS = [round(0.1 * i, 1) for i in range(1, 11)]  # 0.1 .. 1.0
# "Mostly intact" coverage cutoffs reported in the summary.
COVERAGE_CUTOFFS = [0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
MIN_TOKEN_FILTERS = [0, 10, 20, 50]


# ---------------------------------------------------------------------------
# Reference: maskable POS set, from the package's pos_tags table
# ---------------------------------------------------------------------------

def build_pos_maps() -> tuple[dict[str, str], set[str]]:
    """Return (raw_pos -> normalized_pos, {masked normalized_pos})."""
    df = reference_data.get_pos_tags()
    raw_col, norm_col, mask_col = "POS-tag", "Update to", "To mask"
    pos_map: dict[str, str] = {}
    mask_set: set[str] = set()
    for _, r in df.iterrows():
        raw = str(r[raw_col])
        norm = str(r[norm_col])
        pos_map[raw] = norm
        if str(r[mask_col]).strip().lower() == "yes":
            mask_set.add(norm)
    mask_set.discard("nan")
    return pos_map, mask_set


# ---------------------------------------------------------------------------
# Fast per-text coverage
# ---------------------------------------------------------------------------

_BROKEN_TOKENS = {"", "UNK", "X", "x"}


def _present_series(raw: pd.DataFrame, level_col: str, mask_set: set[str],
                    pos_norm: pd.Series) -> np.ndarray:
    """present = token is masked (num/proper noun) OR its value is real.

    Matches words_to_text, which counts a token as broken when its value is
    empty (-> UNK) or literally 'X'/'x'/'UNK'. Masked tokens are always present.
    """
    val = raw[level_col].fillna("").astype(str).str.strip()
    has_value = ~val.isin(_BROKEN_TOKENS)
    is_masked = pos_norm.isin(mask_set)
    return (has_value | is_masked).to_numpy()


def text_coverage(raw: pd.DataFrame, mask_set: set[str], pos_map: dict[str, str]) -> dict:
    """Per-text coverage for norm / lemma / translit across BREAK_THRESHOLDS.

    Mirrors words_to_text: total = #tokens with a numeric break_perc;
    without_broken(t) = #tokens that are present AND break_perc <= t.
    """
    break_perc = pd.to_numeric(raw["signs_break_pct"], errors="coerce")
    valid = break_perc.notna().to_numpy()
    bp = break_perc.to_numpy()
    pos_norm = raw["raw_pos"].fillna("").astype(str).map(lambda p: pos_map.get(p, p))

    out: dict = {"n_tokens": int(valid.sum())}
    total = int(valid.sum())

    for level_col, tag in [("norm", "nm"), ("lemma_form", "lm"), ("frag", "tl")]:
        present = _present_series(raw, level_col, mask_set, pos_norm)
        # transliteration dedupes by ref in the package; approximate by counting
        # each ref once (keeps parity with words_to_text's frag path).
        if tag == "tl":
            keep = valid & ~raw["ref"].duplicated().to_numpy()
        else:
            keep = valid
        denom = int(keep.sum())
        pres_valid = present & keep
        for t in BREAK_THRESHOLDS:
            ok = int((pres_valid & (bp <= t)).sum())
            out[f"{tag}_cov_{t}"] = (ok / denom) if denom else 0.0
        out[f"{tag}_total"] = denom
    return out


def _verify(raw: pd.DataFrame, cov: dict, mask_set: set[str], pos_map: dict[str, str]) -> None:
    """Assert the fast counter equals oracc-parser's words_to_text on this text."""
    wdf = pd.DataFrame({
        "ref": raw["ref"], "frag": raw["frag"], "norm": raw["norm"],
        "lemma_form": raw["lemma_form"], "sense": raw["sense"],
        "pos": raw["raw_pos"].fillna("").astype(str).map(lambda p: pos_map.get(p, p)),
        "break_perc": pd.to_numeric(raw["signs_break_pct"], errors="coerce"),
        "line": pd.to_numeric(raw["line"], errors="coerce").fillna(0).astype(int),
    })
    mp = sorted(mask_set)
    for level_col, tag in [("norm", "nm"), ("lemma_form", "lm"), ("frag", "tl")]:
        for t in BREAK_THRESHOLDS:
            _, total, ok = words_to_text(wdf, level_col, mp, max_break_fraction=t)
            ref_cov = (ok / total) if total else 0.0
            got = cov[f"{tag}_cov_{t}"]
            if abs(ref_cov - got) > 1e-9:
                raise AssertionError(
                    f"mismatch {tag} t={t}: package={ref_cov:.6f} fast={got:.6f} "
                    f"(pkg total={total} ok={ok})")


# ---------------------------------------------------------------------------
# Per project
# ---------------------------------------------------------------------------

def per_text_table(slug: str, mask_set: set[str], pos_map: dict[str, str],
                   verify: bool = False) -> pd.DataFrame:
    word_dir = settings.word_csv_dir() / slug
    cat_path = settings.catalogue_dir() / f"{slug}.csv"

    cat = {}
    if cat_path.exists():
        try:
            cdf = pd.read_csv(cat_path, dtype=str, keep_default_na=False)
            if "text_id" in cdf.columns:
                cat = {r["text_id"]: r for _, r in cdf.iterrows()}
        except Exception:
            pass

    rows, empty_skipped, read_errors, verified = [], 0, 0, 0
    for f in sorted(word_dir.glob("*.csv")):
        try:
            raw = load_word_csv(f)
        except EmptyDataError:
            empty_skipped += 1          # genuinely empty file (e.g. balt/P365637.csv)
            continue
        except OSError:
            read_errors += 1            # Drive read failure (Errno 22) — NOT a real skip
            continue
        if raw.empty:
            empty_skipped += 1
            continue
        cov = text_coverage(raw, mask_set, pos_map)
        if verify and verified < 25:
            _verify(raw, cov, mask_set, pos_map)
            verified += 1
        meta = cat.get(f.stem, {})
        row = {
            "id": f"{slug}_{f.stem}", "project": slug, "text_id": f.stem,
            "genre": meta.get("genre", ""), "provenance": meta.get("provenience", ""),
            "period": meta.get("period", ""),
        }
        row.update(cov)
        rows.append(row)
    if empty_skipped:
        tqdm.write(f"  [{slug}] skipped {empty_skipped} genuinely-empty CSV(s)")
    if read_errors:
        # Do NOT checkpoint a partial project: raise so it is retried later
        # (once the Drive is healthy) instead of being silently undercounted.
        raise RuntimeError(
            f"{slug}: {read_errors} file(s) failed to read (Drive/OSError). "
            f"Refusing to write a partial checkpoint.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarize(df: pd.DataFrame, mask_set: set[str]) -> str:
    lines: list[str] = []

    def p(s: str = "") -> None:
        print(s)
        lines.append(s)

    p("\n" + "=" * 78)
    p(f"CENSUS: {len(df):,} texts across {df['project'].nunique()} projects")
    p(f"Masked (counted as present, not held against): {sorted(mask_set)}")
    p("coverage(t) = (#tokens present AND break_perc<=t) / total_tokens ; "
      "norm/lemma present = has value OR masked")
    p("=" * 78)

    # ---- Table 1: break-threshold sweep on the NORMALIZATION level -----------
    p("\n[1] Break-threshold sweep — NORMALIZATION coverage (texts with >=10 tokens)")
    sub = df[df["n_tokens"] >= 10]
    p(f"    (n = {len(sub):,} texts)\n")
    p("    break_t | median |  mean  | >=80% | >=90% | >=95% | =100%")
    p("    " + "-" * 62)
    for t in BREAK_THRESHOLDS:
        c = sub[f"nm_cov_{t}"]
        p(f"      {t:>4.1f}  | {c.median():>6.3f} | {c.mean():>6.3f} |"
          f" {int((c>=0.8).sum()):>5,} | {int((c>=0.9).sum()):>5,} |"
          f" {int((c>=0.95).sum()):>5,} | {int((c>=1.0-1e-9).sum()):>5,}")

    # ---- Table 2: coverage-cutoff x min-length, at two break thresholds ------
    for t in (1.0, 0.5):
        p(f"\n[2] Texts with NORMALIZATION coverage >= cutoff, at break_t={t}")
        p("    (rows = min token length):\n")
        header = "    min_tokens | " + " | ".join(f">={c:>4.0%}" for c in COVERAGE_CUTOFFS)
        p(header)
        p("    " + "-" * (len(header) - 4))
        for m in MIN_TOKEN_FILTERS:
            s = df[df["n_tokens"] >= m][f"nm_cov_{t}"]
            cells = [f"{int((s>=c-1e-9).sum()):>6,}" for c in COVERAGE_CUTOFFS]
            p(f"    {m:>10} | " + " | ".join(cells))

    # ---- Norm vs lemma equality check ---------------------------------------
    diff = int((~np.isclose(df["nm_cov_1.0"], df["lm_cov_1.0"])).sum())
    p(f"\n[3] Texts where norm and lemma coverage differ (t=1.0): {diff:,} / {len(df):,}")
    p(f"    Texts with total tokens: "
      + ", ".join(f">={m}:{int((df['n_tokens']>=m).sum()):,}" for m in MIN_TOKEN_FILTERS))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def list_local_projects() -> list[str]:
    wd = settings.word_csv_dir()
    if not wd.exists():
        sys.exit(f"Word-CSV dir not found: {wd}\nRun from the repo root.")
    return sorted(d.name for d in wd.iterdir() if d.is_dir() and any(d.glob("*.csv")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--projects", nargs="*", default=None)
    ap.add_argument("--limit-projects", type=int, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="Assert fast counts == package words_to_text per project.")
    args = ap.parse_args()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    pos_map, mask_set = build_pos_maps()
    print(f"Maskable normalized-POS set: {sorted(mask_set)}")

    if not args.summary_only:
        projects = args.projects or list_local_projects()
        if args.limit_projects:
            projects = projects[: args.limit_projects]
        # Verify by default on small/smoke runs.
        verify = args.verify or (args.limit_projects is not None and args.limit_projects <= 5)
        print(f"Processing {len(projects)} project(s); verify={verify}")
        print(f"Checkpoints -> {CHECKPOINT_DIR}")
        for proj in tqdm(projects, desc="projects"):
            ckpt = CHECKPOINT_DIR / f"{proj}.csv"
            if ckpt.exists() and not args.fresh:
                continue
            try:
                frame = per_text_table(proj, mask_set, pos_map, verify=verify)
                if frame.empty:
                    tqdm.write(f"  [{proj}] no usable texts; no checkpoint written")
                    continue
                frame.to_csv(ckpt, index=False, encoding="utf-8")
            except Exception as e:
                tqdm.write(f"  !! {proj}: {type(e).__name__}: {e}")

    frames = []
    for c in sorted(CHECKPOINT_DIR.glob("*.csv")):
        try:
            d = pd.read_csv(c, encoding="utf-8")
            if not d.empty:
                frames.append(d)
        except Exception as e:
            print(f"  !! bad checkpoint {c.name}: {e}")
    if not frames:
        sys.exit("No data produced.")
    full = pd.concat(frames, ignore_index=True)

    local_out = CHECKPOINT_DIR.parent / "data_validation_per_text.csv"
    full.to_csv(local_out, index=False, encoding="utf-8")
    print(f"\nWrote per-text report (local): {local_out}  ({len(full):,} rows)")
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_out, args.out)
        print(f"Copied to: {args.out}")
    except OSError as e:
        print(f"  !! copy to {args.out} failed ({e}); local copy at {local_out}")

    report = summarize(full, mask_set)
    (CHECKPOINT_DIR.parent / "data_validation_summary.txt").write_text(report, encoding="utf-8")
    try:
        shutil.copyfile(CHECKPOINT_DIR.parent / "data_validation_summary.txt",
                        args.out.parent / "data_validation_summary.txt")
    except OSError:
        pass


if __name__ == "__main__":
    main()
