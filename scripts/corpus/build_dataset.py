"""
Build a candidate classification dataset at a chosen threshold, and visualize how
varied its labels are — so we can pick the break x coverage x min-length knobs.

The three thresholds
--------------------
* ``break_t``          : max fraction of a word's signs that may be broken before
                         the word is rewritten to ``X`` (oracc-parser
                         ``max_break_fraction``). Sweep values 0.1 .. 1.0.
* ``coverage_cutoff``  : keep a text only if its coverage at ``break_t`` is >= this.
* ``min_tokens``       : keep a text only if it has >= this many tokens.

Coverage is read from the census (``data/census/data_validation_per_text.csv``) so it
is exactly the number reviewed there. By default coverage means NORMALIZATION
coverage (``level="norm"``); ``lemma`` / ``translit`` are also available. Numbers
and proper nouns are already masked-as-present in the census, matching how the
experiments will treat them.

What it produces
----------------
1. ``data/dataset/dataset_{tag}.csv`` — the corpus itself: one row per kept text
   with metadata + the four word-level strings (transliteration, normalization,
   lemmatization, unicode) from ``get_full_flat_table``.
2. ``results/figures/labels_{tag}.png`` — a 2x2 figure: the distribution of the
   ``project``, ``genre``, ``provenance`` and ``period`` columns (top-N + Other),
   each panel titled with its number of distinct values.

The metadata plotted is oracc-parser's *normalized* metadata (what the
experiments see), which can differ from the raw catalogue columns in the census.

Performance
-----------
``break_t`` changes the parse (over-broken words become ``X``), so the full flat
table is parsed once per break level and cached to ``data/flat_cache/``.
``coverage_cutoff`` and ``min_tokens`` are pure row filters, so once a break level
is cached, sweeping them is instant. First parse of a break level ~= 12 min.

Run from the repo root with the ``oracc_bias`` env. On Windows, stdout is forced
to UTF-8 (oracc-parser prints emoji that cp1252 cannot encode).

    python scripts/corpus/build_dataset.py --break-t 1.0 --coverage 0.8 --min-tokens 10
    python scripts/corpus/build_dataset.py -b 0.5 -c 0.9 -m 20 --level norm --no-corpus
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# oracc-parser prints a 📂 emoji; Windows cp1252 stdout can't encode it -> crash.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pandas.errors import EmptyDataError
from tqdm import tqdm

from oracc_parser import reference_data
from oracc_parser.io.word_csv import load_word_csv
from oracc_parser.models.config import RunConfig
from oracc_parser.pipeline import _parse_from_word_dfs, get_full_flat_table, parse_project
import oracc_parser.settings as settings

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
DATA = REPO_ROOT / "data"
CENSUS_CSV = DATA / "census" / "data_validation_per_text.csv"
CACHE_DIR = DATA / "flat_cache"
OUT_DIR = DATA / "dataset"                       # dataset CSVs
FIG_DIR = REPO_ROOT / "results" / "figures"      # label-distribution PNGs

LABEL_COLS = ["project", "genre", "provenance", "period"]
# Figure panels: (column, panel title). The project panel is collapsed to the
# umbrella project (ORACC hierarchy before the first '/', e.g. saao-saa08 -> saao).
PANELS = [("umbrella", "project (umbrella)"),
          ("genre", "genre"),
          ("provenance", "provenance"),
          ("period", "period")]
# census coverage-column prefix per level
LEVEL_TAG = {"norm": "nm", "lemma": "lm", "translit": "tl"}

# --- palette (dataviz reference, light surface) ---
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = "#2a78d6"   # categorical slot 1 (blue)
OTHER = "#c3c2b7"    # muted bar for the folded "Other" bucket


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_mask_set() -> list[str]:
    """Maskable normalized-POS tags (numbers + proper nouns), from pos_tags table."""
    df = reference_data.get_pos_tags()
    tags = {str(r["Update to"]) for _, r in df.iterrows()
            if str(r["To mask"]).strip().lower() == "yes"}
    return sorted(tags - {"nan"})


def parse_project_robust(slug: str, cfg: RunConfig) -> list:
    """Parse one on-disk project, tolerating empty/unparseable word CSVs.

    ``parse_project`` loads the whole directory at once and crashes on a single
    empty CSV (e.g. the 2-byte ``balt/P365637.csv``), taking the entire project
    down. We first try the public API, then fall back to a file-by-file load
    (skipping empties, as the census does) into oracc-parser's own
    ``_parse_from_word_dfs``.
    """
    try:
        return parse_project(slug, cfg)
    except Exception as e:
        tqdm.write(f"  !! {slug}: {type(e).__name__}: {e} — retrying file-by-file")
        csv_dir = settings.word_csv_dir() / slug
        word_dfs = {}
        skipped = 0
        for f in sorted(csv_dir.glob("*.csv")):
            try:
                df = load_word_csv(f)
            except EmptyDataError:
                skipped += 1
                continue
            if not df.empty:
                word_dfs[f.stem] = df
        if skipped:
            tqdm.write(f"     [{slug}] skipped {skipped} empty CSV(s)")
        return _parse_from_word_dfs(slug, word_dfs, cfg)


def build_flat_table(break_t: float, mask_set: list[str], refresh: bool = False) -> pd.DataFrame:
    """Full flat table (all texts, all levels) at ``break_t``. Cached per break level."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"flat_break{break_t:.1f}.parquet"
    if cache.exists() and not refresh:
        print(f"Using cached flat table: {cache}")
        return pd.read_parquet(cache)

    wd = settings.word_csv_dir()
    slugs = sorted(d.name for d in wd.iterdir() if d.is_dir() and any(d.glob("*.csv")))
    cfg = RunConfig(max_break_fraction=break_t, mask_pos=mask_set)
    print(f"Parsing {len(slugs)} projects at break_t={break_t:.1f} (one-time, ~50 min) ...")
    frames = []
    for slug in tqdm(slugs, desc=f"parse b={break_t:.1f}"):
        recs = parse_project_robust(slug, cfg)
        if recs:
            frames.append(get_full_flat_table(recs))
    flat = pd.concat(frames, ignore_index=True)
    flat.to_parquet(cache, index=False)
    print(f"Cached flat table -> {cache}  ({len(flat):,} texts)")
    return flat


def passing_ids(census: pd.DataFrame, break_t: float, level: str, *,
                coverage_cutoff: float | None = None, min_tokens: int | None = None,
                min_real_tokens: int | None = None) -> set[str]:
    """Filter texts. Real-token mode (min_real_tokens) is the chosen corpus logic:
    keep texts with >= N present-and-unbroken norm tokens (= coverage*total), no
    coverage-ratio cutoff. Legacy coverage mode kept for the earlier sweeps."""
    col = f"{LEVEL_TAG[level]}_cov_{break_t:.1f}"
    if col not in census.columns:
        sys.exit(f"Census has no column {col!r}; expected one of {list(census.columns)}")
    if min_real_tokens is not None:
        eff = (census[col] * census["n_tokens"]).round()
        keep = census[eff >= min_real_tokens]
    else:
        keep = census[(census["n_tokens"] >= min_tokens)
                      & (census[col] >= coverage_cutoff - 1e-9)]
    return set(keep["id"])


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _panel(ax: plt.Axes, values: pd.Series, title: str, top_n: int) -> None:
    """Horizontal bar chart of category counts: top_n + a folded 'Other' bar."""
    v = values.fillna("").astype(str).str.strip().replace("", "(blank)")
    counts = v.value_counts()
    n_distinct = counts.size
    total = int(counts.sum())

    shown = counts.head(top_n)
    other = int(counts.iloc[top_n:].sum())
    labels = list(shown.index)
    heights = list(shown.values)
    colors = [SERIES] * len(shown)
    if other > 0:
        labels.append(f"Other ({n_distinct - top_n} cats)")
        heights.append(other)
        colors.append(OTHER)

    y = range(len(labels))
    ax.barh(y, heights, color=colors, height=0.72, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8, color=INK2)
    ax.invert_yaxis()  # largest at top

    pad = max(heights) * 0.01 if heights else 0
    for yi, h in zip(y, heights):
        ax.text(h + pad, yi, f"{h:,} ({h / total:.0%})", va="center", ha="left",
                fontsize=7.5, color=INK2, zorder=4)

    ax.set_title(f"{title}  —  {n_distinct} distinct value{'s' if n_distinct != 1 else ''}",
                 fontsize=11, color=INK, loc="left", pad=8)
    ax.set_xlim(0, max(heights) * 1.18 if heights else 1)
    ax.set_xlabel("texts", fontsize=8, color=MUTED)
    ax.tick_params(axis="x", labelsize=7, colors=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_facecolor(SURFACE)


def plot_label_distributions(df: pd.DataFrame, thresholds: dict, out_png: Path,
                             top_n: int = 20) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.patch.set_facecolor(SURFACE)
    for ax, (col, title) in zip(axes.flat, PANELS):
        _panel(ax, df[col], title, top_n)

    t = thresholds
    if t.get("min_real_tokens") is not None:
        filt = f"break_t={t['break_t']:.1f}, real_tokens≥{t['min_real_tokens']}"
    else:
        filt = (f"break_t={t['break_t']:.1f}, coverage≥{t['coverage']:.0%}, "
                f"min_tokens≥{t['min_tokens']}")
    fig.suptitle(
        f"Label distributions  —  {len(df):,} texts  (level={t['level']}, {filt})",
        fontsize=13, color=INK, x=0.01, ha="left", y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.5, w_pad=4)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_dataset(break_t: float, *, min_real_tokens: int | None = None,
                  coverage_cutoff: float | None = None, min_tokens: int | None = None,
                  level: str = "norm", top_n: int = 20,
                  write_corpus: bool = True, refresh_cache: bool = False) -> dict:
    """Build + visualize the dataset for one threshold point.

    Real-token mode (min_real_tokens) is the chosen logic; coverage mode
    (coverage_cutoff + min_tokens) is the legacy sweep path. Returns a dict with
    the filtered corpus DataFrame and the output paths.
    """
    if level not in LEVEL_TAG:
        sys.exit(f"level must be one of {list(LEVEL_TAG)}; got {level!r}")
    if not CENSUS_CSV.exists():
        sys.exit(f"Census not found: {CENSUS_CSV}. Run scripts/census/validate_data.py first.")
    real_mode = min_real_tokens is not None

    census = pd.read_csv(CENSUS_CSV)
    mask_set = load_mask_set()

    keep_ids = passing_ids(census, break_t, level, coverage_cutoff=coverage_cutoff,
                           min_tokens=min_tokens, min_real_tokens=min_real_tokens)
    flat = build_flat_table(break_t, mask_set, refresh=refresh_cache)
    # Census keys use the on-disk slug (dashes); oracc-parser emits the canonical
    # project path (slashes, e.g. "riao/ria1"). Normalize so the join lines up,
    # and keep the corpus ids/project in the same dash form as the census.
    flat = flat.copy()
    # Umbrella project = ORACC hierarchy root (before the first '/'), taken from
    # the canonical slash form so hyphenated subproject names can't confuse it.
    flat["umbrella"] = flat["project"].astype(str).str.split("/").str[0]
    flat["id"] = flat["id"].astype(str).str.replace("/", "-", regex=False)
    flat["project"] = flat["project"].astype(str).str.replace("/", "-", regex=False)
    corpus = flat[flat["id"].isin(keep_ids)].reset_index(drop=True)

    if real_mode:
        filt_desc = f"level={level}, break_t={break_t:.1f}, real_tokens>={min_real_tokens}"
        tag = f"b{break_t:.1f}_r{min_real_tokens}_{level}"
    else:
        filt_desc = (f"level={level}, break_t={break_t:.1f}, "
                     f"coverage>={coverage_cutoff:.0%}, min_tokens>={min_tokens}")
        tag = f"b{break_t:.1f}_c{int(round(coverage_cutoff * 100))}_m{min_tokens}_{level}"
    print(f"\nKept {len(corpus):,} / {len(census):,} texts ({filt_desc})")
    for col in ["umbrella", "project", "genre", "provenance", "period"]:
        nd = corpus[col].fillna("").astype(str).str.strip().replace("", "(blank)").nunique()
        note = " (rolled up in figure)" if col == "umbrella" else ""
        print(f"  {col:<11}: {nd} distinct values{note}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = plot_label_distributions(
        corpus,
        {"break_t": break_t, "min_real_tokens": min_real_tokens,
         "coverage": coverage_cutoff, "min_tokens": min_tokens, "level": level},
        FIG_DIR / f"labels_{tag}.png", top_n=top_n)
    print(f"\nFigure -> {png}")

    csv_path = None
    if write_corpus:
        csv_path = OUT_DIR / f"dataset_{tag}.csv"
        corpus.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"Corpus -> {csv_path}")

    return {"corpus": corpus, "figure": png, "csv": csv_path}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--break-t", type=float, default=0.5,
                    help="break threshold 0.1..1.0 (max_break_fraction); default 0.5")
    ap.add_argument("-r", "--min-real-tokens", type=int, default=10,
                    help="CHOSEN logic: min present-and-unbroken norm tokens; default 10 "
                         "(= label_mapping.CHOSEN_MIN_REAL_TOKENS)")
    ap.add_argument("-c", "--coverage", type=float, default=None,
                    help="legacy coverage mode: min coverage at break_t (needs -m)")
    ap.add_argument("-m", "--min-tokens", type=int, default=None,
                    help="legacy coverage mode: min total tokens (needs -c)")
    ap.add_argument("--level", choices=list(LEVEL_TAG), default="norm",
                    help="which level's coverage to filter on (default: norm)")
    ap.add_argument("--top-n", type=int, default=20,
                    help="categories shown per panel before folding into Other")
    ap.add_argument("--no-corpus", action="store_true",
                    help="only make the figure; skip writing the corpus CSV")
    ap.add_argument("--refresh-cache", action="store_true",
                    help="re-parse this break level even if cached")
    args = ap.parse_args()

    # Coverage mode only if BOTH -c and -m given; otherwise real-token mode.
    if args.coverage is not None and args.min_tokens is not None:
        build_dataset(args.break_t, coverage_cutoff=args.coverage,
                      min_tokens=args.min_tokens, level=args.level, top_n=args.top_n,
                      write_corpus=not args.no_corpus, refresh_cache=args.refresh_cache)
    else:
        build_dataset(args.break_t, min_real_tokens=args.min_real_tokens,
                      level=args.level, top_n=args.top_n,
                      write_corpus=not args.no_corpus, refresh_cache=args.refresh_cache)


if __name__ == "__main__":
    main()
