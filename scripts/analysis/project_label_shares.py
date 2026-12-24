"""
Where do the task labels come from? Label shares per ORACC sub-project, umbrella project
and editorial team (umbrellas grouped by shared people in the Zenodo record's credits).

Teams: the credits list per umbrella is in the Zenodo record 24462772 "Notes > Copyrights"
(read 2026-12-20; aemw is credited there as "aenw: Jacob Lauinger", obabat has no entry).
PEOPLE below holds the names per umbrella. `lead` = directors/editors/authors/lemmatizers
who did or supervised the editions; `board` = editorial boards, advisors, consultants,
tool-makers. Two team schemes:

- team_broad:  umbrellas sharing a lead are merged by hand (see TEAMS_BROAD; MOCCI/LMU
               umbrellas together; Helsinki ANEE Babylonian archives; Robson's
               CAMS/OBTA/URAP; Taylor/Jiménez BM projects). SAAo (Helsinki legacy data) and
               TCMA (Tübingen) are their own teams (user decision 2026-12-20).
- team_narrow: as broad, but CCPO split off from Taylor/Jiménez.

    PYTHONUTF8=1 python scripts/analysis/project_label_shares.py

Writes results/projects/:
  label_counts.csv          task, class, project, umbrella, team_broad, team_narrow, n
  class_concentration.csv   per task x class x grouping: n_groups, n_groups_ge5, top group,
                            top share, effective number of groups (exp entropy)
  heldout_feasibility.csv   per task x grouping: classes with >= 2 groups of >= 5 texts
  umbrella_overlap.csv      shared credited people between umbrella pairs
  team_map.csv              umbrella -> teams, with the credited leads
  figures: shares_genre_period.pdf/.png and shares_provenance.pdf/.png (umbrella x class
           heatmaps, also written to docs/figures for Appendix A), concentration.pdf/.png
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

import numpy as np
import pandas as pd

import fig_style as S

plt = S.plt
REPO = S.REPO_ROOT
FROZEN = REPO / "data" / "dataset" / "frozen" / "corpus_frozen.parquet"
OUT = REPO / "results" / "projects"
TASKS = [("genre", "genre_norm"), ("provenance", "provenance_norm"), ("period", "period_norm")]
MIN_TEXTS = 5

# --- credits (Zenodo 24462772, Notes > Copyrights) -----------------------------------
PEOPLE = {
    "adsd":     dict(lead=["Pirngruber"], board=[]),
    "aemw":     dict(lead=["Lauinger"], board=["Izre'el"]),  # "aenw" on the page; contrib-amarna: Izre'el
    "akklove":  dict(lead=["Wasserman", "Bloch"], board=[]),
    "ario":     dict(lead=["Frame", "Novotny", "Radner", "Aliyari Babolghani", "Bartelmus", "Basello",
                           "Filippone", "Giovinazzo", "Gragg", "Heitmann-Gordon", "Rossi", "Stolper"],
                     board=["Da Riva", "Frahm", "Fuchs", "Salvini", "Weeden"]),
    "asbp":     dict(lead=["Taylor", "Geller", "Finkel", "Panayotov", "Simkó", "Jiménez",
                           "Schnitzlein", "Cohen S.", "Al-Rawi", "Gogokhia"], board=[]),
    "atae":     dict(lead=["Novotny", "Radner", "Tushingham", "Akyüz", "Çeçen", "Dornauer", "Faist",
                           "Fales", "Frazer", "Fuchs", "Gökçek", "Günbatti", "Joannès", "Luukko",
                           "Monroe", "Morello", "Parpola", "Postgate", "Weiershäuser"],
                     board=["Baker", "Faist", "Luukko", "Monroe"]),
    "babcity":  dict(lead=["Baker"], board=[]),
    "balt":     dict(lead=["Alstola", "Sahala", "Valk", "Ong"], board=["Everling", "Waerzeggers", "Levavi"]),
    "blms":     dict(lead=["Tinney", "Geller", "Peterson", "Vacín"],
                     board=["Veldhuis", "Novotny", "Jeffers", "Zsolnay", "Taylor"]),
    "borsippa": dict(lead=["Still", "Waerzeggers", "Alstola", "Bennett", "Debourse", "Giessler",
                           "Vanderstraeten"], board=["Leinonen", "Salmi"]),
    "btto":     dict(lead=["Radner", "Novotny", "Weiershäuser", "Lentini"], board=[]),
    "cams":     dict(lead=["Robson", "Horry", "Besnier", "Clancier", "Cunningham", "Reynolds", "Stevens",
                           "Van Buylaere", "Annus", "Lenzi"], board=["Tinney"]),
    "ccpo":     dict(lead=["Frahm", "Jiménez", "Frazer"], board=[]),
    "cmawro":   dict(lead=["Schwemer", "Luukko", "Van Buylaere"], board=[]),
    "csik":     dict(lead=["Taylor", "Földi", "Jiménez", "Márquez-Rowe", "Bartelmus"], board=[]),
    "ctij":     dict(lead=["Cohen Y.", "Zadok", "Gordin", "Bloch", "Gross", "Ziegeler"],
                     board=["Pearce", "Veldhuis", "Alstola", "Waerzeggers"]),
    "glass":    dict(lead=["Escobar"], board=[]),
    "hbtin":    dict(lead=["Pearce", "Baker", "Bravo", "Crisostomo", "Doty", "Fitzgerald", "Joannès",
                           "Langin-Hooper", "Monerie", "Novotny", "Prussin", "Robson", "Tinney",
                           "Veldhuis", "Wallenfels"], board=[]),
    "nere":     dict(lead=["Válek"], board=[]),
    "obabat":   dict(lead=[], board=[]),  # no credits entry on the page
    "obta":     dict(lead=["Robson"], board=[]),
    "riao":     dict(lead=["Grayson", "Howard", "Novotny", "Weiershäuser"],
                     board=["Radner", "Frame", "Fadhil", "Frahm", "Helwing", "Taylor", "Thomas",
                            "Gries", "Tinney"]),
    "ribo":     dict(lead=["Bartelmus", "Da Riva", "Frame", "Grayson", "Heitmann-Gordon", "Leichty",
                           "Lentini", "Novotny", "Stevens", "Weiershäuser"],
                     board=["Radner", "Frahm", "Fuchs", "Salvini", "Weeden"]),
    "rimanum":  dict(lead=["Seri"], board=[]),
    "rinap":    dict(lead=["Frame", "Grayson", "Jeffers", "Leichty", "Novotny", "Tadmor", "Yamada",
                           "Rutz", "Bacovcin", "Bartelmus", "Chapin", "Dannehl", "Grill", "Knapp",
                           "Lentini", "Morello", "Sibbing Plantholt", "Volohonsky", "Wainer", "Zimmerle"],
                     board=["Eichler", "Radner", "Tinney", "Englund", "Parpola"]),
    "saao":     dict(lead=["Parpola", "Radner"], board=["Robson", "Tinney"]),
    "suhu":     dict(lead=["Bartelmus", "Frame", "Novotny"], board=["Radner"]),
    "tcma":     dict(lead=["de Ridder", "Zomer"], board=[]),
    "urap":     dict(lead=["Robson"], board=[]),
}

MOCCI = ["rinap", "riao", "ribo", "suhu", "ario", "atae", "btto"]
TEAMS_BROAD = {**{u: "MOCCI (LMU)" for u in MOCCI},
               "balt": "ANEE Helsinki", "borsippa": "ANEE Helsinki",
               "cams": "Robson", "obta": "Robson", "urap": "Robson",
               "asbp": "Taylor/Jiménez", "csik": "Taylor/Jiménez", "ccpo": "Taylor/Jiménez",
               "saao": "SAAo", "tcma": "TCMA"}
TEAMS_NARROW = {**TEAMS_BROAD, "ccpo": "CCPO (Yale/LMU)"}


def team(u: str, scheme: dict) -> str:
    return scheme.get(u, u)


def concentration(counts: pd.Series) -> dict:
    c = counts[counts > 0].sort_values(ascending=False)
    p = c / c.sum()
    return dict(n_groups=len(c), n_groups_ge5=int((c >= MIN_TEXTS).sum()), top_group=c.index[0],
                top_share=float(p.iloc[0]), eff_groups=float(np.exp(-(p * np.log(p)).sum())))


def main() -> None:
    S.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(FROZEN)
    d["team_broad"] = d.umbrella.map(lambda u: team(u, TEAMS_BROAD))
    d["team_narrow"] = d.umbrella.map(lambda u: team(u, TEAMS_NARROW))
    groupings = ["project", "umbrella", "team_narrow", "team_broad"]

    # team map + people overlap
    tm = pd.DataFrame([{"umbrella": u, "team_broad": team(u, TEAMS_BROAD),
                        "team_narrow": team(u, TEAMS_NARROW), "n_texts": int((d.umbrella == u).sum()),
                        "leads": "; ".join(PEOPLE.get(u, {}).get("lead", []))}
                       for u in sorted(d.umbrella.unique())]).sort_values("n_texts", ascending=False)
    tm.to_csv(OUT / "team_map.csv", index=False)
    ov = []
    for a, b in itertools.combinations(sorted(PEOPLE), 2):
        la, lb = set(PEOPLE[a]["lead"]), set(PEOPLE[b]["lead"])
        aa, ab = la | set(PEOPLE[a]["board"]), lb | set(PEOPLE[b]["board"])
        if aa & ab:
            ov.append({"umbrella_a": a, "umbrella_b": b, "shared_leads": "; ".join(sorted(la & lb)),
                       "shared_any": "; ".join(sorted(aa & ab)), "n_shared_leads": len(la & lb),
                       "n_shared_any": len(aa & ab)})
    pd.DataFrame(ov).sort_values(["n_shared_leads", "n_shared_any"], ascending=False).to_csv(
        OUT / "umbrella_overlap.csv", index=False)

    long, conc, feas = [], [], []
    for task, lab in TASKS:
        t = d[d[f"split_{task}"] != ""]
        long.append(t.groupby([lab, "project", "umbrella", "team_broad", "team_narrow"]).size()
                    .rename("n").reset_index().rename(columns={lab: "class"}).assign(task=task))
        for g in groupings:
            ct = t.groupby([lab, g]).size().unstack(fill_value=0)
            for cl, row in ct.iterrows():
                conc.append({"task": task, "class": cl, "n_texts": int(row.sum()), "grouping": g,
                             **concentration(row)})
            ok = (ct >= MIN_TEXTS).sum(axis=1) >= 2
            feas.append({"task": task, "grouping": g, "n_groups": t[g].nunique(),
                         "n_classes": len(ct), "classes_eligible": int(ok.sum()),
                         "texts_eligible": int(ct[ok].sum().sum()), "texts_total": len(t),
                         "classes_dropped": "; ".join(ct.index[~ok])})
    pd.concat(long)[["task", "class", "project", "umbrella", "team_broad", "team_narrow", "n"]] \
        .to_csv(OUT / "label_counts.csv", index=False)
    conc = pd.DataFrame(conc)
    conc.to_csv(OUT / "class_concentration.csv", index=False)
    feas = pd.DataFrame(feas)
    feas.to_csv(OUT / "heldout_feasibility.csv", index=False)
    print(feas.drop(columns="classes_dropped").to_string(index=False))

    shares_figures(d)
    concentration_figure(conc)


def _panel(ax, ct: pd.DataFrame, title: str, fs: float):
    """Umbrella x class heatmap. Colour: share of the class's texts from this umbrella;
    number: texts."""
    share = ct / ct.sum()
    nr, nc = ct.shape
    im = ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(nr):
        for j in range(nc):
            v = ct.iat[i, j]
            if v:
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=fs,
                        color="white" if share.iat[i, j] > 0.55 else "black")
    ax.set_xticks(range(nc), [f"{c} ({ct[c].sum():,})" for c in ct.columns], rotation=55,
                  ha="right", rotation_mode="anchor", fontsize=6.5)
    ax.set_xticks(np.arange(-0.5, nc), minor=True)
    ax.set_yticks(np.arange(-0.5, nr), minor=True)
    ax.grid(which="minor", color="0.88", lw=0.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    ax.set_title(title, fontsize=8)
    return im


def shares_figures(d: pd.DataFrame) -> None:
    """Paper figures (Appendix A): umbrella projects x classes. Rows are the umbrellas in
    one order (by corpus size) for every task; columns are classes by size. Writes
    shares_genre_period.pdf and shares_provenance.pdf to results/projects and docs/figures."""
    order = d.umbrella.value_counts().index.tolist()
    cts = {}
    for task, lab in TASKS:
        t = d[d[f"split_{task}"] != ""]
        ct = t.groupby(["umbrella", lab]).size().unstack(fill_value=0)
        ct = ct[ct.sum().sort_values(ascending=False).index]
        cts[task] = ct.reindex(order, fill_value=0)
    ylab = [f"{u} ({(d.umbrella == u).sum():,})" for u in order]
    outs = [OUT, REPO / "docs" / "figures"]

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 5.0), sharey=True,
                             gridspec_kw=dict(width_ratios=[11, 9], wspace=0.04))
    _panel(axes[0], cts["genre"], "Genre", 4.6)
    im = _panel(axes[1], cts["period"], "Period", 4.6)
    axes[0].set_yticks(range(len(order)), ylab, fontsize=6.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015, aspect=40)
    cb.set_label("share of the class's texts", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    for o in outs:
        for ext in ("pdf", "png"):
            fig.savefig(o / f"shares_genre_period.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    ct = cts["provenance"]
    ct = ct[ct.sum(axis=1) > 0]
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    im = _panel(ax, ct, "Provenience", 4.3)
    ax.set_yticks(range(len(ct)), [f"{u} ({(d.umbrella == u).sum():,})" for u in ct.index], fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, aspect=40)
    cb.set_label("share of the class's texts", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    for o in outs:
        for ext in ("pdf", "png"):
            fig.savefig(o / f"shares_provenance.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def concentration_figure(conc: pd.DataFrame) -> None:
    """Per class: effective number of independent sources at each grouping level."""
    marks = {"project": ("o", "#0072B2", "sub-project"), "umbrella": ("s", "#E69F00", "umbrella"),
             "team_broad": ("D", "#000000", "team (broad)")}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.6))
    for ax, (task, _) in zip(axes, TASKS):
        c = conc[conc.task == task]
        order = (c[c.grouping == "project"].sort_values("n_texts", ascending=True)["class"].tolist())
        y = {cl: i for i, cl in enumerate(order)}
        ax.axvline(1, color="0.6", lw=0.6, ls=":")
        for g, (m, col, name) in marks.items():
            s = c[c.grouping == g]
            ax.scatter(s.eff_groups, s["class"].map(y), marker=m, s=14, facecolor=col if g != "team_broad" else "none",
                       edgecolor=col, lw=0.8, label=name, zorder=3)
        ax.set_yticks(range(len(order)), order, fontsize=6.3)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"]); ax.set_xlim(0.85, 60)
        ax.set_title(task.capitalize())
        ax.set_xlabel("effective # of sources")
    axes[0].legend(loc="lower right", fontsize=6.3, frameon=True)
    fig.suptitle("How many independent editorial sources does each class have? "
                 "(exp. entropy of the class's distribution over groups; classes by size)", fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"concentration.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
