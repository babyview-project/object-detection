#!/usr/bin/env python3
"""Category frequencies with age, within children (2026-12-19; revision, response to Reviewer 1: "could the authors examine
whether category frequency distributions ... change with age?").

Same child x 3-month age windows as dev_age_rdm_main.py (windows with >= 1,000 sampled frames). In each window, the frame
prevalence of each of the 150 main-set categories (share of the window's frames with at least one detection of the
category, all formats). Measures per window:
  alpha        power-law exponent of the prevalence-rank curve (make_subject_figures.fit, as the main long-tail result)
  top10        share of all main-set detections that fall in the window's 10 most frequent categories (skew)
  rho_others   Spearman between the window's prevalence vector and the other children's pooled prevalence
  rho_vedb     Spearman with VEDB's prevalence (all sessions)
  depicted     share of the window's main-set detections that are depictions (toy, picture, screen)
Age model as dev_age_rdm_main.py (development_within_child.mixed: within-child age slope per year, random intercept and
slope per child; child fixed-effects OLS as a check); BH across measures. Per-domain prevalence slopes (share of the
window's main-set detections in each THINGS-27 domain with >= 5 main-set categories) are reported as a secondary table.

  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python age_frequency.py
Outputs: results/development/age_frequency_windows.csv, age_frequency_slopes.csv, age_frequency_domains.csv
"""
import os
from pathlib import Path

os.environ.setdefault("QOV_LABELS", "renamed"); os.environ.setdefault("QOV_CATS", "core")
os.environ.setdefault("QOV_DOMAINS", "things27")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import build_open_means as B  # noqa: E402
import make_manuscript_figures as M  # noqa: E402
import variant as V  # noqa: E402
from development_within_child import mixed, child_fe, add_age, bh  # noqa: E402
from make_subject_figures import fit  # noqa: E402

Q = M.Q
HERE = Path(__file__).resolve().parent
SRC = HERE / "out" / "private" / f"dev_within_child_renamed{M._T}"
OUT = HERE / "results" / "development"
WIN, MIN_FRAMES = 3, 1000
MAIN = list(Q.CORE)
MEASURES = {"alpha": "power-law exponent", "top10": "share of detections in the 10 most frequent categories",
            "rho_others": "prevalence ρ with the other children", "rho_vedb": "prevalence ρ with VEDB",
            "depicted": "share of detections that are depictions"}


def vedb_prevalence():
    root = V.out_dir(HERE / "out" / "private" / "open_vedb")
    f = pd.read_csv(root / "frames_by_child.csv"); n = pd.read_csv(root / "frames_total.csv").frames.sum()
    return (f.groupby("cat").frames_all.sum() / n).reindex(MAIN).fillna(0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fr = pd.read_parquet(SRC / "frames.parquet", columns=["video_id", "frame_number", "unit", "month", "age_months"])
    fr["win"] = fr.month // WIN
    ix = V.read_index(B.STORE, usecols=["video_id", "frame_number", "label", "format"])
    ix["label"] = ix.label.astype(str)
    cmap = B.basic_of(ix.label.unique())
    ix["cat"] = ix.label.map(cmap)
    ix = ix[ix.cat.isin(set(MAIN))]
    ix = ix.merge(fr[["video_id", "frame_number", "unit", "win"]], on=["video_id", "frame_number"], how="inner")
    fw = fr.groupby(["unit", "win"]).agg(frames=("age_months", "size"), age=("age_months", "mean"))
    # frames with the category, per (unit, win, cat); detections and depictions per (unit, win, cat)
    pres = ix.drop_duplicates(["video_id", "frame_number", "cat"]).groupby(["unit", "win", "cat"]).size()
    det = ix.groupby(["unit", "win", "cat"]).size()
    dep = ix[ix.format.astype(str) != "real"].groupby(["unit", "win"]).size()
    P = pres.unstack("cat").reindex(columns=MAIN).fillna(0)
    Dn = det.unstack("cat").reindex(columns=MAIN).fillna(0)
    frames_unit = fr.groupby("unit").size()
    pres_unit = pres.groupby(["unit", "cat"]).sum().unstack("cat").reindex(columns=MAIN).fillna(0)
    vp = vedb_prevalence()
    dom = pd.Series({c: M.DOM.get(c, "other") for c in MAIN})
    doms = [d for d, n in dom.value_counts().items() if n >= 5 and not str(d).startswith("other")]
    rows = []
    for (u, w), f in fw.iterrows():
        if f.frames < MIN_FRAMES or (u, w) not in P.index:
            continue
        prev = P.loc[(u, w)] / f.frames
        oth = (pres_unit.drop(u).sum() / (frames_unit.sum() - frames_unit[u]))
        _, a, _, r2 = fit(prev.values)
        d = Dn.loc[(u, w)]
        r = dict(unit=u, win=w, age=f.age, frames=int(f.frames), detections=int(d.sum()), n_cats_seen=int((prev > 0).sum()),
                 alpha=a, alpha_r2=r2, top10=np.sort(d.values)[::-1][:10].sum() / d.sum(),
                 rho_others=spearmanr(prev, oth).statistic, rho_vedb=spearmanr(prev, vp).statistic,
                 depicted=dep.get((u, w), 0) / d.sum())
        for dm in doms:
            r[f"dom_{dm}"] = d[dom.index[dom == dm]].sum() / d.sum()
        rows.append(r)
    W = add_age(pd.DataFrame(rows))
    W.to_csv(OUT / "age_frequency_windows.csv", index=False)
    print(f"{len(W)} child-windows, {W.unit.nunique()} children, age {W.age.min():.1f}-{W.age.max():.1f} mo")
    out = []
    for y, lab in MEASURES.items():
        r = dict(measure=y, label=lab, mean=W[y].mean(), sd=W[y].std(), **mixed(W, y))
        b, se, p = child_fe(W, y); r.update(fe_slope=b * 12, fe_p=p)
        out.append(r)
    O = pd.DataFrame(out); O["q"] = bh(O.p)
    O.to_csv(OUT / "age_frequency_slopes.csv", index=False)
    dd = []
    for dm in doms:
        dd.append(dict(domain=dm, mean=W[f"dom_{dm}"].mean(), **mixed(W, f"dom_{dm}")))
    Dd = pd.DataFrame(dd); Dd["q"] = bh(Dd.p)
    Dd.to_csv(OUT / "age_frequency_domains.csv", index=False)
    with pd.option_context("display.width", 250):
        print(O.round(4).to_string(index=False)); print(Dd.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
