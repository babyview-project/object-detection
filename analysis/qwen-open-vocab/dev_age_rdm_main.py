#!/usr/bin/env python3
"""Category structure with age, within children, on the main set (2026-12-15; revision SI, response to Reviewer 1).

For every child x 3-month age window with >= MIN_FRAMES sampled frames, a DINOv3 RDM over the main-set categories
(data/included_categories_qwen_core.txt, 150) that the child saw >= MIN_N times in that window (windows with fewer than
MIN_CATS such categories are skipped). Same preprocessing and Delta/SD as the main text and the individual-children
analysis (make_manuscript_figures: Q.rdm, M.domain_stats; THINGS-27 domains). Measures per window, each on the window's
categories:
  dsd          domain clustering (Delta/SD)
  dsd_things   THINGS's Delta/SD on the same categories; dsd_vs_things = dsd - dsd_things
  rho_others   Spearman with the pooled RDM of the other children (leave-one-child-out)
  rho_vedb     Spearman with VEDB's RDM
  rho_things   Spearman with THINGS's RDM
Age model (as development_within_child.py): y ~ age_within + age_between (years), random intercept and within-child age
slope per child (MixedLM, REML; intercept only if the slope model does not converge); checks: the same model with
log(objects) and number of categories as covariates, and a child fixed-effects OLS slope with child-clustered SEs.
BH across the measures.

  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python dev_age_rdm_main.py
Inputs: out/private/dev_within_child_renamed_things27/{sums_dinov3.npz,frames.parquet} (per child x age-month sums)
Outputs: results/development/age_rdm_windows.csv (per window), age_rdm_slopes.csv (per measure)
"""
import os
from pathlib import Path

os.environ.setdefault("QOV_LABELS", "renamed"); os.environ.setdefault("QOV_CATS", "core")
os.environ.setdefault("QOV_DOMAINS", "things27")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import make_manuscript_figures as M  # noqa: E402
from development_within_child import mixed, child_fe, add_age, bh  # noqa: E402

Q = M.Q
HERE = Path(__file__).resolve().parent
SRC = HERE / "out" / "private" / f"dev_within_child_renamed{M._T}"
OUT = HERE / "results" / "development"
WIN, MIN_FRAMES, MIN_N = 3, 1000, 5
MIN_CATS = int(os.environ.get("AGE_MIN_CATS", 100))   # 75 as a check (results/development/*_mincats75.csv)
SUF = "" if MIN_CATS == 100 else f"_mincats{MIN_CATS}"
MEASURES = {"dsd": "domain clustering (Δ/SD)", "dsd_vs_things": "Δ/SD minus THINGS's on the same categories",
            "rho_others": "RDM ρ with the other children", "rho_vedb": "RDM ρ with VEDB",
            "rho_things": "RDM ρ with THINGS"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T = Q.tables(); MAIN = list(Q.CORE)
    z = np.load(SRC / "sums_dinov3.npz")
    keys, cats = z["keys"], list(z["categories"])
    ix = [cats.index(c) for c in MAIN]
    S, N = z["sum_all"][:, ix].astype(np.float64), z["n_all"][:, ix]
    unit = np.array([k.split("|")[0] for k in keys]); month = np.array([int(k.split("|")[1]) for k in keys])
    win = month // WIN
    S_tot, N_tot = S.sum(0), N.sum(0)
    fr = pd.read_parquet(SRC / "frames.parquet", columns=["unit", "month", "age_months"])
    fr["win"] = fr.month // WIN
    fw = fr.groupby(["unit", "win"]).agg(frames=("age_months", "size"), age=("age_months", "mean"))
    iu = lambda n: np.triu_indices(n, 1)
    rows = []
    for (u, w), f in fw.iterrows():
        if f.frames < MIN_FRAMES:
            continue
        sel = (unit == u) & (win == w)
        Sw, Nw = S[sel].sum(0), N[sel].sum(0)
        So, No = S_tot - S[unit == u].sum(0), N_tot - N[unit == u].sum(0)
        ok = (Nw >= MIN_N) & (No >= MIN_N)
        cs = [c for c, k in zip(MAIN, ok) if k]
        r = dict(unit=u, win=w, age=f.age, frames=int(f.frames), objects=int(Nw.sum()), n_cats=len(cs))
        if len(cs) >= MIN_CATS:
            Rc = Q.rdm(pd.DataFrame(Sw[ok] / Nw[ok, None], index=cs), cs)
            Ro = Q.rdm(pd.DataFrame(So[ok] / No[ok, None], index=cs), cs)
            Rv, Rt = Q.rdm(T["vedb"], cs), Q.rdm(T["things"], cs)
            a = iu(len(cs))
            r.update(dsd=M.domain_stats(Rc, cs), dsd_things=M.domain_stats(Rt, cs),
                     rho_others=spearmanr(Rc[a], Ro[a]).statistic, rho_vedb=spearmanr(Rc[a], Rv[a]).statistic,
                     rho_things=spearmanr(Rc[a], Rt[a]).statistic)
            r["dsd_vs_things"] = r["dsd"] - r["dsd_things"]
        rows.append(r)
    W = add_age(pd.DataFrame(rows))
    W["log_obj"] = np.log(W.objects); W["ncat_c"] = (W.n_cats - W.n_cats.mean()) / 10
    W.to_csv(OUT / f"age_rdm_windows{SUF}.csv", index=False)
    A = W.dropna(subset=["dsd"])
    print(f"{len(W)} child-windows with >= {MIN_FRAMES} frames; {len(A)} with >= {MIN_CATS} categories, "
          f"{A.unit.nunique()} children, age {A.age.min():.1f}-{A.age.max():.1f} mo, "
          f"windows per child {A.groupby('unit').size().min()}-{A.groupby('unit').size().max()}, "
          f"categories {A.n_cats.min()}-{A.n_cats.max()}")
    out = []
    for y, lab in MEASURES.items():
        r = dict(measure=y, label=lab, mean=A[y].mean(), sd=A[y].std(), **mixed(A, y))
        rc = mixed(A, y, " + log_obj + ncat_c")
        r.update(slope_cov=rc.get("slope"), p_cov=rc.get("p"))
        b, se, p = child_fe(A, y); r.update(fe_slope=b * 12, fe_p=p)
        out.append(r)
    O = pd.DataFrame(out); O["q"] = bh(O.p)
    O.to_csv(OUT / f"age_rdm_slopes{SUF}.csv", index=False)
    with pd.option_context("display.width", 250):
        print(O.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
