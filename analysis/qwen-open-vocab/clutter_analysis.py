#!/usr/bin/env python3
"""Analysis of image-level clutter (clutter_measures.py output), 2026-12-01.

1 BabyView vs VEDB: mean over each child's / session's frames, then mean over units; difference with a 95% bootstrap CI
  (children and sessions resampled separately, 10,000 draws) and Cohen's d on unit means; BH over measures.
2 "Low-clutter" frames: share of frames below the 20th percentile of the pooled (BabyView + VEDB) distribution, per
  dataset and BabyView age bin (means over units).
3 Age (BabyView): linear mixed model, measure (z-scored over BabyView frames) ~ within-child age (years, child-mean
  centered) + child-mean age, random intercept per child; BH over measures.
4 Relation to the object-level measures: Spearman correlations at the frame level, within dataset.
Output: results/clutter/clutter_summary.csv, clutter_age.csv, clutter_lowshare.csv, clutter_corr.csv (aggregates only)
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import clutter_measures as C

warnings.filterwarnings("ignore")
RES = C.HERE / "results" / "clutter"
MEAS = ["edge_density", "n_segments", "fc", "fc_color", "fc_contrast", "fc_orientation"]
OBJ = ["n_obj", "n_distinct", "median_area"]
AGE = [(0, 12, "<12"), (12, 18, "12-18"), (18, 24, "18-24"), (24, 48, "24+")]


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(C.OUT / "frame_clutter.csv.gz")
    rng = np.random.default_rng(0)
    U = d.groupby(["dataset", "unit"])[MEAS + OBJ].mean().reset_index()
    b, v = U[U.dataset == "bv"], U[U.dataset == "vedb"]
    rows = []
    for m in MEAS + OBJ:
        xb, xv = b[m].values, v[m].values
        boots = np.array([rng.choice(xb, len(xb)).mean() - rng.choice(xv, len(xv)).mean() for _ in range(10000)])
        diff = xb.mean() - xv.mean(); sp = np.sqrt(((len(xb) - 1) * xb.var(ddof=1) + (len(xv) - 1) * xv.var(ddof=1)) / (len(xb) + len(xv) - 2))
        p = max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / 10000)
        rows.append(dict(measure=m, bv=xb.mean(), bv_se=xb.std(ddof=1) / np.sqrt(len(xb)), vedb=xv.mean(),
                         vedb_se=xv.std(ddof=1) / np.sqrt(len(xv)), diff=diff, pct_diff=100 * diff / xv.mean(),
                         lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5), d=diff / sp, p=p,
                         n_bv=len(xb), n_vedb=len(xv)))
    S = pd.DataFrame(rows); S["q"] = bh(S.p); S.to_csv(RES / "clutter_summary.csv", index=False)
    print("== BabyView vs VEDB (unit means)\n", S.round(3).to_string(index=False))

    # low-clutter share (below pooled 20th percentile)
    bvf = d[d.dataset == "bv"].copy()
    bvf["bin"] = pd.cut(bvf.age_months, [a for a, _, _ in AGE] + [48], labels=[n for _, _, n in AGE], right=False)
    rows = []
    for m in ["edge_density", "n_segments", "fc"]:
        thr = np.percentile(d[m], 20)
        for name, g in [("vedb", d[d.dataset == "vedb"]), ("bv", bvf)] + [(f"bv {n}", bvf[bvf.bin == n]) for _, _, n in AGE]:
            u = g.assign(low=g[m] < thr).groupby("unit").low.mean()
            u = u[g.groupby("unit").size() >= (5 if name == "vedb" else 20)]
            rows.append(dict(measure=m, group=name, low_share=u.mean(), se=u.std(ddof=1) / np.sqrt(len(u)), units=len(u)))
    L = pd.DataFrame(rows); L.to_csv(RES / "clutter_lowshare.csv", index=False)
    print("\n== share of frames below pooled 20th percentile\n", L.round(3).to_string(index=False))

    # age within children
    bvf["age_y"] = bvf.age_months / 12; bvf["cm"] = bvf.groupby("unit").age_y.transform("mean"); bvf["wc"] = bvf.age_y - bvf.cm
    rows = []
    for m in MEAS + OBJ:
        bvf["z"] = (bvf[m] - bvf[m].mean()) / bvf[m].std()
        r = smf.mixedlm("z ~ wc + cm", bvf, groups=bvf.unit).fit(reml=True)
        rows.append(dict(measure=m, slope_sd_per_year=r.params["wc"], se=r.bse["wc"], p=r.pvalues["wc"],
                         raw_per_year=r.params["wc"] * bvf[m].std(), mean=bvf[m].mean()))
    A = pd.DataFrame(rows); A["pct_of_mean_per_year"] = 100 * A.raw_per_year / A["mean"]; A["q"] = bh(A.p)
    A.to_csv(RES / "clutter_age.csv", index=False)
    print("\n== age (within child)\n", A.round(4).to_string(index=False))

    # correlations with object-level measures
    rows = []
    for ds, g in d.groupby("dataset"):
        for m in MEAS:
            for o in OBJ:
                rows.append(dict(dataset=ds, measure=m, object_measure=o, rho=g[m].corr(g[o], method="spearman")))
    R = pd.DataFrame(rows); R.to_csv(RES / "clutter_corr.csv", index=False)
    print("\n== Spearman with object-level measures\n", R.pivot_table(index=["dataset", "measure"], columns="object_measure", values="rho").round(2))


if __name__ == "__main__":
    main()
