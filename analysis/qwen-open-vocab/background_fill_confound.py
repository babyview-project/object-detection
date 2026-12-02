#!/usr/bin/env python3
"""Does the gray fill shape the background-removed RDMs? (exploratory check, 2026-12-01)

In the "masked" version every pixel of SAM 3's box outside the object mask is gray, so a category whose objects fill
little of their box (utensils, cords, scarves) is embedded with a lot of gray, one that fills its box (balls, pillows)
with little. Removing the background alone moves an embedding by ~.19 (DINOv3, 1 - cos) even when the object fills
~95% of the box (background_shift.py), so the gray itself is seen. If category fill differs systematically, masked RDMs
could partly group categories by how much gray they contain.

Same boxes, categories, capping and RDMs as analyze_background_crossdataset.py (all formats; main set; >= MIN_N boxes in
BabyView, VEDB and LVIS). Fill = share of SAM 3's box covered by its mask (background_shift.geometry()); category fill =
mean over the category's boxes, per dataset; fill distance = |fill_i - fill_j|.
  1. Spearman(RDM, fill distance) over category pairs, per dataset x version; 95% CI from 2,000 category bootstraps
     (self-pairs dropped). Masked - original difference with the same draws.
  2. Fill partialled out: each RDM's pair distances regressed on fill distance (linear, intercept kept), residuals
     + mean; then domain clustering Δ/SD (as analyze_background_crossdataset.cluster) and cross-dataset Spearman ρ,
     compared with the unadjusted values.

  QOV_LABELS=renamed /data/j7yang/anaconda3/bin/python background_fill_confound.py
Outputs: results/crossdataset_renamed[_things27]_core/background_fill_{rdm,partial}.csv (fill vs RDM; partialled)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import analyze_background_crossdataset as ABC
from background_shift import geometry, sam_index

N_BOOT, SEED = 2000, 0
DS, VERS = ABC.DSETS, ABC.VERSIONS


def category_tables(model: str):
    T, E = ABC.load(model)
    T["sam_idx"], T["lvis_src"] = sam_index(model)
    G = geometry().rename(columns={"lvis": "lvis_src"})
    T = T.reset_index().merge(G, on=["lvis_src", "sam_idx"], how="left").set_index("index")
    S = T[T.category.isin(ABC.CORE)]
    S = S.loc[ABC.cap(S, np.random.default_rng(ABC.SEED))]
    cnt = pd.crosstab(S.category, S.dataset).reindex(columns=DS, fill_value=0)
    cs = sorted(cnt.index[(cnt >= ABC.MIN_N).all(axis=1)])
    S = S[S.category.isin(cs)]
    R, F = {}, {}
    for d in DS:
        g = S[S.dataset == d]
        F[d] = g.groupby("category").fill.mean().reindex(cs).to_numpy()
        for v in VERS:
            M = pd.DataFrame(E[v][g.index]).groupby(g.category.to_numpy()).mean().reindex(cs).to_numpy()
            R[v, d] = ABC.rdm(M)
    return cs, R, F


def main():
    DOM = pd.read_csv(ABC.HERE / "out" / "private" / f"open_renamed{ABC._T}" / "categories.csv", index_col=0).domain.to_dict()
    rng = np.random.default_rng(SEED)
    rows_c, rows_p = [], []
    for model in ("dinov3", "clip"):
        cs, R, F = category_tables(model)
        n = len(cs); sem = np.array([DOM.get(c, "other") for c in cs])
        iu = np.triu_indices(n, 1)
        FD = {d: np.abs(F[d][:, None] - F[d][None, :]) for d in DS}
        print(f"{model}: {n} categories; category fill range " +
              ", ".join(f"{d} {np.nanmin(F[d]):.2f}-{np.nanmax(F[d]):.2f}" for d in DS) +
              f"; fill agreement BV-VEDB r={stats.pearsonr(F['bv'], F['vedb'])[0]:.2f}, BV-LVIS r={stats.pearsonr(F['bv'], F['lvis'])[0]:.2f}")
        B = [rng.integers(0, n, n) for _ in range(N_BOOT)]

        def rho_b(D, X, ix):
            a, b = np.meshgrid(ix, ix, indexing="ij"); k = np.triu_indices(len(ix), 1)
            a, b = a[k], b[k]; ok = a != b
            return stats.spearmanr(D[a[ok], b[ok]], X[a[ok], b[ok]]).statistic

        for d in DS:
            obs, boot = {}, {}
            for v in VERS:
                obs[v] = stats.spearmanr(R[v, d][iu], FD[d][iu]).statistic
                boot[v] = np.array([rho_b(R[v, d], FD[d], ix) for ix in B])
                rows_c.append(dict(model=model, dataset=d, version=v, rho_fill=obs[v],
                                   ci_low=np.percentile(boot[v], 2.5), ci_high=np.percentile(boot[v], 97.5)))
            x = boot["masked"] - boot["original"]
            rows_c.append(dict(model=model, dataset=d, version="masked - original", rho_fill=obs["masked"] - obs["original"],
                               ci_low=np.percentile(x, 2.5), ci_high=np.percentile(x, 97.5)))

        # partial out fill distance from every RDM
        Rp = {}
        for (v, d), D in R.items():
            y, f = D[iu], FD[d][iu]
            beta = np.polyfit(f, y, 1)
            r = y - np.polyval(beta, f) + y.mean()
            P = np.zeros_like(D); P[iu] = r; P = P + P.T
            Rp[v, d] = P
            rows_p.append(dict(model=model, dataset=d, version=v, what="delta_sd", raw=ABC.cluster(D, sem, np.arange(n)),
                               fill_partialled=ABC.cluster(P, sem, np.arange(n)), slope=beta[0]))
        for v in VERS:
            for a, b in (("bv", "vedb"), ("bv", "lvis"), ("vedb", "lvis")):
                rows_p.append(dict(model=model, dataset=f"{a} - {b}", version=v, what="rho_between",
                                   raw=stats.spearmanr(R[v, a][iu], R[v, b][iu]).statistic,
                                   fill_partialled=stats.spearmanr(Rp[v, a][iu], Rp[v, b][iu]).statistic))
    C, P = pd.DataFrame(rows_c), pd.DataFrame(rows_p)
    ABC.RES.mkdir(parents=True, exist_ok=True)
    C.round(4).to_csv(ABC.RES / "background_fill_rdm.csv", index=False)
    P.round(4).to_csv(ABC.RES / "background_fill_partial.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nSpearman(RDM, |fill_i - fill_j|):"); print(C.round(3).to_string(index=False))
    print("\nFill partialled out:"); print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
