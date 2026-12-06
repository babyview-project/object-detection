#!/usr/bin/env python3
"""Are the clustering effects driven by depictions? (2026-11-23)

BabyView RDMs from three exemplar sets: all formats, real objects only, and depictions only (toy + picture + screen =
all - real), on the main-set categories with >= MIN_N depicted AND >= MIN_N real BabyView detections (so all three
versions use the same categories). VEDB: all formats and real only (too few depictions). THINGS, LVIS, ImageNet: their
images as in the main analyses. Same embeddings and measure as Fig. 5 (z-scored DINOv3 category means, cosine
distance; Delta/SD = mean between-group - mean within-group distance, / SD; SE from 2,000 bootstrap resamples of
categories within groups; BH across each table's BabyView comparisons).

Groups: THINGS-27 domains, CDI domains, and data-driven groups (average-linkage clusters, k = 9) from the RDM of a
dataset other than BabyView (VEDB all formats, THINGS, LVIS, ImageNet; see data_driven_clusters.py).
Outputs: results/depiction_rdms/{clustering.csv, rdm_correlations.csv, categories.csv}
  QOV_LABELS=renamed python depiction_rdms.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import data_driven_clusters as DD

HERE = DD.HERE
OUT = HERE / "results" / "depiction_rdms"
MIN_N, K, N_BOOT = 30, 9, 2000
ORDER = ["bv_all", "bv_real", "bv_depicted", "vedb_all", "vedb_real", "things", "lvis", "imagenet"]


def pooled(name, cats):
    s = np.load(HERE / "out" / "private" / name / "sums_dinov3.npz", allow_pickle=True)
    ci = [list(s["categories"]).index(c) for c in cats]
    Sa, Sr = s["sum_all"][:, ci, :].astype(float).sum(0), s["sum_real"][:, ci, :].astype(float).sum(0)
    na, nr = s["n_all"][:, ci].astype(float).sum(0), s["n_real"][:, ci].astype(float).sum(0)
    return Sa, Sr, na, nr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Sa, Sr, na, nr = pooled("open_renamed", DD.CATS)
    keep = ((na - nr) >= MIN_N) & (nr >= MIN_N)
    cats = [c for c, k in zip(DD.CATS, keep) if k]
    Sa, Sr, na, nr = Sa[keep], Sr[keep], na[keep], nr[keep]
    M = {"bv_all": Sa / na[:, None], "bv_real": Sr / nr[:, None], "bv_depicted": (Sa - Sr) / (na - nr)[:, None]}
    va, vr, vna, vnr = pooled("open_vedb_renamed", cats)
    M["vedb_all"] = va / np.maximum(vna, 1)[:, None]; M["vedb_real"] = vr / np.maximum(vnr, 1)[:, None]
    z = np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    for k in ("things", "lvis", "imagenet"):
        M[k] = pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])).loc[cats].values.astype(float)
    ok = (vnr > 0)                                   # VEDB real needs at least one real box per category
    assert ok.all(), f"{(~ok).sum()} categories without VEDB real boxes"
    D = {k: DD.rdm(v) for k, v in M.items()}
    pd.DataFrame({"category": cats, "bv_n_all": na.astype(int), "bv_n_real": nr.astype(int),
                  "bv_n_depicted": (na - nr).astype(int), "vedb_n_all": vna.astype(int), "vedb_n_real": vnr.astype(int)}
                 ).to_csv(OUT / "categories.csv", index=False)
    # groupings
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats)
    cdi = pd.read_csv(HERE / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain.reindex(cats)
    G = {"THINGS-27 domains": pd.factorize(th.fillna("none"))[0], "CDI domains": pd.factorize(cdi.fillna("other"))[0]}
    for src in ("vedb_all", "things", "lvis", "imagenet"):
        G[f"clusters from {src.replace('_all', '')} (k = {K})"] = DD.groups(D[src], K)
    rng = np.random.default_rng(0); rows = []
    for gname, g in G.items():
        B = [np.concatenate([rng.choice(np.flatnonzero(g == s), (g == s).sum()) for s in np.unique(g)]) for _ in range(N_BOOT)]
        bs = {d: np.array([DD.dsd(D[d], g, ix) for ix in B]) for d in ORDER}
        for d in ORDER:
            rows.append(dict(grouping=gname, dataset=d, delta_sd=DD.dsd(D[d], g), se=bs[d].std(ddof=1)))
        tests = [(a, b) for a in ("bv_all", "bv_real", "bv_depicted") for b in ("things", "lvis", "imagenet")] + \
                [("bv_all", "bv_real"), ("bv_all", "bv_depicted"), ("bv_real", "bv_depicted"), ("bv_real", "vedb_real")]
        ps = []
        for a, b in tests:
            x = bs[a] - bs[b]
            ps.append(dict(grouping=gname, dataset=f"{a} - {b}", delta_sd=DD.dsd(D[a], g) - DD.dsd(D[b], g),
                           se=x.std(ddof=1), p=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))))
        p = np.array([r["p"] for r in ps]); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]; qq = np.empty_like(q); qq[o] = np.minimum(q, 1)
        for r, q_ in zip(ps, qq):
            r["q"] = q_
        rows += ps
    cl = pd.DataFrame(rows); cl.to_csv(OUT / "clustering.csv", index=False)
    up = np.triu_indices(len(cats), 1)
    R = pd.DataFrame([[spearmanr(D[a][up], D[b][up]).statistic for b in ORDER] for a in ORDER], index=ORDER, columns=ORDER)
    R.to_csv(OUT / "rdm_correlations.csv")
    pd.set_option("display.width", 220)
    print(f"{len(cats)} categories (>= {MIN_N} depicted and real BabyView detections); "
          f"median depicted n = {int(np.median(na - nr))}, real n = {int(np.median(nr))}")
    print(cl[cl.dataset.isin(ORDER)].pivot(index="grouping", columns="dataset", values="delta_sd")[ORDER].round(2))
    t = cl[~cl.dataset.isin(ORDER)]
    print(t.pivot(index="dataset", columns="grouping", values="delta_sd").round(2))
    print(t.pivot(index="dataset", columns="grouping", values="q").round(3))
    print(R.round(2))


if __name__ == "__main__":
    main()
