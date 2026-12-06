#!/usr/bin/env python3
"""Is the domain-clustering result an artifact of the domains chosen? (2026-11-23)

Instead of CDI or THINGS-27 domains, groups come from hierarchical clustering of an RDM (average linkage on the cosine
distances of z-scored DINOv3 category means; the 150 main-set categories), cut into k clusters. Every dataset's RDM is
then scored with the same groups, with the measure of Fig. 5B (mean between-group minus mean within-group distance /
SD of all distances, Delta/SD; SE from bootstrap resamples of categories within groups).

Clustering and scoring the same data is circular (the groups fit that data's noise), so:
  A  groups from BabyView (all children), scored on every dataset          -- circular for BabyView, upper bound
  B  groups from half of the BabyView children, scored on the other half   -- held out; other datasets scored in full
     (20 random splits of the 35 children; the held-out half has fewer frames, which if anything lowers its score)
  C  groups from each dataset in turn, scored on every dataset             -- 5 x 5; off-diagonal cells are held out
k = 5, 7, 9 (as many groups as THINGS-27 domains), 12, 15.

Outputs: results/data_driven_clusters/{scores.csv, splits.csv, matrix_k9.csv, clusters_bv_k9.csv}
  QOV_LABELS=renamed python data_driven_clusters.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "data_driven_clusters"
DSETS = ["bv", "vedb", "things", "lvis", "imagenet"]
KS = [5, 7, 9, 12, 15]
N_BOOT, N_SPLIT, SEED = 2000, 20, 0
CATS = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()]


def rdm(M):
    Z = (M - M.mean(0)) / (M.std(0) + 1e-10)
    return squareform(pdist(Z, "cosine"))


def groups(D, k):
    return fcluster(linkage(squareform(D, checks=False), "average"), k, "maxclust")


def dsd(D, g, ix=None):
    ix = np.arange(len(g)) if ix is None else ix
    i, j = np.triu_indices(len(ix), 1); a, b = ix[i], ix[j]; ok = a != b
    same = g[a][ok] == g[b][ok]; x = D[a[ok], b[ok]]
    return (x[~same].mean() - x[same].mean()) / x.std()


def boots(g, rng):
    by = [np.flatnonzero(g == s) for s in np.unique(g)]
    return [np.concatenate([rng.choice(v, len(v)) for v in by]) for _ in range(N_BOOT)]


def score(Ds, g, rng, label, k, source):
    B = boots(g, rng); rows = []
    bs = {d: np.array([dsd(Ds[d], g, ix) for ix in B]) for d in Ds}
    for d in Ds:
        r = dict(scheme=label, source=source, k=k, dataset=d, delta_sd=dsd(Ds[d], g), se=bs[d].std(ddof=1))
        if d != "bv" and "bv" in Ds:
            x = bs["bv"] - bs[d]
            r.update(bv_minus=dsd(Ds["bv"], g) - dsd(Ds[d], g), se_diff=x.std(ddof=1),
                     p=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x)))
        rows.append(r)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    T = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])).loc[CATS].values.astype(float) for k in DSETS}
    D = {k: rdm(v) for k, v in T.items()}
    s = np.load(HERE / "out" / "private" / "open_renamed" / "sums_dinov3.npz", allow_pickle=True)
    ci = [list(s["categories"]).index(c) for c in CATS]
    S, N = s["sum_all"][:, ci, :].astype(float), s["n_all"][:, ci].astype(float)
    rng = np.random.default_rng(SEED)
    rows = []
    # A: groups from BabyView (all children); also the fixed domain schemes for reference
    for k in KS:
        rows += score(D, groups(D["bv"], k), rng, "A_bv_all", k, "bv")
    for scheme, f in (("cdi", HERE / "out" / "private" / "open_renamed" / "categories.csv"),
                      ("things27", HERE.parents[1] / "data" / "category_domains_things27.csv")):
        t = pd.read_csv(f, index_col=0)
        dom = (t.domain if scheme == "cdi" else t.domain_analysis).reindex(CATS).fillna("other")
        g = pd.factorize(dom)[0]
        rows += score(D, g, rng, f"domains_{scheme}", len(set(dom)), scheme)
    # B: split-half within BabyView
    sp = []
    for r_ in range(N_SPLIT):
        perm = rng.permutation(len(S)); h1, h2 = perm[: len(S) // 2], perm[len(S) // 2:]
        M1 = S[h1].sum(0) / np.maximum(N[h1].sum(0), 1)[:, None]; M2 = S[h2].sum(0) / np.maximum(N[h2].sum(0), 1)[:, None]
        ok = (N[h1].sum(0) > 0) & (N[h2].sum(0) > 0)
        D1, D2 = rdm(M1[ok]), rdm(M2[ok])
        for k in KS:
            g = groups(D1, k)
            Ds = {"bv": D2} | {d: D[d][np.ix_(ok, ok)] for d in DSETS[1:]}
            for d, Dm in Ds.items():
                sp.append(dict(split=r_, k=k, dataset=d, delta_sd=dsd(Dm, g), categories=int(ok.sum()),
                               bv_half_self=dsd(D1, g)))
    sp = pd.DataFrame(sp); sp.to_csv(OUT / "splits.csv", index=False)
    # C: groups from each dataset, scored on every dataset
    mat = []
    for k in KS:
        for src in DSETS:
            g = groups(D[src], k)
            for d in DSETS:
                mat.append(dict(k=k, groups_from=src, scored_on=d, delta_sd=dsd(D[d], g)))
    mat = pd.DataFrame(mat)
    mat.to_csv(OUT / "matrix.csv", index=False)
    mat[mat.k == 9].pivot(index="groups_from", columns="scored_on", values="delta_sd").loc[DSETS, DSETS].to_csv(OUT / "matrix_k9.csv")
    sc = pd.DataFrame(rows); sc.to_csv(OUT / "scores.csv", index=False)
    g9 = groups(D["bv"], 9)
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(CATS)
    pd.DataFrame({"category": CATS, "cluster": g9, "things27": th.values}).sort_values(["cluster", "category"]).to_csv(
        OUT / "clusters_bv_k9.csv", index=False)
    pd.set_option("display.width", 200)
    print(sc.pivot_table(index=["scheme", "k"], columns="dataset", values="delta_sd").round(2)[DSETS])
    print("\nB (held-out BabyView half; mean over splits):")
    print(sp.groupby(["k", "dataset"]).delta_sd.mean().unstack()[DSETS].round(2))
    print("\nC (k = 9): rows = groups from, columns = scored on")
    print(pd.read_csv(OUT / "matrix_k9.csv", index_col=0).round(2))


if __name__ == "__main__":
    main()
