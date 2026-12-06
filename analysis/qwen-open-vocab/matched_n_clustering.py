#!/usr/bin/env python3
"""Clustering with the same number of exemplars per category (2026-11-23).

Category means average very different numbers of exemplars (BabyView median ~5,300 detections per category, depicted
only ~760, THINGS 22 images), and means of fewer exemplars are noisier, which by itself lowers clustering strength.
Here every mean is recomputed from a fixed number of randomly drawn detections (sample_exemplars.py), repeated over
N_DRAW draws; Delta/SD as in Fig. 5B (z-scored DINOv3 means, cosine distance).

  1  formats: BabyView all formats vs real only vs depicted only, 30 detections per category each, on the categories
     with >= 30 depicted and >= 30 real detections
  2  vs curated: BabyView (and VEDB) all formats with, per category, as many detections as THINGS / LVIS / ImageNet
     has images (capped at the 600 sampled); the curated dataset uses all its images. LVIS and ImageNet often have more
     than 600, so there BabyView is, if anything, disadvantaged.
Groups: THINGS-27 domains, CDI domains, and k = 9 clusters from the full-data RDM of a dataset other than the two
compared (data_driven_clusters.py). Reported: mean over draws, 2.5-97.5 percentiles over draws, and the share of draws
in which the first-named dataset is higher.
Outputs: results/matched_n_clustering/{formats.csv, vs_curated.csv}
  QOV_LABELS=renamed python matched_n_clustering.py
"""
import numpy as np
import pandas as pd

import data_driven_clusters as DD

HERE = DD.HERE
OUT = HERE / "results" / "matched_n_clustering"
N_FMT, N_DRAW, K, CAP = 30, 100, 9, 600


def load(ds):
    z = np.load(HERE / "out" / "private" / "exemplar_sample" / f"{ds}.npz", allow_pickle=True)
    cats = list(z["categories"]); st = list(z["streams"])
    pools = {}
    for s_i, s in enumerate(st):
        m = z["stream"] == s_i
        for ci in np.unique(z["cat"][m]):
            pools[(s, cats[ci])] = z["emb"][m & (z["cat"] == ci)].astype(np.float32)
    return pools


def means(pools, stream, cats, n, rng):
    """n may be an int or a per-category array."""
    n = np.broadcast_to(np.asarray(n), (len(cats),))
    return np.stack([pools[(stream, c)][rng.choice(len(pools[(stream, c)]), int(k), replace=False)].mean(0)
                     for c, k in zip(cats, n)])


def groupings(cats, D, exclude=()):
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats)
    cdi = pd.read_csv(HERE / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain.reindex(cats)
    G = {"THINGS-27 domains": pd.factorize(th.fillna("none"))[0], "CDI domains": pd.factorize(cdi.fillna("other"))[0]}
    for src in ("vedb", "things", "lvis", "imagenet"):
        if src not in exclude:
            G[f"clusters from {src}"] = DD.groups(D[src], K)
    return G


def summary(vals):
    v = np.asarray(vals); return dict(mean=v.mean(), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bv, vedb = load("bv"), load("vedb")
    z = np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    tab = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in DD.DSETS}
    cnt = {k: pd.Series(z[f"{k}__counts"], index=list(z[f"{k}__categories"])) for k in DD.DSETS}
    rng = np.random.default_rng(0)
    # 1 formats
    cats = [c for c in DD.CATS if all(len(bv.get((s, c), [])) >= N_FMT for s in ("all", "real", "depicted"))]
    Dfull = {k: DD.rdm(tab[k].loc[cats].values.astype(float)) for k in DD.DSETS}
    G = groupings(cats, Dfull)
    rec = {g: {s: [] for s in ("all", "real", "depicted")} for g in G}
    for _ in range(N_DRAW):
        Dd = {s: DD.rdm(means(bv, s, cats, N_FMT, rng)) for s in ("all", "real", "depicted")}
        for g, lab in G.items():
            for s in Dd:
                rec[g][s].append(DD.dsd(Dd[s], lab))
    rows = []
    for g in G:
        for s in ("all", "real", "depicted"):
            rows.append(dict(grouping=g, comparison=f"bv_{s}", **summary(rec[g][s])))
        for a, b in (("all", "real"), ("all", "depicted"), ("real", "depicted")):
            d = np.array(rec[g][a]) - np.array(rec[g][b])
            rows.append(dict(grouping=g, comparison=f"bv_{a} - bv_{b}", **summary(d), share_first_higher=(d > 0).mean()))
    f1 = pd.DataFrame(rows).assign(categories=len(cats), n_per_category=N_FMT); f1.to_csv(OUT / "formats.csv", index=False)
    # 2 vs curated
    rows = []
    for X in ("things", "lvis", "imagenet"):
        cats = [c for c in DD.CATS if len(bv.get(("all", c), [])) >= min(int(cnt[X][c]), CAP)]
        n = np.array([min(int(cnt[X][c]), CAP, len(bv[("all", c)])) for c in cats])
        Dfull = {k: DD.rdm(tab[k].loc[cats].values.astype(float)) for k in DD.DSETS}
        G = groupings(cats, Dfull, exclude=(X,))
        vcats_ok = all(len(vedb.get(("all", c), [])) >= k for c, k in zip(cats, n))
        r = {g: {"bv": [], "vedb": []} for g in G}
        for _ in range(N_DRAW):
            Db = DD.rdm(means(bv, "all", cats, n, rng))
            Dv = DD.rdm(means(vedb, "all", cats, n, rng)) if vcats_ok else None
            for g, lab in G.items():
                r[g]["bv"].append(DD.dsd(Db, lab))
                if Dv is not None:
                    r[g]["vedb"].append(DD.dsd(Dv, lab))
        for g, lab in G.items():
            x = DD.dsd(Dfull[X], lab); b = np.array(r[g]["bv"])
            rows.append(dict(vs=X, grouping=g, categories=len(cats), median_n=float(np.median(n)), curated=x,
                             bv_full=DD.dsd(Dfull["bv"], lab), **{f"bv_matched_{k}": v for k, v in summary(b).items()},
                             bv_minus_curated=b.mean() - x, share_bv_higher=(b > x).mean(),
                             vedb_matched=np.mean(r[g]["vedb"]) if r[g]["vedb"] else np.nan))
    f2 = pd.DataFrame(rows); f2.to_csv(OUT / "vs_curated.csv", index=False)
    pd.set_option("display.width", 220)
    print(f1.round(3).to_string(index=False)); print(); print(f2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
