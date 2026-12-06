#!/usr/bin/env python3
"""Results-outline follow-ups (2026-11-19), both domain schemes (CDI, THINGS-27):

1. Real objects only, overall test. Fig 6A's measure (DINOv3; between - within domain distance / SD of all distances,
   z-scored category means, cosine) on the core categories that BabyView-real, VEDB-real, THINGS, LVIS and ImageNet all
   have. Differences from 10,000 within-domain bootstrap draws (mapping_review.measure's scheme), BH across the 8 tests
   per scheme: bv_real - {vedb_real, things, lvis, imagenet} bv - bv_real (the depiction contribution), and bv - {things,
   lvis, imagenet} on the same categories (separates the category-set change from the depiction change).
2. Similarity to THINGS by domain: per-category DINOv3 cosine of the BabyView mean to the THINGS mean
   (results/open_renamed*/open_categorywise_bv_things.csv, Fig 4A); per domain the median and a 95% bootstrap CI over
   categories (10,000 draws), and the domain ranking.
Output: results/results_todos/{real_only_overall,real_only_overall_differences,similarity_by_domain}.csv
  /data/j7yang/anaconda3/bin/python results_todos.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "results_todos"
SETS = ["bv", "bv_real", "vedb_real", "things", "lvis", "imagenet"]
PAIRS = [("bv_real", "vedb_real"), ("bv_real", "things"), ("bv_real", "lvis"), ("bv_real", "imagenet"), ("bv", "bv_real"),
         ("bv", "things"), ("bv", "lvis"), ("bv", "imagenet")]   # last 3: all formats on the same categories
N_BOOT, SEED = 10_000, 0
SCHEMES = {"cdi": "", "things27": "_things27"}


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out


def real_only(T, core, dom, scheme):
    cs = [c for c in core if all(c in T[d].index for d in SETS)]
    zr = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-10)
    D = {d: squareform(pdist(zr(T[d].loc[cs].values.astype(float)), "cosine")) for d in SETS}
    sem = np.array([dom.get(c, "other") for c in cs])
    rng = np.random.default_rng(SEED); by = {s: np.flatnonzero(sem == s) for s in sorted(set(sem))}
    B = [np.concatenate([rng.choice(v, len(v)) for v in by.values()]) for _ in range(N_BOOT)]

    def cl(Dm, ix):
        i, j = np.triu_indices(len(ix), 1); a, b = ix[i], ix[j]; ok = a != b
        same = sem[a][ok] == sem[b][ok]; x = Dm[a[ok], b[ok]]
        return (x[~same].mean() - x[same].mean()) / x.std()
    full = np.arange(len(cs))
    pt = {d: cl(D[d], full) for d in SETS}
    bs = {d: np.array([cl(D[d], ix) for ix in B]) for d in SETS}
    R = pd.DataFrame([dict(scheme=scheme, dataset=d, categories=len(cs), delta_sd=pt[d], se=bs[d].std(ddof=1),
                           ci_low=np.percentile(bs[d], 2.5), ci_high=np.percentile(bs[d], 97.5)) for d in SETS])
    rows = []
    for a, b in PAIRS:
        x = bs[a] - bs[b]
        rows.append(dict(scheme=scheme, pair=f"{a} - {b}", diff=pt[a] - pt[b], se=x.std(ddof=1), ci_low=np.percentile(x, 2.5),
                         ci_high=np.percentile(x, 97.5), p_boot=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))))
    Dd = pd.DataFrame(rows); Dd["q_bh"] = bh(Dd.p_boot)
    return R, Dd


def similarity(t, scheme):
    c = pd.read_csv(HERE / "results" / f"open_renamed{t}" / "open_categorywise_bv_things.csv")
    c = c[c.model == "dinov3"]
    rng = np.random.default_rng(SEED); rows = []
    for d, g in [("ALL", c)] + list(c.groupby("domain")):
        v = g.cosine.values
        bs = np.median(rng.choice(v, (N_BOOT, len(v))), axis=1)
        rows.append(dict(scheme=scheme, domain=d, categories=len(v), median=np.median(v), ci_low=np.percentile(bs, 2.5),
                         ci_high=np.percentile(bs, 97.5), mean=v.mean(), q25=np.percentile(v, 25), q75=np.percentile(v, 75)))
    S = pd.DataFrame(rows)
    S["rank_low_to_high"] = S["median"].where(S.domain != "ALL").rank().astype("Int64")
    lo = c.nsmallest(5, "cosine")[["category", "domain", "cosine"]]; hi = c.nlargest(5, "cosine")[["category", "domain", "cosine"]]
    return S, lo, hi


def main():
    import mapping_review as mr
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    T = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in SETS}
    core = mr.core()
    Rs, Ds, Ss = [], [], []
    for scheme, t in SCHEMES.items():
        dom = pd.read_csv(HERE / "out" / "private" / f"open_renamed{t}" / "categories.csv", index_col=0).domain.to_dict()
        R, Dd = real_only(T, core, dom, scheme); Rs.append(R); Ds.append(Dd)
        S, lo, hi = similarity(t, scheme); Ss.append(S)
        print(f"\n== {scheme}: real only, {R.categories.iloc[0]} categories")
        print(R.drop(columns=["scheme", "categories"]).round(3).to_string(index=False))
        print(Dd.drop(columns="scheme").round(4).to_string(index=False))
        print(f"-- similarity to THINGS by domain ({scheme})")
        print(S.drop(columns="scheme").sort_values("median").round(3).to_string(index=False))
        print("least similar:", lo.round(3).values.tolist()); print("most similar:", hi.round(3).values.tolist())
    pd.concat(Rs).to_csv(OUT / "real_only_overall.csv", index=False)
    pd.concat(Ds).to_csv(OUT / "real_only_overall_differences.csv", index=False)
    pd.concat(Ss).to_csv(OUT / "similarity_by_domain.csv", index=False)


if __name__ == "__main__":
    main()
