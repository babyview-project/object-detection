#!/usr/bin/env python3
"""Fig. 5C companion test (2026-12-06): does BabyView's overall domain clustering change with the exemplar format?

Paired category bootstrap (10,000 resamples within THINGS-27 domains, the same draws for both RDMs, as in fig4_structure /
structure_150) of the difference in overall Delta/SD between
  BabyView all formats and real objects only (150 categories), and
  BabyView all formats and depicted only (the 132 categories with >= 30 depicted exemplars; both RDMs on those).
Two-sided p (floor 2/n); BH across the two tests.
Output: results/structure_150/fig4_bv_version_differences.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python fig4_bv_versions_test.py
"""
import numpy as np
import pandas as pd

import make_main_figures as F
import data_driven_clusters as DD
import domainwise_versions as DV

Q, M = F.Q, F.M
OUT = M.HERE / "results" / "structure_150"
MIN_DEP, N_BOOT = 30, 10000


def main():
    Sa, Sr, na, nr, _ = DV.pooled("open_renamed", DD.CATS)
    V = DV.versions(Sa, Sr, na, nr)
    th = pd.read_csv(M.HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis
    cats_dep = [c for c, a, r in zip(DD.CATS, na, nr) if a - r >= MIN_DEP]
    rows = []
    for other, cats in (("bv_real", list(DD.CATS)), ("bv_depicted", cats_dep)):
        Ra = Q.rdm(pd.DataFrame(V["bv_all"], index=DD.CATS), cats)
        Ro = Q.rdm(pd.DataFrame(V[other], index=DD.CATS), cats)
        g = th.reindex(cats).fillna("none").values
        rng = np.random.default_rng(0)
        B = [np.concatenate([rng.choice(np.flatnonzero(g == s), (g == s).sum()) for s in np.unique(g)])
             for _ in range(N_BOOT)]
        a, o = DD.dsd(Ra, g), DD.dsd(Ro, g)
        x = np.array([DD.dsd(Ra, g, ix) - DD.dsd(Ro, g, ix) for ix in B])
        rows.append(dict(version="bv_all", vs=other, n=len(cats), dsd_all=a, dsd_other=o, diff=a - o,
                         lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5), se=x.std(ddof=1),
                         p=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))))
    d = pd.DataFrame(rows); d["q"] = DV.bh(d.p)
    d.to_csv(OUT / "fig4_bv_version_differences.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
