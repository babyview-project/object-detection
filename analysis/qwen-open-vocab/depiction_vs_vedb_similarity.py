#!/usr/bin/env python3
"""Does the share of a category children see as depictions predict how similar children's exemplars are to adults'?

Per main-set category: BabyView share depicted (toy / picture / screen) and BabyView - VEDB gap in that share
(results/crossdataset_renamed_things27_core/depiction_gap_bv_vs_vedb.csv; categories that are depictions or screens by
definition are not in that table), against the cosine of the BabyView and VEDB DINOv3 category means
(results/main_set_things27/similarity_categorywise.csv). Spearman rho with a 95% CI from 10,000 bootstrap resamples of
categories; median gap and cosine for animals and vehicles.

  python depiction_vs_vedb_similarity.py  ->  results/crossdataset_renamed_things27_core/depiction_vs_vedb_similarity.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parent / "results"
s = pd.read_csv(R / "main_set_things27" / "similarity_categorywise.csv")
s = s[s.other == "vedb"][["category", "cosine", "domain"]]
g = pd.read_csv(R / "crossdataset_renamed_things27_core" / "depiction_gap_bv_vs_vedb.csv")[["category", "bv_depicted", "gap"]]
m = s.merge(g, on="category")
rng = np.random.default_rng(0)
rows = []
for x in ("bv_depicted", "gap"):
    est = spearmanr(m[x], m.cosine)
    boot = []
    for _ in range(10_000):
        b = m.sample(len(m), replace=True, random_state=rng.integers(1 << 31))
        boot.append(spearmanr(b[x], b.cosine).statistic)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    rows.append(dict(measure=f"rho_{x}_vs_vedb_cosine", domain="ALL", n=len(m), value=est.statistic, ci_low=lo, ci_high=hi,
                     p=est.pvalue))
for d in ("animal", "vehicle"):
    x = m[m.domain == d]
    rows.append(dict(measure="median_gap", domain=d, n=len(x), value=x.gap.median()))
    rows.append(dict(measure="median_vedb_cosine", domain=d, n=len(x), value=x.cosine.median()))
out = pd.DataFrame(rows)
out.to_csv(R / "crossdataset_renamed_things27_core" / "depiction_vs_vedb_similarity.csv", index=False)
print(out.round(3).to_string(index=False))
