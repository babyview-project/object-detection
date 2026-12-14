#!/usr/bin/env python3
"""Are children's exemplars more similar to objects in everyday scenes than to curated single-object photographs?

Per main-set category (150): mean cosine of the BabyView category mean to the two everyday-scene datasets (VEDB, LVIS)
minus mean cosine to the two curated photograph datasets (THINGS, ImageNet), from
results/main_set_things27/similarity_categorywise.csv. Median difference with a 95% CI from 10,000 bootstrap resamples of
categories; mean difference; number of categories with a positive difference.

  python similarity_everyday_vs_curated.py  ->  results/main_set_things27/similarity_everyday_vs_curated.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results" / "main_set_things27"
s = pd.read_csv(R / "similarity_categorywise.csv").pivot(index="category", columns="other", values="cosine")
d = (s[["vedb", "lvis"]].mean(axis=1) - s[["things", "imagenet"]].mean(axis=1)).dropna()
rng = np.random.default_rng(0)
boot = np.array([np.median(rng.choice(d.values, len(d))) for _ in range(10_000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
out = pd.DataFrame([
    dict(measure="median_difference", n=len(d), value=d.median(), ci_low=lo, ci_high=hi),
    dict(measure="mean_difference", n=len(d), value=d.mean()),
    dict(measure="n_positive", n=len(d), value=int((d > 0).sum())),
    dict(measure="median_everyday", n=len(d), value=s[["vedb", "lvis"]].mean(axis=1).median()),
    dict(measure="median_curated", n=len(d), value=s[["things", "imagenet"]].mean(axis=1).median()),
])
out.to_csv(R / "similarity_everyday_vs_curated.csv", index=False)
print(out.round(3).to_string(index=False))
