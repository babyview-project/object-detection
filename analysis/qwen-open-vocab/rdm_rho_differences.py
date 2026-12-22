#!/usr/bin/env python3
"""Test differences between BabyView's RDM correlations with the other datasets (Results, "Structure").

rho(BV, X) - rho(BV, Y) for every pair of comparison datasets X, Y, on the main set (the same categories and RDMs as
pairwise_rdm_correlations.csv: rows z-scored within the categories, cosine RDMs, Spearman on the upper triangle).
The correlations share BabyView's RDM, so the test is a category bootstrap with shared draws (resample categories
within domain, the same draws for every dataset, pairs of a category with itself dropped), as for the CIs in
build_crossdataset_nb.py. Two-sided p = 2 x the smaller share of draws on either side of 0 (minimum 2 / n, as in Methods).

  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python rdm_rho_differences.py [--n 10000]
"""
import argparse, os, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import variant as V

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--model", default="dinov3")
args = ap.parse_args()
assert os.environ.get("QOV_CATS") == "core", "run with QOV_CATS=core"
XD = V.out_dir(HERE / "out" / "crossdataset")
RES = V.out_dir(HERE / "results" / "crossdataset"); RES = RES.with_name(RES.name + "_core")
cats = pd.read_csv(V.out_dir(HERE / "out" / "private" / "open") / "categories.csv", index_col=0)
DOM = cats.domain.to_dict()
z = np.load(XD / f"tables_{args.model}.npz", allow_pickle=True)
T = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in {f.split("__")[0] for f in z.files}}
CORE = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()]
DS = ["vedb", "lvis", "things", "imagenet"]
cs = [c for c in CORE if all(c in set(T[d].index) for d in ["bv"] + DS)]
assert len(cs) == len(CORE)

def zrows(X): return (X - X.mean(0)) / (X.std(0) + 1e-10)
def rdm(df): return squareform(pdist(zrows(df.loc[cs].values.astype(float)), metric="cosine"))
R = {d: rdm(T[d]) for d in ["bv"] + DS}
iu = np.triu_indices(len(cs), 1)
obs = {d: stats.spearmanr(R["bv"][iu], R[d][iu]).statistic for d in DS}

rng = np.random.default_rng(11); sem = np.array([DOM.get(c, "other") for c in cs])
by = {d: np.flatnonzero(sem == d) for d in sorted(set(sem))}
B = np.empty((args.n, len(DS)))
for t in range(args.n):
    ix = np.concatenate([rng.choice(v, len(v)) for v in by.values()])
    i, j = np.triu_indices(len(ix), 1); ok = ix[i] != ix[j]; a, b = ix[i][ok], ix[j][ok]
    x = stats.rankdata(R["bv"][a, b])
    B[t] = [stats.spearmanr(x, R[d][a, b]).statistic for d in DS]

rows = []
for (k, x), (l, y) in combinations(enumerate(DS), 2):
    d = B[:, k] - B[:, l]
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    rows.append({"model": args.model, "n_categories": len(cs), "n_boot": args.n, "x": x, "y": y,
                 "rho_bv_x": obs[x], "rho_bv_y": obs[y], "diff": obs[x] - obs[y],
                 "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5), "p": max(p, 2 / args.n)})
out = pd.DataFrame(rows)
# 2026-12-18: each BabyView correlation's SE and 95% CI from the same draws (Methods: 10,000 resamples; the
# pairwise_rdm_correlations.csv CIs in build_crossdataset_nb.py used 300)
se = pd.DataFrame({"model": args.model, "n_categories": len(cs), "n_boot": args.n, "a": "bv", "b": DS,
                   "spearman": [obs[d] for d in DS], "se": B.std(0, ddof=1),
                   "ci_low": np.percentile(B, 2.5, axis=0), "ci_high": np.percentile(B, 97.5, axis=0)})
se.to_csv(RES / "rdm_rho_bv_se.csv", index=False); print(se.round(4).to_string())
out.to_csv(RES / "rdm_rho_differences.csv", index=False)
print(RES / "rdm_rho_differences.csv"); print(out.round(4).to_string())
