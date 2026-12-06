#!/usr/bin/env python3
"""Do depictions lower category similarity (Part 2) but not RDM agreement (Part 3)? Numbers for both, on the main set.

Part 2 measure: cosine between BabyView's and a curated dataset's category means (DINOv3), each dataset z-scored
within the categories compared (as fig4a_similarity_to_things.csv). Part 3 measure: Spearman rho between cosine RDMs
(rows z-scored within the categories; as pairwise_rdm_correlations.csv).

  1. Category level (150): Spearman rho between BabyView's depicted share and similarity to THINGS / LVIS, also within
     domain (both ranked, domain means removed). Category bootstrap within domain.
  2. Real only (the 138 main-set categories every dataset has as real objects, all re-z-scored on them): similarity
     with all formats vs real only, by depicted share.
  3. RDM agreement on the same categories: rho(BV all, X) vs rho(BV real, X); bootstrap difference.
  4. Why the RDM moves little: share of RDM pairs that involve a category > 50% depicted; how the depiction shifts
     (all-format minus real-only mean) of depiction-heavy categories align with each other.

  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python depiction_similarity_vs_rdm.py [--n 5000]
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import variant as V

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=5000); args = ap.parse_args()
assert os.environ.get("QOV_CATS") == "core", "run with QOV_CATS=core"
XD = V.out_dir(HERE / "out" / "crossdataset")
RES = V.out_dir(HERE / "results" / "crossdataset"); RES = RES.with_name(RES.name + "_core")
cats = pd.read_csv(V.out_dir(HERE / "out" / "private" / "open") / "categories.csv", index_col=0)
DOM = cats.domain.to_dict()
z = np.load(XD / "tables_dinov3.npz", allow_pickle=True)
T = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in {f.split("__")[0] for f in z.files}}
data = HERE.parents[1] / "data"
CORE = [l.strip() for l in open(data / "included_categories_qwen_core.txt") if l.strip()]
REAL = [l.strip() for l in open(data / "included_categories_qwen_core_real.txt") if l.strip()]
REAL = [c for c in REAL if all(c in set(T[d].index) for d in ["bv_real", "vedb_real", "things", "lvis", "imagenet"])]
fmt = pd.read_csv(XD / "format_by_category.csv")
dep = (1 - fmt[fmt.dataset == "bv"].set_index("category").real).reindex(CORE)
assert dep.notna().all()
CUR = ["things", "lvis", "imagenet"]

def zs(df, cs): X = df.loc[cs].astype(float); return (X - X.mean()) / X.std()
def catcos(a, b, cs):
    A, B = zs(T[a], cs).values, zs(T[b], cs).values
    return pd.Series((A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1), index=cs)
def rdmv(a, cs): X = T[a].loc[cs].values.astype(float); return pdist((X - X.mean(0)) / (X.std(0) + 1e-10), "cosine")
def within_dom(x, cs):
    r = pd.Series(stats.rankdata(x), index=cs); g = pd.Series([DOM[c] for c in cs], index=cs)
    return r - r.groupby(g).transform("mean")

rng = np.random.default_rng(7)
def boot_idx(cs):
    g = np.array([DOM[c] for c in cs]); by = [np.flatnonzero(g == d) for d in sorted(set(g))]
    return [np.concatenate([rng.choice(v, len(v)) for v in by]) for _ in range(args.n)]
def ci(v): return np.percentile(v, 2.5), np.percentile(v, 97.5)
def pval(v): return max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 2 / len(v))

rows = []
# 1. category level, 150
S = {x: catcos("bv", x, CORE) for x in CUR}
IX = boot_idx(CORE); d = dep.values
for x in CUR:
    s = S[x].values
    for kind in ["overall", "within_domain"]:
        f = (lambda a, b, cs: stats.spearmanr(a, b).statistic) if kind == "overall" else \
            (lambda a, b, cs: stats.pearsonr(within_dom(a, cs), within_dom(b, cs)).statistic)
        obs = f(d, s, CORE)
        B = np.array([f(d[i], s[i], [CORE[j] for j in i]) for i in IX])
        rows.append({"analysis": f"1_dep_vs_similarity_{kind}", "x": x, "n": len(CORE), "estimate": obs,
                     "ci_low": ci(B)[0], "ci_high": ci(B)[1], "p": pval(B)})
    hi = dep > .5
    rows.append({"analysis": "1_median_similarity_dep_gt_.5", "x": x, "n": int(hi.sum()), "estimate": S[x][hi].median()})
    rows.append({"analysis": "1_median_similarity_dep_le_.5", "x": x, "n": int((~hi).sum()), "estimate": S[x][~hi].median()})

# 2-3. real only, 138: similarity and RDM agreement with all formats vs real only
dR = dep.reindex(REAL).values; IXR = boot_idx(REAL)
for x in CUR:
    sa, sr = catcos("bv", x, REAL), catcos("bv_real", x, REAL); ch = (sr - sa).values
    hi = dR > .5
    for lab, m in [("all", np.ones_like(hi)), ("dep_gt_.5", hi), ("dep_le_.5", ~hi)]:
        B = np.array([ch[i][m[i]].mean() if m[i].any() else np.nan for i in IXR])
        rows.append({"analysis": f"2_similarity_gain_real_only_{lab}", "x": x, "n": int(m.sum()), "estimate": ch[m].mean(),
                     "ci_low": np.nanpercentile(B, 2.5), "ci_high": np.nanpercentile(B, 97.5), "p": pval(B[~np.isnan(B)])})
    rows.append({"analysis": "2_dep_vs_gain_spearman", "x": x, "n": len(REAL), "estimate": stats.spearmanr(dR, ch).statistic})
    Ra, Rr, Rx = rdmv("bv", REAL), rdmv("bv_real", REAL), rdmv(x, REAL)
    oa, orr = stats.spearmanr(Ra, Rx).statistic, stats.spearmanr(Rr, Rx).statistic
    from scipy.spatial.distance import squareform
    Ma, Mr, Mx = squareform(Ra), squareform(Rr), squareform(Rx); B = []
    for i in IXR[:2000]:
        a, b = np.triu_indices(len(i), 1); ok = i[a] != i[b]; a, b = i[a][ok], i[b][ok]
        B.append(stats.spearmanr(Mr[a, b], Mx[a, b]).statistic - stats.spearmanr(Ma[a, b], Mx[a, b]).statistic)
    B = np.array(B)
    rows.append({"analysis": "3_rdm_rho_all_formats", "x": x, "n": len(REAL), "estimate": oa})
    rows.append({"analysis": "3_rdm_rho_real_only", "x": x, "n": len(REAL), "estimate": orr})
    rows.append({"analysis": "3_rdm_rho_gain_real_only", "x": x, "n": len(REAL), "estimate": orr - oa,
                 "ci_low": ci(B)[0], "ci_high": ci(B)[1], "p": pval(B)})

# 4. why the RDM moves little
hi = dep.reindex(REAL) > .5; n = len(REAL); k = int(hi.sum())
rows.append({"analysis": "4_share_rdm_pairs_with_dep_gt_.5", "n": k, "estimate": 1 - (n - k) * (n - k - 1) / (n * (n - 1))})
Ra, Rr = rdmv("bv", REAL), rdmv("bv_real", REAL)
rows.append({"analysis": "4_rho_bv_all_vs_real_rdm", "n": n, "estimate": stats.spearmanr(Ra, Rr).statistic})
sh = (zs(T["bv"], REAL) - zs(T["bv_real"], REAL))[hi.values]
C = 1 - pdist(sh.values, "cosine")
rows.append({"analysis": "4_shift_alignment_dep_gt_.5_mean_cos", "n": k, "estimate": C.mean()})
cs = list(sh.index); g = np.array([DOM[c] for c in cs]); a, b = np.triu_indices(len(cs), 1)
for lab, m in [("same_domain", g[a] == g[b]), ("diff_domain", g[a] != g[b])]:
    rows.append({"analysis": f"4_shift_alignment_{lab}", "n": int(m.sum()), "estimate": C[m].mean()})
# within-domain distances of depiction-heavy categories, all formats vs real only
for lab, R in [("all", Ra), ("real", Rr)]:
    M = squareform(R); ii = np.flatnonzero(hi.values)
    dd = [M[i, j] for x_, i in enumerate(ii) for j in ii[x_ + 1:] if DOM[REAL[i]] == DOM[REAL[j]]]
    rows.append({"analysis": f"4_mean_within_domain_distance_dep_gt_.5_{lab}", "n": len(dd), "estimate": np.mean(dd)})

out = pd.DataFrame(rows); out.to_csv(RES / "depiction_similarity_vs_rdm.csv", index=False)
print(RES / "depiction_similarity_vs_rdm.csv"); print(out.round(3).to_string())
