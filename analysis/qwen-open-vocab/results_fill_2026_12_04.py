#!/usr/bin/env python3
"""Numbers for placeholders in the 2026-12-04 Results draft (results.tex).

  A. Individual children: per-domain clustering in each of the 18 children's RDMs (which domains group in every child).
     Domain Delta/SD = (mean distance from the domain's categories to all other categories - mean within-domain distance)
     / SD of all distances; permutation p per child and domain (category labels shuffled, 2,000 permutations).
  B. Crowd-threshold robustness: RDM rho with BabyView and Delta/SD for every dataset on the categories kept by the
     stricter rule (precision >= .70) and by the Dawid-Skene model, vs the main set.
  C. All BabyView categories (828 with >= 300 boxes from >= 10 children): depicted share; categories absent or rare in
     VEDB and in the curated datasets.

  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python results_fill_2026_12_04.py
Outputs: results/numbers/results_fill_2026_12_04_{children_domains,crowd_threshold,bv828}.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist, squareform
import make_manuscript_figures as M

HERE = Path(__file__).resolve().parent; OUT = HERE / "results" / "numbers"
Q = M.Q; DOM = M.DOM
rng = np.random.default_rng(3)

def zr(X): return (X - X.mean(0)) / (X.std(0) + 1e-10)
def rdm(X): return squareform(pdist(zr(np.asarray(X, float)), "cosine"))
def dom_dsd(D, sem, d):
    i, j = np.triu_indices(len(sem), 1); x = D[i, j]; sd = x.std()
    inn = (sem[i] == d) & (sem[j] == d); out = (sem[i] == d) ^ (sem[j] == d)
    return (x[out].mean() - x[inn].mean()) / sd

# ---- A. children x domain
z = np.load(M.PRIV / f"open_renamed{M._T}/sums_dinov3.npz", allow_pickle=True)
subj, cats = list(z["subjects"]), list(z["categories"]); S, N = z["sum_all"], z["n_all"]
kids = pd.read_csv(HERE / f"results/open_renamed{M._T}/top_children_rdm_stats.csv").subject.tolist()
MAIN = list(Q.CORE)
domains = [d for d, n in pd.Series([DOM[c] for c in MAIN]).value_counts().items() if n >= 5]
rows = []
for s in kids:
    i = subj.index(s); cs = [c for c in MAIN if N[i, cats.index(c)] >= 5]; ix = [cats.index(c) for c in cs]
    D = rdm(S[i, ix] / N[i, ix, None]); sem = np.array([DOM[c] for c in cs])
    perm = [rng.permutation(sem) for _ in range(2000)]
    for d in domains:
        if (sem == d).sum() < 3: continue
        o = dom_dsd(D, sem, d); nb = np.array([dom_dsd(D, p, d) for p in perm])
        rows.append(dict(subject=s, domain=d, n_cat=int((sem == d).sum()), dsd=o, p_perm=((nb >= o).sum() + 1) / (len(nb) + 1)))
A = pd.DataFrame(rows); A.to_csv(OUT / "results_fill_2026_12_04_children_domains.csv", index=False)
summ = A.groupby("domain").agg(children=("subject", "size"), mean_dsd=("dsd", "mean"), min_dsd=("dsd", "min"),
                               n_p05=("p_perm", lambda p: int((p < .05).sum()))).sort_values("mean_dsd", ascending=False)
print("A. per-child domain clustering\n", summ.round(2).to_string())

# ---- B. crowd threshold robustness
k = pd.read_csv(HERE.parents[1] / "annotation/crowd_core182/out/private/crowd/categories.csv")
kd = pd.read_csv(HERE.parents[1] / "annotation/crowd_core182/out/private/crowd/categories_ds.csv")
print("ds columns:", kd.columns.tolist())
dscol = "keep_ds"
xd = np.load(HERE / f"out/crossdataset_renamed{M._T}/tables_dinov3.npz", allow_pickle=True)
T = {d: pd.DataFrame(xd[f"{d}__means"], index=list(xd[f"{d}__categories"])) for d in ["bv", "vedb", "lvis", "things", "imagenet"]}
outdoor = {"building", "stick", "shovel"}
sets = {"main (>.50)": MAIN,
        "strict (>=.70)": [c for c in k[k.keep_strict.astype(bool)].category if c in MAIN],
        "Dawid-Skene": [c for c in kd[kd[dscol].astype(bool)].category if c in set(T["bv"].index) and c not in outdoor]}
rows = []
for name, cs in sets.items():
    cs = [c for c in cs if all(c in T[d].index for d in T)]
    R = {d: rdm(T[d].loc[cs].values) for d in T}; iu = np.triu_indices(len(cs), 1)
    for d in T:
        rows.append(dict(set=name, n=len(cs), n_domains=len({DOM[c] for c in cs if not str(DOM[c]).startswith("other")}),
                         dataset=d, rho_with_bv=spearmanr(R["bv"][iu], R[d][iu]).statistic if d != "bv" else 1.0,
                         dsd=M.domain_stats(R[d], cs)))
    dr = M.strat_draws(cs, 2000, np.random.default_rng(5))
    for d in ["vedb", "lvis", "things", "imagenet"]:
        b = np.array([M.domain_stats(R["bv"], cs, idx=ix) - M.domain_stats(R[d], cs, idx=ix) for ix in dr])
        o = M.domain_stats(R["bv"], cs) - M.domain_stats(R[d], cs)
        rows.append(dict(set=name, n=len(cs), dataset="diff bv-" + d, dsd=o, ci_low=np.percentile(b, 2.5),
                         ci_high=np.percentile(b, 97.5), p=max(2 * min((b <= 0).mean(), (b >= 0).mean()), 2 / len(b))))
B = pd.DataFrame(rows); B.to_csv(OUT / "results_fill_2026_12_04_crowd_threshold.csv", index=False)
print("B. crowd threshold\n", B.round(3).to_string())
print(B.groupby("set")[["n", "n_domains"]].first())

# ---- C. 828 BabyView categories
c8 = pd.read_csv("/data2/j7yang/object-detection-offload/share/dinov3_category_means_2026-12-04/babyview_all_828/categories_828.csv")
cov = pd.read_csv(HERE / f"out/crossdataset_renamed{M._T}/coverage.csv", index_col=0)
c8 = c8.set_index("category").join(cov[["vedb", "things", "imagenet", "lvis"]])
import body_parts as BP
c8 = c8[BP.drop_body_parts(c8.index)]                        # 2026-12-18: no body parts (808 of the 828)
c8["dep"] = c8.n_depicted / c8.n_all
c8["vedb_lt30"] = c8.vedb.fillna(0) < 30
c8["curated_none"] = (c8[["things", "imagenet", "lvis"]].fillna(0) == 0).all(axis=1)
C = dict(n=len(c8), mostly_depicted=int((c8.dep > .5).sum()), dep_gt_90=int((c8.dep > .9).sum()),
         vedb_lt30=int(c8.vedb_lt30.sum()), vedb_zero=int((c8.vedb.fillna(0) == 0).sum()),
         curated_none=int(c8.curated_none.sum()),
         mostly_dep_and_vedb_lt30=int(((c8.dep > .5) & c8.vedb_lt30).sum()),
         share_dep_among_vedb_lt30=float((c8.dep[c8.vedb_lt30] > .5).mean()),
         share_dep_among_vedb_ge30=float((c8.dep[~c8.vedb_lt30] > .5).mean()),
         pooled_dep_share=float(c8.n_depicted.sum() / c8.n_all.sum()))
pd.Series(C).to_csv(OUT / "results_fill_2026_12_04_bv828.csv", header=["value"], index_label="key")
print("C. 828\n", pd.Series(C).round(3).to_string())
ex = c8[(c8.dep > .5) & c8.vedb_lt30].sort_values("n_all", ascending=False)
print("examples mostly depicted, rare/absent in VEDB:\n", ex[["n_all", "dep", "vedb", "things", "domain_things27"]].head(25).round(2).to_string())
