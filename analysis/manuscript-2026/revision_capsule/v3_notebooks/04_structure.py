# %% [markdown]
# # 04. Category geometry and domain clustering
#
# **Paper:** Results, "The objects in children's views are organized by superordinate domain"; Figures 4 and 5; Supplemental Figures A13 and A14; SI 1.5.
#
# **Workflow**
# 1. RDMs on the 150 main-set categories: z-score each dataset's category means per dimension, cosine distances.
#    BabyView in three versions: all formats, real objects only, depicted only (toys, pictures, screens; the 132
#    categories with ≥ 30 depicted exemplars).
# 2. Domain clustering, Δ/SD, overall and per THINGS-27 domain; BabyView against each dataset (no pooling), 10,000
#    bootstrap resamples of categories within domains, shared by all datasets; BH within each family (overall; domains).
# 3. RDM agreement (Spearman ρ); differences between BabyView's agreement with each pair of datasets (10,000 draws).
# 4. Does BabyView's clustering change with the exemplar format? All formats against real only, and against depicted only.
# 5. Figure 5, Supplemental Figures A13a (per domain) and A13b (real objects only, from the restricted pipeline).
# 6. Beyond the main set: the BabyView RDM over all 795 categories (Figure 4) and, on the 564 categories with ≥ 30
#    depicted exemplars, all formats against depicted only (Supplemental Figure A14); per-domain clustering with a
#    label-permutation test (2,000 shuffles).

# %%
import sys; sys.path.insert(0, "..")
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from IPython.display import Image, display
from bvobjects import data as D, figures as F, stats as S

N_BOOT, MIN_DEP, MIN_G = 10_000, 30, 3
T = D.dataset_means()
bv = D.bv_sums()
Sa, Sr, na, nr = D.pooled(bv, D.MAIN)
V = D.versions(Sa, Sr, na, nr)
va, _, vna, _ = D.pooled(D.vedb_sums(), D.MAIN)
M = {"bv_all": V["bv_all"], "bv_real": V["bv_real"], "vedb": va / np.maximum(vna, 1)[:, None],
     **{k: T[k].loc[D.MAIN].values.astype(float) for k in ("things", "lvis", "imagenet")}}
R150 = {k: S.rdm(v) for k, v in M.items()}
g150 = D.ANALYSIS_DOMAIN.reindex(D.MAIN).fillna("none").values      # THINGS-27 domains; "other:<x>" = own group
BV, OTH = ["bv_all", "bv_real"], ["vedb", "things", "lvis", "imagenet"]

# %% [markdown]
# ## 2. Domain clustering: each dataset, and BabyView minus each dataset

# %%
vc = pd.Series(g150).value_counts()
groups = [k for k in vc.index if vc[k] >= MIN_G and not str(k).startswith("other:") and k != "none"]
B = S.draws(g150, N_BOOT, np.random.default_rng(0))
pt = {k: S.group_dsd(R150[k], g150, groups) for k in R150}
bs = {k: np.array([S.group_dsd(R150[k], g150, groups, ix) for ix in B]) for k in R150}
ov = {k: S.dsd(R150[k], g150) for k in R150}
ovb = {k: np.array([S.dsd(R150[k], g150, ix) for ix in B]) for k in R150}
strength = pd.DataFrame([dict(dataset=k, group="ALL", n=len(g150), delta_sd=ov[k], se=ovb[k].std(ddof=1)) for k in R150] +
                        [dict(dataset=k, group=gr, n=int(vc[gr]), delta_sd=pt[k][j], se=np.nanstd(bs[k][:, j], ddof=1))
                         for k in R150 for j, gr in enumerate(groups)]).assign(grouping="THINGS-27 domains")
dif = []
for v in BV:
    part = []
    for o in OTH:
        for j, gr in enumerate(["ALL"] + groups):
            x = (ovb[v] - ovb[o]) if gr == "ALL" else (bs[v][:, j - 1] - bs[o][:, j - 1]); x = x[~np.isnan(x)]
            d = (ov[v] - ov[o]) if gr == "ALL" else (pt[v][j - 1] - pt[o][j - 1])
            part.append(dict(version=v, vs=o, group=gr, n=len(g150) if gr == "ALL" else int(vc[gr]), diff=d,
                             lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5), p=S.p_boot(x)))
    for fam in ([r for r in part if r["group"] == "ALL"], [r for r in part if r["group"] != "ALL"]):   # BH families
        for r, q in zip(fam, S.bh([r["p"] for r in fam])):
            r["q"] = q
    dif += part
dif = pd.DataFrame(dif).assign(grouping="THINGS-27 domains")
strength.to_csv(D.out("04_structure", "clustering_strength.csv"), index=False)
dif.to_csv(D.out("04_structure", "clustering_differences.csv"), index=False)
strength[strength.group == "ALL"].round(3)

# %%
dif[dif.group == "ALL"].round(3)

# %% [markdown]
# ## 3. RDM agreement: BabyView with each dataset, and the differences
# Here BabyView's RDM comes from its category means in `dataset_means.npz` (the same means as above).
# Bootstrap: categories resampled within domain (one-member domains kept apart), pairs of a category with its copy
# dropped, the same draws for every dataset; seed 11.

# %%
DS = ["vedb", "lvis", "things", "imagenet"]
Rt = {k: S.rdm(T[k], D.MAIN) for k in ["bv"] + DS}
iu = np.triu_indices(len(D.MAIN), 1)
obs = {k: stats.spearmanr(Rt["bv"][iu], Rt[k][iu]).statistic for k in DS}
Bt = np.empty((N_BOOT, len(DS)))
for t, ix in enumerate(S.draws([D.DOMAIN[c] for c in D.MAIN], N_BOOT, np.random.default_rng(11))):
    i, j = np.triu_indices(len(ix), 1); ok = ix[i] != ix[j]; a, b = ix[i][ok], ix[j][ok]
    x = stats.rankdata(Rt["bv"][a, b])
    Bt[t] = [stats.spearmanr(x, Rt[k][a, b]).statistic for k in DS]
rho_se = pd.DataFrame({"model": "dinov3", "n_categories": len(D.MAIN), "n_boot": N_BOOT, "a": "bv", "b": DS,
                       "spearman": [obs[k] for k in DS], "se": Bt.std(0, ddof=1),
                       "ci_low": np.percentile(Bt, 2.5, axis=0), "ci_high": np.percentile(Bt, 97.5, axis=0)})
rows = []
for (k, x), (l, y) in combinations(enumerate(DS), 2):
    d = Bt[:, k] - Bt[:, l]
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    rows.append({"model": "dinov3", "n_categories": len(D.MAIN), "n_boot": N_BOOT, "x": x, "y": y,
                 "rho_bv_x": obs[x], "rho_bv_y": obs[y], "diff": obs[x] - obs[y],
                 "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5), "p": max(p, 2 / N_BOOT)})
rho_dif = pd.DataFrame(rows)
rho_se.to_csv(D.out("04_structure", "rdm_agreement_bv.csv"), index=False)
rho_dif.to_csv(D.out("04_structure", "rdm_agreement_differences.csv"), index=False)
rho_dif.round(3)

# %% [markdown]
# ## 4. BabyView all formats against real only (150 categories) and depicted only (132 categories)

# %%
cats_dep = [c for c, a, r in zip(D.MAIN, na, nr) if a - r >= MIN_DEP]
Vdf = {k: pd.DataFrame(v, index=D.MAIN) for k, v in V.items()}
rows = []
for other, cats in (("bv_real", list(D.MAIN)), ("bv_depicted", cats_dep)):
    Ra, Ro = S.rdm(Vdf["bv_all"], cats), S.rdm(Vdf[other], cats)
    g = D.ANALYSIS_DOMAIN.reindex(cats).fillna("none").values
    Bf = S.draws(g, N_BOOT, np.random.default_rng(0))
    a, o = S.dsd(Ra, g), S.dsd(Ro, g)
    x = np.array([S.dsd(Ra, g, ix) - S.dsd(Ro, g, ix) for ix in Bf])
    rows.append(dict(version="bv_all", vs=other, n=len(cats), dsd_all=a, dsd_other=o, diff=a - o,
                     lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5), se=x.std(ddof=1), p=S.p_boot(x)))
by_format = pd.DataFrame(rows); by_format["q"] = S.bh(by_format.p)
by_format.to_csv(D.out("04_structure", "clustering_by_format.csv"), index=False)
by_format.round(3)

# %% [markdown]
# ## 5. Figure 5 and Supplemental Figure A13
# Categories in one order for every RDM: by domain (display domains), average linkage on the BabyView RDM within each.

# %%
order = []
Dbv = S.rdm(T["bv"], D.MAIN)
for d in F.S.DOMAIN_ORDER:
    cs = [c for c in D.MAIN if D.domain(c) == d]
    if len(cs) > 2:
        ix = [D.MAIN.index(c) for c in cs]
        cs = [cs[i] for i in leaves_list(linkage(squareform(Dbv[np.ix_(ix, ix)], checks=False), "average"))]
    order += cs
n = len(order)
R5 = {k: S.rdm(T[k], order) for k in ["bv"] + F.BOT}
R5["bv_real"] = S.rdm(Vdf["bv_real"], order)
ndep = pd.Series(na - nr, index=D.MAIN)
have = np.array([ndep[c] >= MIN_DEP for c in order]); sub = [c for c, h in zip(order, have) if h]
hi = np.flatnonzero(have); Dd = np.full((n, n), np.nan)
Dd[np.ix_(hi, hi)] = S.rdm(Vdf["bv_depicted"], sub); R5["bv_depicted"] = Dd
A = np.full((7, 7), np.nan)                     # agreement; depicted only on the pairs of its categories
for i, a in enumerate(F.KS):
    for j, b in enumerate(F.KS):
        if i > j:
            A[i, j] = S.spearman_upper(R5[a], R5[b])
# overall clustering: six versions from section 2; depicted only here, on its categories
gs = D.ANALYSIS_DOMAIN.reindex(sub).fillna("none").values; Dsub = Dd[np.ix_(hi, hi)]
Bs = S.draws(gs, N_BOOT, np.random.default_rng(0))
num = strength[strength.group == "ALL"].set_index("dataset")[["n", "delta_sd", "se"]].copy()
num.loc["bv_depicted"] = [len(sub), S.dsd(Dsub, gs), np.std([S.dsd(Dsub, gs, ix) for ix in Bs], ddof=1)]
num = num.loc[["bv_all", "bv_real", "bv_depicted", "vedb", "lvis", "things", "imagenet"]]
num.to_csv(D.out("04_structure", "fig5_clustering.csv"))
pd.DataFrame(A, index=F.KS, columns=F.KS).to_csv(D.out("04_structure", "fig5_agreement.csv"))
pd.DataFrame(A, index=F.KS, columns=F.KS).round(2)

# %% [markdown]
# BabyView depicted only against each dataset, on the 132 depicted categories (10,000 draws, seed 0):

# %%
Rd = {k: S.rdm(T[k], cats_dep) for k in F.BOT}
Rd["bv_depicted"] = S.rdm(Vdf["bv_depicted"], cats_dep)
gd = D.ANALYSIS_DOMAIN.reindex(cats_dep).fillna("none").values
Bd = S.draws(gd, N_BOOT, np.random.default_rng(0))
pt_d = {k: S.dsd(Rd[k], gd) for k in Rd}; bs_d = {k: np.array([S.dsd(Rd[k], gd, ix) for ix in Bd]) for k in Rd}
dep_dif = pd.DataFrame([dict(version="bv_depicted", vs=o, n=len(cats_dep), diff=pt_d["bv_depicted"] - pt_d[o],
                             lo=np.percentile(bs_d["bv_depicted"] - bs_d[o], 2.5), hi=np.percentile(bs_d["bv_depicted"] - bs_d[o], 97.5),
                             p=S.p_boot(bs_d["bv_depicted"] - bs_d[o]), dsd_dep=pt_d["bv_depicted"], dsd_other=pt_d[o]) for o in F.BOT])
dep_dif["q"] = S.bh(dep_dif.p)
dep_dif.to_csv(D.out("04_structure", "clustering_depicted_vs_datasets.csv"), index=False)
dep_dif.round(3)

# %%
display(Image(F.structure(R5, order, have, A, num, dif[dif.group == "ALL"]), width=800))

# %%
rows_a13 = [d for d in dict.fromkeys(D.domain(c) for c in order) if d != "other"]
display(Image(F.clustering_by_domain(strength, dif, rows_a13), width=800))

# %% [markdown]
# Supplemental Figure A13b: per-domain clustering on the real-object categories, from the restricted pipeline
# (`data/precomputed/structure/cluster_strength_by_domain_real*.csv`).

# %%
dr = pd.read_csv(D.PRE / "structure" / "cluster_strength_by_domain_real.csv"); dr = dr[(dr.model == "dinov3") & (dr.domain != "ALL")]
sg = pd.read_csv(D.PRE / "structure" / "cluster_strength_by_domain_real_differences.csv"); sg = sg[(sg.model == "dinov3") & (sg.measure == "delta_sd")]
display(Image(F.real_only_by_domain(dr, sg, len(D.REAL)), width=800))

# %% [markdown]
# ## 6. Beyond the main set: the 795 open-vocabulary categories (Figure 4)

# %%
cats = list(bv["categories"]); keep = D.included(cats)
c795 = [c for c, k in zip(cats, keep) if k]
X = bv["sum_all"].astype(float).sum(0)[keep] / np.maximum(bv["n_all"].sum(0)[keep], 1)[:, None]
nbox = bv["n_all"].sum(0)[keep]
D0 = S.rdm(pd.DataFrame(X, index=c795), c795)
o4, disp, dom, mains = F.display_blocks(c795, D0)
D4 = D0[np.ix_(o4, o4)]; oc = [c795[i] for i in o4]
doms = np.array([dom[c] for c in oc]); dsp = np.array([disp[c] for c in oc]); in_main = np.isin(oc, D.MAIN)
grp = [d for d in mains if (doms == d).sum() >= 3]
obs4 = S.group_dsd(D4, doms, grp); rng = np.random.default_rng(0)
null = np.array([S.group_dsd(D4, rng.permutation(doms), grp) for _ in range(2000)])
p4 = S.p_perm(null, obs4)
all795 = pd.DataFrame({"domain": grp, "n": [int((doms == g).sum()) for g in grp],
                       "n_main_set": [int(((doms == g) & in_main).sum()) for g in grp], "delta_sd": obs4,
                       "null_97.5": np.percentile(null, 97.5, axis=0), "p": p4, "q": S.bh(p4)})
all795.to_csv(D.out("04_structure", "clustering_795_categories.csv"), index=False)
print(len(oc), "categories,", int(nbox.sum()), "detections")
display(Image(F.rdm_all_categories(D4, oc, dsp, nbox[o4]), width=800))
all795.round(3)

# %% [markdown]
# ## 6 (continued). All formats against depicted only, on the 564 categories with ≥ 30 depicted exemplars (A14)
# Real only (categories with ≥ 30 real exemplars, 486) is tested the same way; the three RDMs are compared with
# Spearman ρ. Permutations: 2,000 per version, one random stream (seed 0), all formats first.

# %%
Sa8, Sr8 = bv["sum_all"].astype(float).sum(0), bv["sum_real"].astype(float).sum(0)
na8, nr8 = bv["n_all"].sum(0), bv["n_real"].sum(0); nd8 = na8 - nr8
k14 = (nd8 >= MIN_DEP) & keep
c14 = [c for c, k in zip(cats, k14) if k]; Sa8, Sr8, na8, nr8, nd8 = Sa8[k14], Sr8[k14], na8[k14], nr8[k14], nd8[k14]
Da = S.rdm(pd.DataFrame(Sa8 / np.maximum(na8, 1)[:, None], index=c14), c14)
Dd_ = S.rdm(pd.DataFrame((Sa8 - Sr8) / nd8[:, None], index=c14), c14)
kr = nr8 >= MIN_DEP; rc = [c for c, k in zip(c14, kr) if k]
Dr_ = S.rdm(pd.DataFrame(Sr8[kr] / nr8[kr][:, None], index=rc), rc)
o14, disp, dom, mains = F.display_blocks(c14, Da)
oc = [c14[i] for i in o14]; n14 = len(oc)
A14 = Da[np.ix_(o14, o14)]; Dd14 = Dd_[np.ix_(o14, o14)]
posr = {c: i for i, c in enumerate(rc)}; Dr14 = np.full((n14, n14), np.nan)
hr = np.flatnonzero([c in posr for c in oc]); srr = [posr[oc[i]] for i in hr]
Dr14[np.ix_(hr, hr)] = Dr_[np.ix_(srr, srr)]
g = np.array([dom[c] for c in oc]); grp = [d for d in mains if (g == d).sum() >= 3]
rng = np.random.default_rng(0); rows = []
for ver, Dm, gg, gp in (("all formats", A14, g, grp), ("depicted only", Dd14, g, grp),
                        ("real only", Dr14[np.ix_(hr, hr)], g[hr], [d for d in mains if (g[hr] == d).sum() >= 3])):
    ob = S.group_dsd(Dm, gg, gp); nl = np.array([S.group_dsd(Dm, rng.permutation(gg), gp) for _ in range(2000)])
    p = S.p_perm(nl, ob); q = S.bh(p)
    rows += [dict(version=ver, domain=d, n=int((gg == d).sum()), delta_sd=ob[j], null_975=np.percentile(nl[:, j], 97.5),
                  p=p[j], q=q[j]) for j, d in enumerate(gp)]
breadth = pd.DataFrame(rows)
breadth["rho_all_vs_depicted"] = S.spearman_upper(A14, Dd14); breadth["rho_all_vs_real"] = S.spearman_upper(A14, Dr14)
breadth["rho_real_vs_depicted"] = S.spearman_upper(Dr14, Dd14); breadth["n_real_categories"] = len(hr)
breadth.to_csv(D.out("04_structure", "clustering_by_format_564_categories.csv"), index=False)
print(n14, "categories;", len(hr), "with >= 30 real exemplars; rho all-depicted", round(breadth.rho_all_vs_depicted[0], 2),
      "all-real", round(breadth.rho_all_vs_real[0], 2), "real-depicted", round(breadth.rho_real_vs_depicted[0], 2))
display(Image(F.rdm_by_format(A14, Dd14, oc, np.array([disp[c] for c in oc]), nd8[o14], np.ones(n14, bool)), width=800))
breadth.pivot(index="domain", columns="version", values="delta_sd").round(2)
