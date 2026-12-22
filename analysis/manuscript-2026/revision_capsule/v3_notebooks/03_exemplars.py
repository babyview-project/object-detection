# %% [markdown]
# # 03. How similar children's exemplars are to each dataset's
#
# **Paper:** Results, "Children's views of objects look more like those in everyday scenes than curated photographs"; Supplemental Figure A8; SI 1.4.
#
# **Workflow**
# 1. Category means: every detection's DINOv3 embedding (unit length), averaged per category and dataset
#    (`data/embeddings/dataset_means.npz`).
# 2. Similarity of a category: cosine between BabyView's mean and the other dataset's mean, each dataset z-scored per
#    dimension over the 150 categories (the RDMs' preprocessing). Median per domain, 95% CI from 10,000 bootstrap
#    resamples of categories.
# 3. Everyday scenes against curated photographs: per category, mean similarity to VEDB and LVIS minus mean similarity
#    to THINGS and ImageNet; median, 10,000 bootstrap resamples.
# 4. Do depictions (toys, pictures, screens) lower similarity, or RDM agreement? Category bootstraps within domain.
# 5. Supplemental Figure A8.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from IPython.display import Image, display
from bvobjects import data as D, figures as F, stats as S

T = D.dataset_means()
OTHERS = ("things", "lvis", "imagenet", "vedb")
assert all(set(D.MAIN) <= set(T[k].index) for k in ("bv",) + OTHERS)

# %% [markdown]
# ## 2. Category-wise similarity to BabyView

# %%
Zb = S.zrows(T["bv"].loc[D.MAIN].values.astype(float))
rows = []
for o in OTHERS:
    Zo = S.zrows(T[o].loc[D.MAIN].values.astype(float))
    cos = (Zb * Zo).sum(1) / (np.linalg.norm(Zb, axis=1) * np.linalg.norm(Zo, axis=1))
    rows.append(pd.DataFrame({"category": D.MAIN, "other": o, "cosine": cos, "domain": [D.domain(c) for c in D.MAIN]}))
cw = pd.concat(rows, ignore_index=True)
cw.to_csv(D.out("03_exemplars", "similarity_categorywise.csv"), index=False)

rng = np.random.default_rng(0); rows = []
for o, g0 in cw.groupby("other"):
    for d, g in [("ALL", g0)] + list(g0.groupby("domain")):
        m, lo, hi = S.median_ci(g.cosine.values, rng)
        rows.append(dict(other=o, domain=d, categories=len(g), median=m, ci_low=lo, ci_high=hi))
by_domain = pd.DataFrame(rows)
by_domain.to_csv(D.out("03_exemplars", "similarity_by_domain.csv"), index=False)
by_domain[by_domain.domain == "ALL"].round(3)

# %%
w = cw.pivot(index="category", columns="other", values="cosine")
summ = [dict(measure=f"spearman similarity to {a} vs to {b}", value=stats.spearmanr(w[a], w[b]).statistic, n=len(w))
        for a, b in (("lvis", "things"), ("imagenet", "things"), ("vedb", "things"), ("vedb", "lvis"))]
top, low = w[list(OTHERS)].idxmax(axis=1), w[list(OTHERS)].idxmin(axis=1)
summ += [dict(measure=f"share of categories most similar in {o}", value=(top == o).mean(), n=len(w)) for o in OTHERS]
summ += [dict(measure="share of categories more similar in vedb than lvis", value=(w.vedb > w.lvis).mean(), n=len(w))]
summ += [dict(measure=f"share of categories least similar in {o}", value=(low == o).mean(), n=len(w)) for o in OTHERS]
summ += [dict(measure="median range across datasets", value=(w.max(axis=1) - w.min(axis=1)).median(), n=len(w))]
summ = pd.DataFrame(summ)
summ.to_csv(D.out("03_exemplars", "similarity_summary.csv"), index=False)
summ.round(3)

# %% [markdown]
# ## 3. Everyday scenes against curated photographs

# %%
d = (w[["vedb", "lvis"]].mean(axis=1) - w[["things", "imagenet"]].mean(axis=1)).dropna()
rng = np.random.default_rng(0)
boot = np.array([np.median(rng.choice(d.values, len(d))) for _ in range(10_000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
evc = pd.DataFrame([
    dict(measure="median_difference", n=len(d), value=d.median(), ci_low=lo, ci_high=hi),
    dict(measure="mean_difference", n=len(d), value=d.mean()),
    dict(measure="n_positive", n=len(d), value=int((d > 0).sum())),
    dict(measure="median_everyday", n=len(d), value=w[["vedb", "lvis"]].mean(axis=1).median()),
    dict(measure="median_curated", n=len(d), value=w[["things", "imagenet"]].mean(axis=1).median())])
evc.to_csv(D.out("03_exemplars", "similarity_everyday_vs_curated.csv"), index=False)
evc.round(3)

# %% [markdown]
# ## 4. Depictions, similarity and RDM agreement
# 1. Over the 150 categories: Spearman ρ between BabyView's depicted share and similarity to THINGS, LVIS, ImageNet
#    (also within domain: both ranked, domain means removed).
# 2. On the 136 categories every dataset has as real objects (all re-z-scored on them): similarity from real objects
#    only minus similarity from all formats.
# 3. RDM agreement on the same categories, BabyView all formats against real only.
# 4. Why the RDM moves little: how many RDM pairs involve a mostly depicted category, and how the depiction shifts
#    of those categories align.
#
# Bootstraps resample categories within domain (5,000 draws; 2,000 for the RDM differences), seed 7.
# Domains here keep the one-member "other:<category>" domains apart.

# %%
fmt = D.format_by_category()
dep = (1 - fmt[fmt.dataset == "bv"].set_index("category").real).reindex(D.MAIN)
assert dep.notna().all()
REAL = [c for c in D.REAL if all(c in set(T[k].index) for k in ["bv_real", "vedb_real", "things", "lvis", "imagenet"])]
CUR, N_DEP = ["things", "lvis", "imagenet"], 5000
DOM = D.DOMAIN


def zs(df, cs):
    X = df.loc[cs].astype(float); return (X - X.mean()) / X.std()


def catcos(a, b, cs):
    A, B = zs(T[a], cs).values, zs(T[b], cs).values
    return pd.Series((A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1), index=cs)


def rdmv(a, cs):
    return pdist(S.zrows(T[a].loc[cs].values.astype(float)), "cosine")


def within_dom(x, cs):
    r = pd.Series(stats.rankdata(x), index=cs); g = pd.Series([DOM[c] for c in cs], index=cs)
    return r - r.groupby(g).transform("mean")


rng = np.random.default_rng(7)
ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))                      # noqa: E731
pval = lambda v: max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 2 / len(v))  # noqa: E731
rows = []
# 1. category level, 150
Sim = {x: catcos("bv", x, D.MAIN) for x in CUR}
IX = S.draws([DOM[c] for c in D.MAIN], N_DEP, rng); dv = dep.values
for x in CUR:
    s = Sim[x].values
    for kind in ["overall", "within_domain"]:
        f = (lambda a, b, cs: stats.spearmanr(a, b).statistic) if kind == "overall" else \
            (lambda a, b, cs: stats.pearsonr(within_dom(a, cs), within_dom(b, cs)).statistic)
        obs = f(dv, s, D.MAIN)
        B = np.array([f(dv[i], s[i], [D.MAIN[j] for j in i]) for i in IX])
        rows.append({"analysis": f"1_dep_vs_similarity_{kind}", "x": x, "n": len(D.MAIN), "estimate": obs,
                     "ci_low": ci(B)[0], "ci_high": ci(B)[1], "p": pval(B)})
    hi_ = dep > .5
    rows.append({"analysis": "1_median_similarity_dep_gt_.5", "x": x, "n": int(hi_.sum()), "estimate": Sim[x][hi_].median()})
    rows.append({"analysis": "1_median_similarity_dep_le_.5", "x": x, "n": int((~hi_).sum()), "estimate": Sim[x][~hi_].median()})
# 2-3. real only: similarity and RDM agreement, all formats vs real only
dR = dep.reindex(REAL).values; IXR = S.draws([DOM[c] for c in REAL], N_DEP, rng)
for x in CUR:
    sa, sr = catcos("bv", x, REAL), catcos("bv_real", x, REAL); ch = (sr - sa).values
    hi_ = dR > .5
    for lab, m in [("all", np.ones_like(hi_)), ("dep_gt_.5", hi_), ("dep_le_.5", ~hi_)]:
        B = np.array([ch[i][m[i]].mean() if m[i].any() else np.nan for i in IXR])
        rows.append({"analysis": f"2_similarity_gain_real_only_{lab}", "x": x, "n": int(m.sum()), "estimate": ch[m].mean(),
                     "ci_low": np.nanpercentile(B, 2.5), "ci_high": np.nanpercentile(B, 97.5), "p": pval(B[~np.isnan(B)])})
    rows.append({"analysis": "2_dep_vs_gain_spearman", "x": x, "n": len(REAL), "estimate": stats.spearmanr(dR, ch).statistic})
    Ra, Rr, Rx = rdmv("bv", REAL), rdmv("bv_real", REAL), rdmv(x, REAL)
    oa, orr = stats.spearmanr(Ra, Rx).statistic, stats.spearmanr(Rr, Rx).statistic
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
hi_ = dep.reindex(REAL) > .5; n = len(REAL); k = int(hi_.sum())
rows.append({"analysis": "4_share_rdm_pairs_with_dep_gt_.5", "n": k, "estimate": 1 - (n - k) * (n - k - 1) / (n * (n - 1))})
Ra, Rr = rdmv("bv", REAL), rdmv("bv_real", REAL)
rows.append({"analysis": "4_rho_bv_all_vs_real_rdm", "n": n, "estimate": stats.spearmanr(Ra, Rr).statistic})
sh = (zs(T["bv"], REAL) - zs(T["bv_real"], REAL))[hi_.values]
Cs = 1 - pdist(sh.values, "cosine")
rows.append({"analysis": "4_shift_alignment_dep_gt_.5_mean_cos", "n": k, "estimate": Cs.mean()})
cs = list(sh.index); g = np.array([DOM[c] for c in cs]); a, b = np.triu_indices(len(cs), 1)
for lab, m in [("same_domain", g[a] == g[b]), ("diff_domain", g[a] != g[b])]:
    rows.append({"analysis": f"4_shift_alignment_{lab}", "n": int(m.sum()), "estimate": Cs[m].mean()})
for lab, R in [("all", Ra), ("real", Rr)]:
    M = squareform(R); ii = np.flatnonzero(hi_.values)
    dd = [M[i, j] for x_, i in enumerate(ii) for j in ii[x_ + 1:] if DOM[REAL[i]] == DOM[REAL[j]]]
    rows.append({"analysis": f"4_mean_within_domain_distance_dep_gt_.5_{lab}", "n": len(dd), "estimate": np.mean(dd)})
depic = pd.DataFrame(rows)
depic.to_csv(D.out("03_exemplars", "depiction_similarity_vs_rdm.csv"), index=False)
depic.round(3)

# %% [markdown]
# ## 5. Supplemental Figure A8

# %%
display(Image(F.similarity_by_category(cw), width=800))
