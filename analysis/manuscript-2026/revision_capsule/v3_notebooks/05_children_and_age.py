# %% [markdown]
# # 05. Individual children and age
#
# **Paper:** Results, "Idiosyncratic experiences across children support similar category structures"; Supplemental Figure A15; SI 1.5 ("Individual children", "Age").
#
# **Workflow**
# 1. One RDM per child on the main set: every child with ≥ 5 detections in ≥ 90% of the 150 categories (18 children).
#    A child's RDM uses the categories that child has; statistics are on those categories.
# 2. Per child: Spearman ρ with the pooled RDM of the other children and with THINGS; the child's Δ/SD against
#    THINGS's on the same categories (10,000 bootstrap resamples of categories within domain; BH across children).
#    Pairwise ρ between children (on the categories both have).
# 3. Age, within child: one RDM per child × 3-month window with ≥ 1,000 frames, on the categories seen ≥ 5 times in the
#    window (windows with < 100 such categories skipped; 75 as a check). Mixed model: measure ~ age within child + age
#    between children, random intercept and age slope per child; BH across the five measures.
#
# Inputs: `data/embeddings/bv_sums_by_child.npz`, `bv_sums_by_child_month.npz`; `data/counts/bv_frames_by_child_month.csv`.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from IPython.display import Image, display
from bvobjects import data as D, figures as F, stats as S

T = D.dataset_means()
DOM = D.DOMAIN                                 # one-member "other:<x>" domains kept apart (strata, Delta/SD)
MIN_N, MIN_COVER, N_BOOT = 5, 0.90, 10_000


def dsd(Dm, cs, idx=None):
    return S.dsd(Dm, [DOM.get(c, "other") for c in cs], idx)


# BabyView's pooled order on the main set (as Figure 5)
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
Dbv = S.rdm(T["bv"], D.MAIN); order = []
for d in F.S.DOMAIN_ORDER:
    cs = [c for c in D.MAIN if D.domain(c) == d]
    if len(cs) > 2:
        ix = [D.MAIN.index(c) for c in cs]
        cs = [cs[i] for i in leaves_list(linkage(squareform(Dbv[np.ix_(ix, ix)], checks=False), "average"))]
    order += cs

# %% [markdown]
# ## 1–2. Children with enough data

# %%
z = D.bv_sums(); subj, cats = list(z["subjects"]), list(z["categories"]); Ssum, N = z["sum_all"], z["n_all"]
ft = D.frames_total("bv").set_index("subject").frames
have = {s: [c for c in order if N[subj.index(s), cats.index(c)] >= MIN_N] for s in subj}
kids = sorted([s for s in subj if len(have[s]) >= MIN_COVER * len(order)], key=lambda s_: -ft[s_])
print(f"{len(kids)} children have >= {MIN_N} detections in >= {MIN_COVER:.0%} of the {len(order)} main-set categories")


def child_means(s, cs):
    i = subj.index(s); ix = [cats.index(c) for c in cs]
    return pd.DataFrame(Ssum[i, ix] / N[i, ix, None], index=cs)


iu = lambda n: np.triu_indices(n, 1)  # noqa: E731
R = {s: S.rdm(child_means(s, have[s]), have[s]) for s in kids}
pairs = []
for k, a in enumerate(kids):
    for b in kids[k + 1:]:
        cs = [c for c in have[a] if c in set(have[b])]
        pairs.append(dict(a=a, b=b, categories=len(cs), spearman=spearmanr(S.rdm(child_means(a, cs), cs)[iu(len(cs))],
                                                                            S.rdm(child_means(b, cs), cs)[iu(len(cs))]).statistic))
pairs = pd.DataFrame(pairs)
rng = np.random.default_rng(0); rows = []
for s in kids:
    cs = have[s]; Rc, Rb, Rt = R[s], S.rdm(T["bv"], cs), S.rdm(T["things"], cs)
    i_ = subj.index(s); ix_ = [cats.index(c) for c in cs]               # pooled RDM of the other children
    Ro = S.rdm(pd.DataFrame((Ssum[:, ix_].sum(0) - Ssum[i_, ix_]) / (N[:, ix_].sum(0) - N[i_, ix_])[:, None], index=cs), cs)
    dr = S.draws([DOM.get(c, "other") for c in cs], N_BOOT, rng)
    bs = np.array([dsd(Rc, cs, ix) - dsd(Rt, cs, ix) for ix in dr])
    a = iu(len(cs))
    rows.append(dict(subject=s, frames=int(ft[s]), categories=len(cs),
                     rho_pooled_bv=spearmanr(Rc[a], Rb[a]).statistic, rho_others_bv=spearmanr(Rc[a], Ro[a]).statistic,
                     rho_things=spearmanr(Rc[a], Rt[a]).statistic, child_dsd=dsd(Rc, cs), things_dsd=dsd(Rt, cs),
                     diff=dsd(Rc, cs) - dsd(Rt, cs), se=bs.std(ddof=1), p_boot=S.p_boot(bs)))
kid = pd.DataFrame(rows); kid["q_bh"] = S.bh(kid.p_boot)
kid.to_csv(D.out("05_children_and_age", "children_rdm_stats.csv"), index=False)
pairs.to_csv(D.out("05_children_and_age", "children_rdm_pairs.csv"), index=False)
print(f"pairs {len(pairs)}: mean rho {pairs.spearman.mean():.2f} ({pairs.spearman.min():.2f}-{pairs.spearman.max():.2f}); "
      f"with the other children {kid.rho_others_bv.mean():.2f}; with THINGS {kid.rho_things.mean():.2f}; "
      f"child Delta/SD {kid.child_dsd.mean():.2f}, THINGS on the same categories {kid.things_dsd.mean():.2f}; "
      f"child > THINGS: {(kid['diff'] > 0).sum()} of {len(kid)}")
kid.round(3)

# %%
full = {}
for s in kids:                                  # each child's RDM in the main-set order, missing categories NaN
    Dm = np.full((len(order), len(order)), np.nan); ix = [order.index(c) for c in have[s]]
    Dm[np.ix_(ix, ix)] = R[s]; full[s] = Dm
display(Image(F.children_rdms(full, kids, ft, order), width=800))

# %% [markdown]
# ## 3. Category geometry with age, within children

# %%
WIN, MIN_FRAMES = 3, 1000
MEASURES = {"dsd": "domain clustering (Δ/SD)", "dsd_vs_things": "Δ/SD minus THINGS's on the same categories",
            "rho_others": "RDM ρ with the other children", "rho_vedb": "RDM ρ with VEDB", "rho_things": "RDM ρ with THINGS"}
zm = D.bv_month_sums(); keys, mcats = zm["keys"], list(zm["categories"])
ix = [mcats.index(c) for c in D.MAIN]
Sm, Nm = zm["sum_all"][:, ix].astype(np.float64), zm["n_all"][:, ix]
unit = np.array([k.split("|")[0] for k in keys]); win = np.array([int(k.split("|")[1]) for k in keys]) // WIN
S_tot, N_tot = Sm.sum(0), Nm.sum(0)
fr = D.bv_month_frames(); fr["win"] = fr.month // WIN; fr["age_x_frames"] = fr.age_months * fr.frames
fw = fr.groupby(["subject", "win"])[["frames", "age_x_frames"]].sum()
fw["age"] = fw.age_x_frames / fw.frames                 # mean age of the window's frames


def windows(min_cats):
    rows = []
    for (u, w), f in fw.iterrows():
        if f.frames < MIN_FRAMES:
            continue
        sel = (unit == u) & (win == w)
        Sw, Nw = Sm[sel].sum(0), Nm[sel].sum(0)
        So, No = S_tot - Sm[unit == u].sum(0), N_tot - Nm[unit == u].sum(0)
        ok = (Nw >= MIN_N) & (No >= MIN_N); cs = [c for c, k in zip(D.MAIN, ok) if k]
        r = dict(unit=u, win=w, age=f.age, frames=int(f.frames), objects=int(Nw.sum()), n_cats=len(cs))
        if len(cs) >= min_cats:
            Rc = S.rdm(pd.DataFrame(Sw[ok] / Nw[ok, None], index=cs), cs)
            Ro = S.rdm(pd.DataFrame(So[ok] / No[ok, None], index=cs), cs)
            Rv, Rt = S.rdm(T["vedb"], cs), S.rdm(T["things"], cs); a = iu(len(cs))
            r.update(dsd=dsd(Rc, cs), dsd_things=dsd(Rt, cs), rho_others=spearmanr(Rc[a], Ro[a]).statistic,
                     rho_vedb=spearmanr(Rc[a], Rv[a]).statistic, rho_things=spearmanr(Rc[a], Rt[a]).statistic)
            r["dsd_vs_things"] = r["dsd"] - r["dsd_things"]
        rows.append(r)
    W = S.add_age(pd.DataFrame(rows))
    W["log_obj"] = np.log(W.objects); W["ncat_c"] = (W.n_cats - W.n_cats.mean()) / 10
    return W


def slopes(W):
    Aw = W.dropna(subset=["dsd"]); res = []
    for y, lab in MEASURES.items():
        r = dict(measure=y, label=lab, mean=Aw[y].mean(), sd=Aw[y].std(), **S.mixed(Aw, y))
        rc = S.mixed(Aw, y, " + log_obj + ncat_c"); r.update(slope_cov=rc.get("slope"), p_cov=rc.get("p"))
        b, se, p = S.child_fe(Aw, y); r.update(fe_slope=b * 12, fe_p=p)
        res.append(r)
    O = pd.DataFrame(res); O["q"] = S.bh(O.p)
    return Aw, O


for min_cats, suf in ((100, ""), (75, "_min75_categories")):
    W = windows(min_cats); Aw, O = slopes(W)
    W.to_csv(D.out("05_children_and_age", f"age_windows{suf}.csv"), index=False)
    O.to_csv(D.out("05_children_and_age", f"age_slopes{suf}.csv"), index=False)
    print(f">= {min_cats} categories: {len(Aw)} child-windows, {Aw.unit.nunique()} children, age {Aw.age.min():.0f}-{Aw.age.max():.0f} months")
    display(O[["measure", "mean", "slope", "lo", "hi", "p", "q", "re"]].round(3))
