#!/usr/bin/env python3
"""Real-world size in children's everyday views (VSS 2027 abstract; exploratory, 2026-12-04).

Real-world size per category from THINGSplus (Stoinski et al., 2024; OSF jum2f, object-level property ratings,
downloaded to /data2/j7yang/ext/thingsplus/): size_mean (0-520 scale, sand grain .. skyscraper; roughly logarithmic) and
property_lives_mean (1-7; kept, but animacy = THINGS-27 animal domain, since "lives" includes plants). Category value = the THINGS concept mapped with hypernym distance 0 (exact) if any,
else the median over the THINGS concepts mapped to the category (mapping/map_things.csv). External ratings, so "big
objects are farther away" is not built in (physical size from depth x box size would be).

Boxes: BabyView, main set (150), Qwen boxes with Depth Pro 2 depth (full 0.2 Hz run), distance rescaled to the spec
focal length (430 px; depth_analysis.load). Visual size = box area / frame area. Real = Qwen format "real".

  prep     per-box table (private) and DINOv3 sums per (child, category, real, near half, large-on-screen half,
           older half), from the Qwen embedding shards. near / large = within-category median split; older = box age
           above the median box age.
  analyze  1 category stats vs real-world size (Spearman over categories, category-bootstrap CI)
           2 size groups (tertiles of THINGSplus size over the 150): distance, visual size, spread, share depicted
           3 development: per (child, month, size group) median log distance / log area ~ age x size group, mixed model
           4 RDMs: Spearman(DINOv3 category RDM, |size_i - size_j|), alone and partialling visual-size and distance
             differences, on slices (all, real, depicted-including, near, far, large, small on screen, younger, older)

  /data/j7yang/anaconda3/envs/vislearnlabpy/bin/python realworld_size.py prep
  /data/j7yang/anaconda3/envs/vislearnlabpy/bin/python realworld_size.py analyze
  /data/j7yang/anaconda3/envs/vislearnlabpy/bin/python realworld_size.py claims    # CIs for every abstract number; RDM controls incl.
                                                                                  # semantic domain, within-domain pairs, slice differences, per child
Outputs: out/private/realworld_size/ (per-box table, sums: private); results/realworld_size/*.csv (category-level and
aggregate only).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
PRIV = HERE / "out" / "private" / "realworld_size"
RES = HERE / "results" / "realworld_size"
STORE = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1/shards")
TPLUS = Path("/data2/j7yang/ext/thingsplus/property-ratings.tsv")
MAIN = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()]
N_BOOT, SEED = 2000, 0
KEYS = ["real", "near", "large", "older"]


# ---------------------------------------------------------------- ratings
def ratings() -> pd.DataFrame:
    m = pd.read_csv(HERE / "mapping" / "map_things.csv")
    p = pd.read_csv(TPLUS, sep="\t").rename(columns={"uniqueID": "id"})
    x = m.merge(p[["id", "size_mean", "property_lives_mean"]], on="id", how="left")
    x = x[x.category.isin(MAIN)]
    rows = []
    for c, g in x.groupby("category"):
        g0 = g[g.hypernym_distance == 0]; src = g0 if len(g0) else g
        rows.append(dict(category=c, size=src.size_mean.median(), lives=src.property_lives_mean.median(),
                         things=", ".join(src.id), exact=bool(len(g0))))
    R = pd.DataFrame(rows).set_index("category")
    dom = pd.read_csv(HERE / "out" / "private" / "open_renamed_things27" / "categories.csv", index_col=0).domain
    R["domain"] = dom.reindex(R.index).fillna("other").str.replace(r"^other:.*", "other", regex=True)
    R["things_median"] = p.size_mean.median()
    return R


# ---------------------------------------------------------------- prep
def prep():
    import depth_analysis as DA
    PRIV.mkdir(parents=True, exist_ok=True)
    _, bx, _ = DA.load("dp2", "all", coords=True)
    bx = bx[(bx.dataset == "bv") & bx.main].copy()
    bx["area"] = bx["area"].astype(float)
    bx["near"] = bx.d < bx.groupby("cat").d.transform("median")
    bx["large"] = bx.area > bx.groupby("cat").area.transform("median")
    bx["older"] = bx.age_months > bx.age_months.median()
    cols = ["video_id", "frame_number", "xmin", "ymin", "xmax", "ymax", "cat", "format", "real", "indoor", "d", "area",
            "cx", "cy", "unit", "age_months", "near", "large", "older"]
    bx = bx[cols].reset_index(drop=True)
    bx.to_pickle(PRIV / "bv_boxes.pkl")
    print(f"{len(bx):,} BabyView main-set boxes with depth; {bx.unit.nunique()} children; median box age "
          f"{bx.age_months.median():.1f} months", flush=True)
    by_vid = {v: g for v, g in bx.groupby("video_id")}
    with Pool(24) as pool:
        parts = pool.map(_sum_video, [(v, by_vid[v]) for v in by_vid], chunksize=4)
    S, N = defaultdict(lambda: np.zeros(768)), defaultdict(int)
    miss = 0
    for s, n, m in parts:
        miss += m
        for k in s:
            S[k] += s[k]; N[k] += n[k]
    with open(PRIV / "dino_sums.pkl", "wb") as f:
        pickle.dump(dict(S=dict(S), N=dict(N)), f)
    print(f"sums: {len(S):,} cells, {sum(N.values()):,} boxes embedded; {miss:,} depth boxes without an embedding")


def _sum_video(arg):
    v, g = arg
    f = STORE / f"{v}.npz"
    if not f.exists():
        f = STORE / f"{v}_rotated.npz"
    S, N = defaultdict(lambda: np.zeros(768)), defaultdict(int)
    if not f.exists():
        return {}, {}, len(g)
    z = np.load(f, allow_pickle=True)
    if len(z["image_id"]) == 0:
        return {}, {}, len(g)
    e = pd.DataFrame(z["bbox"].astype(np.float32), columns=["xmin", "ymin", "xmax", "ymax"])
    e["frame_number"] = z["frame_number"]; e["_r"] = np.arange(len(e))
    k = ["frame_number", "xmin", "ymin", "xmax", "ymax"]
    g = g.copy(); g[["xmin", "ymin", "xmax", "ymax"]] = g[["xmin", "ymin", "xmax", "ymax"]].astype(np.float32)
    j = g.merge(e.drop_duplicates(k), on=k, how="left")
    ok = j._r.notna()
    E = z["dino_emb"][j._r[ok].astype(int).to_numpy()].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    jj = j[ok]
    keys = list(zip(jj.unit, jj.cat, *(jj[c] for c in KEYS)))
    for key, x in zip(keys, E):
        S[key] += x; N[key] += 1
    return dict(S), dict(N), int((~ok).sum())


# ---------------------------------------------------------------- analyze helpers
def boot_ci(f, n, rng, *args):
    vals = []
    for _ in range(N_BOOT):
        ix = rng.integers(0, n, n)
        vals.append(f(ix, *args))
    return np.nanpercentile(vals, [2.5, 97.5])


def rdm(M):
    M = (M - M.mean(0)) / (M.std(0) + 1e-10)
    return squareform(pdist(M, "cosine"))


def pairs_rho(D, X, ix, covs=()):
    """Spearman between D and X over category pairs of a bootstrap draw (self-pairs dropped); covs partialled (ranks)."""
    a, b = np.triu_indices(len(ix), 1); a, b = ix[a], ix[b]; ok = a != b; a, b = a[ok], b[ok]
    y, x = stats.rankdata(D[a, b]), stats.rankdata(X[a, b])
    if covs:
        Z = np.column_stack([np.ones(len(a))] + [stats.rankdata(C[a, b]) for C in covs])
        y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; x = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        return np.corrcoef(x, y)[0, 1]
    return stats.pearsonr(x, y)[0]


# ---------------------------------------------------------------- analyze
def analyze():
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    R = ratings()
    bx = pd.read_pickle(PRIV / "bv_boxes.pkl")
    bx["la"] = np.log10(bx.area); bx["ld"] = np.log10(bx.d)
    R["group"] = pd.qcut(R["size"], 3, labels=["small", "medium", "big"])
    R["animate"] = R.domain == "animal"          # THINGSplus "lives" also counts plants and vegetables
    print(f"{len(bx):,} boxes, {bx.unit.nunique()} children, {bx.cat.nunique()} categories; real {bx.real.mean():.0%}")
    print("size groups (THINGSplus size, 0-520):", R.groupby("group", observed=True)["size"].agg(["min", "max", "size"]).round(0).to_dict("index"))

    # 1 category stats -------------------------------------------------------
    def cat_stats(b):
        g = b.groupby("cat")
        C = pd.DataFrame(dict(
            boxes=g.size(), children=g.unit.nunique(),
            dist_m=g.d.median(), area_pct=100 * g.area.median(),
            ld_sd=g.ld.std(), la_sd=g.la.std(),
            la_range=g.la.quantile(.9) - g.la.quantile(.1),                      # log10 units: 10-90% spread
            near05=g.d.apply(lambda s: (s < .5).mean()),
            area_near_pct=100 * b[b.d < .5].groupby("cat").area.median(),        # visual size when within 0.5 m
            depicted=1 - g.real.mean()))
        # within-category slope log area ~ log distance
        C["slope_area_dist"] = g.apply(lambda q: np.polyfit(q.ld, q.la, 1)[0] if len(q) > 20 else np.nan)
        return C.join(R, how="inner")

    out = []
    for nm, b in (("real", bx[bx.real]), ("all formats", bx)):
        C = cat_stats(b)
        if nm == "real":
            C.round(4).to_csv(RES / "category_stats_real.csv")
        else:
            C.round(4).to_csv(RES / "category_stats_all.csv")
        for m in ["dist_m", "area_pct", "la_sd", "la_range", "ld_sd", "near05", "depicted", "area_near_pct"]:
            ok = C[m].notna() & C["size"].notna(); c = C[ok]
            r = stats.spearmanr(c["size"], c[m]).statistic
            lo, hi = boot_ci(lambda ix: stats.spearmanr(c["size"].to_numpy()[ix], c[m].to_numpy()[ix]).statistic, len(c), rng)
            r_in = stats.spearmanr(c[~c.animate]["size"], c[~c.animate][m]).statistic
            out.append(dict(boxes=nm, measure=m, rho_size=r, lo=lo, hi=hi, categories=len(c), rho_inanimate=r_in))
    S1 = pd.DataFrame(out); S1.round(3).to_csv(RES / "size_correlations.csv", index=False)
    print("\n== 1. Category measures vs real-world size (Spearman over categories)\n", S1.round(3).to_string(index=False))

    # 2 size groups ----------------------------------------------------------
    rows = []
    for nm, b in (("real", bx[bx.real]), ("all formats", bx)):
        C = cat_stats(b)
        b = b.merge(R[["group"]], left_on="cat", right_index=True)
        # child-level: per child x group median, then mean over children (+SE)
        u = b.groupby(["group", "unit"], observed=True).agg(d=("d", "median"), a=("area", "median"),
                                                            n05=("d", lambda s: (s < .5).mean())).reset_index()
        for grp, q in C.groupby("group", observed=True):
            uu = u[u.group == grp]
            rows.append(dict(boxes=nm, group=grp, categories=len(q), box_share=q.boxes.sum() / C.boxes.sum(),
                             size_range=f"{q['size'].min():.0f}-{q['size'].max():.0f}",
                             dist_m_child=uu.d.mean(), dist_se=uu.d.std() / np.sqrt(len(uu)),
                             area_pct_child=100 * uu.a.mean(), area_se=100 * uu.a.std() / np.sqrt(len(uu)),
                             within0p5_child=uu.n05.mean(),
                             cat_median_dist=q.dist_m.median(), cat_median_area_pct=q.area_pct.median(),
                             la_range_median=q.la_range.median(), la_sd_median=q.la_sd.median(),
                             area_near_pct_median=q.area_near_pct.median(),
                             depicted_median=q.depicted.median(), animate=q.animate.sum(), children=len(uu)))
    G = pd.DataFrame(rows); G.round(4).to_csv(RES / "size_groups.csv", index=False)
    print("\n== 2. Size groups (tertiles)\n", G.round(3).to_string(index=False))
    # vehicles, animals, furniture
    Ca = pd.read_csv(RES / "category_stats_all.csv", index_col=0)
    D = Ca.groupby("domain").agg(categories=("boxes", "size"), size=("size", "median"), dist_m=("dist_m", "median"),
                                 area_pct=("area_pct", "median"), depicted=("depicted", "median"),
                                 la_range=("la_range", "median"))
    D.round(3).to_csv(RES / "domains.csv")
    print("\n== domains (all formats; category medians)\n", D.round(3).to_string())
    print("\nvehicles:\n", Ca[Ca.domain == "vehicle"][["boxes", "size", "dist_m", "area_pct", "depicted"]].round(3).to_string())
    # THINGS-wide median as an external small/big cut
    tm = R.things_median.iloc[0]
    print(f"\nTHINGS-wide median size {tm:.0f}: {int((R['size'] < tm).sum())} of {len(R)} main-set categories smaller; "
          f"share of real boxes in smaller categories {bx[bx.real].cat.map(R['size']).lt(tm).mean():.0%}")

    # 3 development ----------------------------------------------------------
    import statsmodels.formula.api as smf
    b = bx[bx.real].merge(R[["group"]], left_on="cat", right_index=True)
    b["month"] = np.floor(b.age_months)
    u = b.groupby(["unit", "month", "group"], observed=True).agg(ld=("ld", "median"), la=("la", "median"),
                                                                 n=("ld", "size")).reset_index()
    u = u[u.n >= 20]
    u["age_c"] = u.month - u.groupby("unit").month.transform("mean")
    u["age_m"] = u.groupby("unit").month.transform("mean") - u.month.mean()
    u["group"] = u.group.astype(str)
    rows = []
    for y in ("ld", "la"):
        for grp in ("small", "medium", "big"):
            q = u[u.group == grp]
            f = smf.mixedlm(f"{y} ~ age_c + age_m", q, groups=q.unit).fit(reml=True)
            rows.append(dict(measure=y, group=grp, pct_per_year=100 * (10 ** (12 * f.params.age_c) - 1),
                             p=f.pvalues.age_c, cells=len(q), children=q.unit.nunique()))
        f = smf.mixedlm(f"{y} ~ age_c * C(group, Treatment('small')) + age_m", u, groups=u.unit).fit(reml=True)
        for t in f.params.index:
            if t.startswith("age_c:"):
                rows.append(dict(measure=y, group=t, pct_per_year=np.nan, coef=f.params[t], p=f.pvalues[t]))
    A = pd.DataFrame(rows); A.round(4).to_csv(RES / "development.csv", index=False)
    print("\n== 3. Development (real objects; within-child age; % change per year of the median)\n", A.round(4).to_string(index=False))

    # 4 RDMs -----------------------------------------------------------------
    with open(PRIV / "dino_sums.pkl", "rb") as f:
        Z = pickle.load(f)
    keys = list(Z["S"]); K = pd.DataFrame(keys, columns=["unit", "cat"] + KEYS)
    K["n"] = [Z["N"][k] for k in keys]; SV = np.stack([Z["S"][k] for k in keys])
    cats = sorted(R.index)
    size = R.loc[cats, "size"].to_numpy(); lives = R.loc[cats, "animate"].to_numpy().astype(float)
    SZ = np.abs(size[:, None] - size[None, :]); AN = np.abs(lives[:, None] - lives[None, :])
    slices = {"all": K.index == K.index, "real": K.real, "near half": K.near, "far half": ~K.near,
              "large on screen": K.large, "small on screen": ~K.large, "younger": ~K.older, "older": K.older,
              "real, near": K.real & K.near, "real, far": K.real & ~K.near}
    rows, RD = [], {}
    for nm, m in slices.items():
        m = np.asarray(m, bool); k = K[m]; sv = SV[m]
        sums = pd.DataFrame(sv).groupby(k.cat.to_numpy()).sum(); n = k.groupby("cat").n.sum()
        good = [c for c in cats if c in n.index and n[c] >= 20]
        M = (sums.loc[good].to_numpy() / n[good].to_numpy()[:, None])
        ix = np.array([cats.index(c) for c in good])
        Dm = rdm(M); RD[nm] = (good, Dm)
        # visual-size and distance difference matrices from the same slice's boxes
        bsel = bx[bx.cat.isin(good)]
        if nm != "all":
            col = {"real": "real", "near half": "near", "far half": "near", "large on screen": "large",
                   "small on screen": "large", "younger": "older", "older": "older"}
            if nm.startswith("real,"):
                bsel = bsel[bsel.real & (bsel.near == (nm == "real, near"))]
            else:
                want = nm in ("real", "near half", "large on screen", "older")
                bsel = bsel[bsel[col[nm]] == want]
        la = bsel.groupby("cat").la.median().reindex(good).to_numpy(); ld = bsel.groupby("cat").ld.median().reindex(good).to_numpy()
        LA, LD = np.abs(la[:, None] - la[None, :]), np.abs(ld[:, None] - ld[None, :])
        S_, A_ = SZ[np.ix_(ix, ix)], AN[np.ix_(ix, ix)]
        all_ix = np.arange(len(good))
        r0 = pairs_rho(Dm, S_, all_ix); r1 = pairs_rho(Dm, S_, all_ix, (LA, LD)); r2 = pairs_rho(Dm, S_, all_ix, (LA, LD, A_))
        ci0 = boot_ci(lambda b_: pairs_rho(Dm, S_, b_), len(good), rng)
        ci2 = boot_ci(lambda b_: pairs_rho(Dm, S_, b_, (LA, LD, A_)), len(good), rng)
        rv = pairs_rho(Dm, LA, all_ix)
        rows.append(dict(slice=nm, categories=len(good), boxes=int(k.n.sum()), rho_size=r0, lo=ci0[0], hi=ci0[1],
                         rho_size_partial_vis_dist=r1, rho_size_partial_vis_dist_animacy=r2, lo_p=ci2[0], hi_p=ci2[1],
                         rho_visual_size=rv))
        print(f"  {nm}: {len(good)} cats, rho_size {r0:.3f} [{ci0[0]:.3f}, {ci0[1]:.3f}], partial {r2:.3f}", flush=True)
    Rr = pd.DataFrame(rows); Rr.round(4).to_csv(RES / "rdm_size.csv", index=False)
    # agreement between slices
    rows = []
    for a, b_ in (("near half", "far half"), ("large on screen", "small on screen"), ("younger", "older"), ("real", "all")):
        ga, Da = RD[a]; gb, Db = RD[b_]; common = [c for c in ga if c in gb]
        ia, ib = [ga.index(c) for c in common], [gb.index(c) for c in common]
        iu = np.triu_indices(len(common), 1)
        rows.append(dict(a=a, b=b_, categories=len(common), rho=stats.spearmanr(Da[np.ix_(ia, ia)][iu], Db[np.ix_(ib, ib)][iu]).statistic))
    pd.DataFrame(rows).round(4).to_csv(RES / "rdm_slice_agreement.csv", index=False)
    print("\n== 4. RDM vs real-world size difference\n", Rr.round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


# ---------------------------------------------------------------- claims (precise numbers for the abstract)
def _load_all():
    R = ratings(); R["animate"] = R.domain == "animal"
    R["group"] = pd.qcut(R["size"], 3, labels=["small", "medium", "big"])
    bx = pd.read_pickle(PRIV / "bv_boxes.pkl"); bx["la"] = np.log10(bx.area); bx["ld"] = np.log10(bx.d)
    with open(PRIV / "dino_sums.pkl", "rb") as f:
        Z = pickle.load(f)
    keys = list(Z["S"]); K = pd.DataFrame(keys, columns=["unit", "cat"] + KEYS)
    K["n"] = [Z["N"][k] for k in keys]; SV = np.stack([Z["S"][k] for k in keys])
    return R, bx, K, SV


def _mats(R, bx, K, SV, kmask, bmask, cats, min_n=20):
    """RDM and difference matrices (real-world size, visual size, distance, animacy, different domain) for one slice."""
    k = K[kmask]; sums = pd.DataFrame(SV[kmask]).groupby(k.cat.to_numpy()).sum(); n = k.groupby("cat").n.sum()
    good = [c for c in cats if c in n.index and n[c] >= min_n]
    D = rdm(sums.loc[good].to_numpy() / n[good].to_numpy()[:, None])
    b = bx[bmask & bx.cat.isin(good)]
    la = b.groupby("cat").la.median().reindex(good).to_numpy(); ld = b.groupby("cat").ld.median().reindex(good).to_numpy()
    sz = R.loc[good, "size"].to_numpy(); an = R.loc[good, "animate"].to_numpy().astype(float); dm = R.loc[good, "domain"].to_numpy()
    dif = lambda v: np.abs(v[:, None] - v[None, :])
    return good, dict(D=D, SZ=dif(sz), LA=dif(la), LD=dif(ld), AN=dif(an), DM=(dm[:, None] != dm[None, :]).astype(float), dom=dm)


def _rho(M, ix, full=True):
    cov = (M["LA"], M["LD"], M["AN"], M["DM"]) if full else ()
    return pairs_rho(M["D"], M["SZ"], ix, cov)


def _within_domain(M, ix):
    a, c = np.triu_indices(len(ix), 1); a, c = ix[a], ix[c]; dm = M["dom"]
    ok = (a != c) & (dm[a] == dm[c]) & (dm[a] != "other")
    y, x = stats.rankdata(M["D"][a, c][ok]), stats.rankdata(M["SZ"][a, c][ok])
    Zm = np.column_stack([np.ones(ok.sum()), stats.rankdata(M["LA"][a, c][ok]), stats.rankdata(M["LD"][a, c][ok])])
    y = y - Zm @ np.linalg.lstsq(Zm, y, rcond=None)[0]; x = x - Zm @ np.linalg.lstsq(Zm, x, rcond=None)[0]
    return np.corrcoef(x, y)[0, 1]


def claims():
    import statsmodels.formula.api as smf
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    R, bx, K, SV = _load_all(); cats = sorted(R.index)
    real = bx[bx.real].merge(R[["group"]], left_on="cat", right_index=True)
    out = []

    # A. size groups, child level (real objects): paired ratios / differences over children, bootstrap CI
    u = real.groupby(["unit", "group"], observed=True).agg(d=("d", "median"), a=("area", "median"),
                                                          n05=("d", lambda s: (s < .5).mean())).unstack()
    nr = real[real.d < .5].groupby(["unit", "group"], observed=True).agg(a=("area", "median"), n=("area", "size")).unstack()
    nr = nr["a"].where(nr["n"] >= 20)
    def pair(x, y, ratio=True):
        ok = x.notna() & y.notna(); x, y = x[ok].to_numpy(), y[ok].to_numpy()
        f = (lambda i: x[i].mean() / y[i].mean()) if ratio else (lambda i: x[i].mean() - y[i].mean())
        bs = np.array([f(rng.integers(0, len(x), len(x))) for _ in range(10000)])
        return f(np.arange(len(x))), *np.percentile(bs, [2.5, 97.5]), len(x)
    for nm, (x, y, rt) in {"distance big/small": (u.d.big, u.d.small, True), "distance medium/small": (u.d.medium, u.d.small, True),
                           "distance big/medium": (u.d.big, u.d.medium, True), "area big/small": (u.a.big, u.a.small, True),
                           "area medium/small": (u.a.medium, u.a.small, True), "area big/medium": (u.a.big, u.a.medium, True),
                           "within 0.5 m small - big": (u.n05.small, u.n05.big, False),
                           "area when within 0.5 m big/small": (nr.big, nr.small, True)}.items():
        e, lo, hi, n = pair(x, y, rt); out.append(dict(claim=nm, est=e, lo=lo, hi=hi, n=n, unit="children"))
    for g in ("small", "medium", "big"):
        for col, lab in (("d", "distance m"), ("a", "area share"), ("n05", "share within 0.5 m")):
            v = u[col][g].dropna(); out.append(dict(claim=f"{lab}, {g}", est=v.mean(), lo=v.mean() - 1.96 * v.sem(), hi=v.mean() + 1.96 * v.sem(), n=len(v), unit="children (mean, 95% CI)"))
        v = nr[g].dropna(); out.append(dict(claim=f"area share when within 0.5 m, {g}", est=v.mean(), lo=v.mean() - 1.96 * v.sem(), hi=v.mean() + 1.96 * v.sem(), n=len(v), unit="children (mean, 95% CI)"))

    # B. depiction: vehicles and animals, per category
    g = bx.groupby("cat"); C = pd.DataFrame(dict(boxes=g.size(), depicted=1 - g.real.mean(), dist_m=g.d.median(), area_pct=100 * g.area.median())).join(R[["size", "group", "domain"]])
    C.loc[C.domain.isin(["vehicle", "animal"])].sort_values(["domain", "depicted"]).round(4).to_csv(RES / "depicted_vehicles_animals.csv")
    for dmn in ("vehicle", "animal"):
        q = C[C.domain == dmn]; b = bx[bx.cat.isin(q.index)]
        out.append(dict(claim=f"{dmn}: pooled share depicted", est=1 - b.real.mean(), lo=q.depicted.min(), hi=q.depicted.max(), n=len(q), unit="boxes (lo/hi = category min/max)"))
        out.append(dict(claim=f"{dmn}: distance m / area % (all formats, pooled median)", est=b.d.median(), lo=100 * b.area.median(), hi=np.nan, n=len(b), unit="boxes"))
    for grp in ("small", "big"):
        b = bx[bx.cat.map(R.group) == grp]
        out.append(dict(claim=f"{grp} tertile: distance m / area % (all formats, pooled median)", est=b.d.median(), lo=100 * b.area.median(), hi=np.nan, n=len(b), unit="boxes"))

    # C. RDMs: full controls (visual size, distance, animacy, domain); within-domain pairs; slice differences
    T = np.ones(len(K), bool); Tb = np.ones(len(bx), bool)
    SL = {"all": (T, Tb), "real": (K.real.to_numpy(), bx.real.to_numpy()),
          "near half": (K.near.to_numpy(), bx.near.to_numpy()), "far half": (~K.near.to_numpy(), ~bx.near.to_numpy()),
          "large on screen": (K.large.to_numpy(), bx.large.to_numpy()), "small on screen": (~K.large.to_numpy(), ~bx.large.to_numpy()),
          "younger": (~K.older.to_numpy(), ~bx.older.to_numpy()), "older": (K.older.to_numpy(), bx.older.to_numpy())}
    MS = {nm: _mats(R, bx, K, SV, km, bm, cats) for nm, (km, bm) in SL.items()}
    draws = [rng.integers(0, len(cats), len(cats)) for _ in range(N_BOOT)]
    rows = []
    for nm, (good, M) in MS.items():
        ix = np.arange(len(good))
        if len(good) == len(cats):
            bs = [_rho(M, d) for d in draws]; bw = [_within_domain(M, d) for d in draws]; b0 = [_rho(M, d, False) for d in draws]
        else:
            dd = [rng.integers(0, len(good), len(good)) for _ in range(N_BOOT)]
            bs = [_rho(M, d) for d in dd]; bw = [_within_domain(M, d) for d in dd]; b0 = [_rho(M, d, False) for d in dd]
        rows.append(dict(slice=nm, categories=len(good), rho_size=_rho(M, ix, False), lo0=np.percentile(b0, 2.5), hi0=np.percentile(b0, 97.5),
                         rho_partial_all=_rho(M, ix), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         rho_within_domain=_within_domain(M, ix), lo_w=np.nanpercentile(bw, 2.5), hi_w=np.nanpercentile(bw, 97.5)))
    for a, b_ in (("far half", "near half"), ("small on screen", "large on screen"), ("older", "younger")):
        Ma, Mb = MS[a][1], MS[b_][1]; dif = np.array([_rho(Ma, d) - _rho(Mb, d) for d in draws])
        rows.append(dict(slice=f"{a} - {b_}", categories=len(cats), rho_partial_all=_rho(Ma, np.arange(len(cats))) - _rho(Mb, np.arange(len(cats))),
                         lo=np.percentile(dif, 2.5), hi=np.percentile(dif, 97.5)))
    RC = pd.DataFrame(rows); RC.round(4).to_csv(RES / "rdm_size_controls.csv", index=False)

    # D. each child separately (all formats; categories with >= 20 boxes for the child)
    rows = []
    for unit in sorted(K.unit.unique()):
        good, M = _mats(R, bx, K, SV, (K.unit == unit).to_numpy(), (bx.unit == unit).to_numpy(), cats)
        if len(good) < 30:
            continue
        ix = np.arange(len(good))
        rows.append(dict(unit=unit, categories=len(good), rho=_rho(M, ix, False), rho_partial=_rho(M, ix)))
    PC = pd.DataFrame(rows)
    for col in ("rho", "rho_partial"):
        v = PC[col]; t = stats.ttest_1samp(v, 0)
        out.append(dict(claim=f"per child {col}: mean (95% CI); n positive = {int((v > 0).sum())}", est=v.mean(), lo=v.mean() - 1.96 * v.sem(),
                        hi=v.mean() + 1.96 * v.sem(), n=len(v), unit=f"children; t={t.statistic:.2f}, p={t.pvalue:.2g}; categories {PC.categories.min()}-{PC.categories.max()}"))

    # E. development: age slopes with 95% CI (real objects), and age range of the halves
    real["month"] = np.floor(real.age_months)
    v = real.groupby(["unit", "month", "group"], observed=True).agg(ld=("ld", "median"), la=("la", "median"), n=("ld", "size")).reset_index()
    v = v[v.n >= 20]; v["age_c"] = v.month - v.groupby("unit").month.transform("mean"); v["age_m"] = v.groupby("unit").month.transform("mean") - v.month.mean()
    for y in ("ld", "la"):
        for grp in ("small", "medium", "big"):
            q = v[v.group == grp]; f = smf.mixedlm(f"{y} ~ age_c + age_m", q, groups=q.unit).fit(reml=True)
            lo_, hi_ = f.conf_int().loc["age_c"]; pc = lambda c: 100 * (10 ** (12 * c) - 1)
            out.append(dict(claim=f"age: {'distance' if y == 'ld' else 'visual size'}, {grp}, % per year", est=pc(f.params.age_c), lo=pc(lo_), hi=pc(hi_),
                            n=q.unit.nunique(), unit=f"children; p={f.pvalues.age_c:.2g}"))
    med = bx.age_months.median()
    out.append(dict(claim="age split (months): younger range / older range", est=bx.age_months.min(), lo=med, hi=bx.age_months.max(), n=bx.unit.nunique(), unit="months: min / median / max"))
    out.append(dict(claim="frames with main-set objects / hours at 0.2 Hz", est=len(bx[["video_id", "frame_number"]].drop_duplicates()),
                    lo=len(bx[["video_id", "frame_number"]].drop_duplicates()) * 5 / 3600, hi=np.nan, n=len(bx), unit="frames; boxes"))
    O = pd.DataFrame(out); O.round(4).to_csv(RES / "claims.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(O.round(3).to_string(index=False)); print("\n", RC.round(3).to_string(index=False))
    print(C.loc[C.domain.isin(["vehicle", "animal"])].sort_values(["domain", "depicted"]).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["prep", "analyze", "claims"])
    a = ap.parse_args()
    {"prep": prep, "analyze": analyze, "claims": claims}[a.stage]()
