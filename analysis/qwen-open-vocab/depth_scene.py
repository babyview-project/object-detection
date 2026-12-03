#!/usr/bin/env python3
"""Depth for the clutter and scene-statistics claims (2026-12-02). Uses the full Depth Pro 2 run (every 0.2 Hz frame;
depth_analysis.load(..., "all", coords=True)): object depth = median depth in the central half of the box, rescaled to
each camera's focal length (BabyView 430 px; VEDB 4 mm 1159 px / 3.6 mm 1043 px), body parts excluded.
Units: child (BabyView) / session (VEDB, adults); unit means, bootstrap over units (10,000) for CIs.

1 Box size = distance x physical size x field of view. With f the focal length (px), d the depth (m), s_w, s_h the
  physical extent (m) and W x H the frame (px): w_px = f s_w / d, so the box's share of the frame is
      log area = log(s_w s_h) - 2 log d + [2 log f - log(W H)]
  exactly. The BabyView - VEDB difference in mean log area splits into a physical-size, a distance and a camera
  (field of view) term. Real main-set objects in indoor frames; all of them, and the same category in both datasets
  (categories weighted equally). Physical size of truncated boxes is the visible part only; sanity table of
  physical size (untruncated, central boxes) per category.
2 Near space, per frame (indoor frames, all non-body-part objects): objects nearer than 0.5 m and 1 m and their share,
  nearest object, scene depth (median depth of the whole frame), figure-ground gap log(scene / nearest object), depth
  spread log(p75 / p25) of object depths (frames with >= 4 objects). BabyView vs VEDB; within-child age (child x
  age-month medians, mixed model with random intercept).
3 Image clutter and scene depth: clutter sample (clutter_measures.py; 14,087 frames) joined to scene depth and nearest
  object depth. Frame-level mixed models (random intercept per unit): log measure ~ VEDB [+ log scene depth
  [+ log nearest object depth]]; the BabyView - VEDB difference as %, with and without the depth controls. As
  measured, and with VEDB degraded to BabyView's blur (clutter_sharpness.py); all frames and indoor frames.
4 Occlusion and truncation. Object A counts as occluded when another detected object B overlaps between 10% and 90%
  of A's box and B is nearer (d_B < 0.85 d_A). Boxes mostly (>= 90%) inside a nearer box are not counted: a box that
  is nearer and covers A entirely is a support or background surface (a table under a cup), since A would otherwise
  be invisible. Sensitivity: overlap >= 25%, d_B < 0.7 d_A. Hands and other body parts are not in the box set, so
  occlusion by the child's / adult's own hands is not counted. Truncation (box within 1% of a frame edge) against
  depth: truncated share by depth bin, and within category, log depth truncated minus untruncated.
Outputs: results/depth/scene_*.csv (aggregates); out/private/depth/scene_frames_dp2.csv.gz (per frame, private)
  python depth_scene.py [--model dp2]
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import clutter_measures as C
import depth_analysis as DA

warnings.filterwarnings("ignore")
RES = DA.RES
K = ["dataset", "video_id", "frame_number"]
EDGE = 0.01
rng = np.random.default_rng(0)


def boot_units(u, col, kind="diff", n=10000):
    """u: one row per unit (dataset, col). BabyView vs VEDB on unit means; CI over units."""
    xb, xv = u[u.dataset == "bv"][col].dropna().values, u[u.dataset == "vedb"][col].dropna().values
    ib, iv = rng.integers(0, len(xb), (n, len(xb))), rng.integers(0, len(xv), (n, len(xv)))
    mb, mv = xb[ib].mean(1), xv[iv].mean(1)
    bs = mb / mv if kind == "ratio" else mb - mv
    est = xb.mean() / xv.mean() if kind == "ratio" else xb.mean() - xv.mean()
    null = 1 if kind == "ratio" else 0
    return dict(bv=xb.mean(), bv_se=xb.std(ddof=1) / np.sqrt(len(xb)), vedb=xv.mean(), vedb_se=xv.std(ddof=1) / np.sqrt(len(xv)),
                **{kind: est, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                   "p": max(2 * min((bs <= null).mean(), (bs >= null).mean()), 1e-4)}, n_bv=len(xb), n_vedb=len(xv))


def size_decomposition(bx):
    b = bx[bx.real & bx.main & bx.indoor].copy()
    b["w"], b["h"] = (b.xmax - b.xmin).clip(lower=1), (b.ymax - b.ymin).clip(lower=1)
    b["log_area"] = np.log(b.w * b.h / (b.width * b.height))
    b["log_size"] = np.log((b.w * b.d / b.f_phys) * (b.h * b.d / b.f_phys))      # m^2
    b["neg2_log_d"] = -2 * np.log(b.d)
    b["camera"] = 2 * np.log(b.f_phys) - np.log(b.width * b.height)
    b["trunc"] = (b.xmin <= EDGE * b.width) | (b.ymin <= EDGE * b.height) | (b.xmax >= (1 - EDGE) * b.width) | (b.ymax >= (1 - EDGE) * b.height)
    terms = ["log_area", "log_size", "neg2_log_d", "camera"]
    assert np.allclose(b.log_area, b.log_size + b.neg2_log_d + b.camera)
    # physical size does not depend on the assumed focal length (d scales with f, s = w d / f); only the split between
    # the distance and camera terms does. Sensitivity: the model's own focal estimate (original pixel grid).
    fm = b.focal_px * b.f_phys / b.f_fixed
    bm = b.assign(neg2_log_d=-2 * np.log(b.d_model), camera=2 * np.log(fm) - np.log(b.width * b.height))
    assert np.allclose(bm.log_area, bm.log_size + bm.neg2_log_d + bm.camera, atol=1e-6)
    rows = []
    for nm, sel in (("all real main-set objects, indoor", b), ("untruncated only", b[~b.trunc]),
                    ("all real main-set objects, indoor; model's own focal", bm)):
        u = sel.groupby(["dataset", "unit"])[terms].mean().reset_index()
        for t in terms:
            rows.append(dict(objects=nm, weighting="unit means", term=t, **boot_units(u, t)))
        c = sel.groupby(["cat", "dataset"])[terms].agg("mean").unstack()
        nn = sel.groupby(["cat", "dataset"]).size().unstack()
        c = c[(nn.get("bv", 0) >= 20) & (nn.get("vedb", 0) >= 20)]
        for t in terms:
            dd = (c[t]["bv"] - c[t]["vedb"]).values
            bs = np.array([rng.choice(dd, len(dd)).mean() for _ in range(10000)])
            rows.append(dict(objects=nm, weighting=f"same category ({len(dd)} categories, equal weight)", term=t,
                             bv=c[t]["bv"].mean(), vedb=c[t]["vedb"].mean(), diff=dd.mean(), lo=np.percentile(bs, 2.5),
                             hi=np.percentile(bs, 97.5), p=max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1e-4)))
    D = pd.DataFrame(rows)
    tot = D[D.term == "log_area"].set_index(["objects", "weighting"])["diff"]
    D["share_of_area_diff"] = D["diff"] / D.set_index(["objects", "weighting"]).index.map(tot)
    D["factor"] = np.exp(D["diff"])
    D.to_csv(RES / "scene_size_decomposition.csv", index=False)
    print("\n== 1 box size: log area = log physical size - 2 log depth + camera (field of view); BabyView - VEDB",
          "\n", D[["objects", "weighting", "term", "bv", "vedb", "diff", "lo", "hi", "factor", "share_of_area_diff"]].round(3).to_string(index=False))
    s = b[~b.trunc & b.central].assign(size_cm=100 * np.sqrt(np.exp(b.log_size)), max_cm=100 * np.maximum(b.w, b.h) * b.d / b.f_phys)
    P = s.groupby(["cat", "dataset"]).agg(n=("d", "size"), median_size_cm=("size_cm", "median"), median_max_side_cm=("max_cm", "median"),
                                          median_depth_m=("d", "median")).unstack()
    P = P[(P["n"]["bv"] >= 50) & (P["n"]["vedb"] >= 50)]
    P.columns = [f"{a}_{b_}" for a, b_ in P.columns]
    P["size_ratio"] = P.median_size_cm_bv / P.median_size_cm_vedb
    P = P.sort_values("n_bv", ascending=False); P.to_csv(RES / "scene_physical_size_by_category.csv")
    print(f"\n   physical size (untruncated central boxes, >= 50 per dataset): {len(P)} categories; BabyView/VEDB size ratio "
          f"median {P.size_ratio.median():.2f} (IQR {P.size_ratio.quantile(.25):.2f}-{P.size_ratio.quantile(.75):.2f})")
    print(P[["n_bv", "n_vedb", "median_max_side_cm_bv", "median_max_side_cm_vedb", "median_depth_m_bv", "median_depth_m_vedb", "size_ratio"]].head(25).round(2).to_string())


def frame_table(fr, bx):
    b = bx[K + ["d", "real"]].assign(n05=(bx.d < .5).astype(int), n1=(bx.d < 1).astype(int),
                                      rn1=((bx.d < 1) & bx.real).astype(int), real_i=bx.real.astype(int))
    g = b.groupby(K, sort=False)
    F = g.agg(n_obj=("d", "size"), n_real=("real_i", "sum"), near05=("n05", "sum"), near1=("n1", "sum"), near1_real=("rn1", "sum"),
              nearest=("d", "min")).reset_index()
    q = g.d.quantile([.25, .75]).unstack().reset_index(drop=True)
    F["p25"], F["p75"] = q[.25].values, q[.75].values
    F = F.merge(fr[K + ["unit", "age_months", "scene_d", "indoor", "lens"]], on=K)
    F["share_near1"] = F.near1 / F.n_obj
    F["any_near05"] = (F.near05 > 0).astype(int)
    # a few blank frames have median depth 0, and sky is at infinite depth (Depth Pro returns inf): treat 0 as missing and
    # cap at 100 m, so frames whose median pixel is sky count as far rather than drop out
    F["scene_d"] = F.scene_d.where(F.scene_d > 0).clip(upper=100)
    F["fg_gap"] = np.log(F.scene_d / F.nearest)
    F["spread"] = np.where(F.n_obj >= 4, np.log(F.p75 / F.p25), np.nan)
    return F


def near_space(F):
    G = F[F.indoor & F.lens.notna()]
    meas = {"near05": "objects < 0.5 m", "near1": "objects < 1 m", "near1_real": "real objects < 1 m", "share_near1": "share of objects < 1 m",
            "any_near05": "frames with an object < 0.5 m", "nearest": "nearest object (m)", "scene_d": "scene depth (m; frame median)",
            "fg_gap": "figure-ground gap, log(scene / nearest)", "spread": "depth spread, log(p75 / p25), >= 4 objects", "n_obj": "objects per frame"}
    u = G.groupby(["dataset", "unit"])[list(meas)].mean().reset_index()
    for c in ("nearest", "scene_d"):                                  # medians for skewed distances
        u[c] = G.groupby(["dataset", "unit"])[c].median().values
    rows = []
    for c, lab in meas.items():
        kind = "ratio" if c in ("nearest", "scene_d", "near05", "near1", "near1_real", "n_obj") else "diff"
        rows.append(dict(measure=c, label=lab, **boot_units(u, c, kind)))
    S = pd.DataFrame(rows); S.to_csv(RES / "scene_near_space.csv", index=False)
    print(f"\n== 2 near space (indoor frames: BabyView {G[G.dataset == 'bv'].shape[0]:,}, VEDB {G[G.dataset == 'vedb'].shape[0]:,})\n",
          S.round(3).to_string(index=False))
    b = G[G.dataset == "bv"].assign(m=lambda x: x.age_months.round())
    a = b.groupby(["unit", "m"]).agg(age=("age_months", "mean"), n=("n_obj", "size"), nearest=("nearest", "median"), scene_d=("scene_d", "median"),
                                     near1=("near1", "mean"), share_near1=("share_near1", "mean"), fg_gap=("fg_gap", "mean"),
                                     n_obj=("n_obj", "mean")).reset_index()
    a = a[a.n >= 20]
    a["ay"] = a.age / 12; a["cm"] = a.groupby("unit").ay.transform("mean"); a["wc"] = a.ay - a.cm
    rows = []
    for c, logit in (("nearest", True), ("scene_d", True), ("near1", False), ("share_near1", False), ("fg_gap", False), ("n_obj", False)):
        y = np.log(a[c]) if logit else a[c]
        r = smf.mixedlm("y ~ wc + cm", a.assign(y=y), groups=a.unit).fit()
        eff = 100 * (np.exp(r.params["wc"]) - 1) if logit else r.params["wc"]
        rows.append(dict(measure=c, per_year=eff, unit="% per year" if logit else "per year", se=r.bse["wc"], p=r.pvalues["wc"],
                         child_months=len(a), children=a.unit.nunique(), bv_mean=a[c].mean()))
    A = pd.DataFrame(rows); A.to_csv(RES / "scene_near_space_age.csv", index=False)
    print("\n   within-child age (child x age-month, >= 20 indoor frames)\n", A.round(4).to_string(index=False))


def clutter_vs_depth(F):
    Cl = pd.read_csv(C.OUT / "frame_clutter.csv.gz", dtype={"video_id": str, "unit": str})
    Dg = pd.read_csv(C.OUT / "frame_sharpness.csv.gz", dtype={"video_id": str, "unit": str})
    meas = ["edge_density", "n_segments", "fc", "fc_contrast"]
    Cl = Cl.merge(F[K + ["scene_d", "nearest", "indoor"]], on=K)
    deg = Cl[Cl.dataset == "bv"].copy()
    v = Cl[Cl.dataset == "vedb"].drop(columns=meas).merge(Dg[["video_id", "frame_number"] + meas], on=["video_id", "frame_number"])
    deg = pd.concat([deg, v], ignore_index=True)
    rows = []
    for vers, X in (("as measured", Cl), ("VEDB degraded to BabyView blur", deg)):
        for scope, Y in (("all frames", X), ("indoor frames", X[X.indoor])):
            Y = Y.assign(vedb=(Y.dataset == "vedb").astype(int), lsd=np.log(Y.scene_d), lnd=np.log(Y.nearest))
            for m in meas:
                Z = Y[(Y[m] > 0) & np.isfinite(Y.lsd) & np.isfinite(Y.lnd)].assign(y=lambda z: np.log(z[m]))
                for ctrl, f in (("none", "y ~ vedb"), ("scene depth", "y ~ vedb + lsd"), ("scene + nearest object depth", "y ~ vedb + lsd + lnd")):
                    r = smf.mixedlm(f, Z, groups=Z.unit).fit()
                    b, se = -r.params["vedb"], r.bse["vedb"]          # BabyView relative to VEDB
                    rows.append(dict(version=vers, frames=scope, measure=m, control=ctrl, bv_vs_vedb_pct=100 * (np.exp(b) - 1),
                                     lo=100 * (np.exp(b - 1.96 * se) - 1), hi=100 * (np.exp(b + 1.96 * se) - 1), p=r.pvalues["vedb"],
                                     slope_log_scene_depth=r.params.get("lsd", np.nan), n=len(Z)))
    R = pd.DataFrame(rows); R.to_csv(RES / "scene_clutter_vs_depth.csv", index=False)
    print(f"\n== 3 image clutter vs depth (clutter sample joined: {len(Cl):,} frames); BabyView vs VEDB, %\n",
          R.round(3).to_string(index=False))
    rho = Cl.groupby("dataset")[meas + ["scene_d", "nearest"]].corr(method="spearman")[["scene_d", "nearest"]].round(2)
    print("\n   Spearman with scene depth / nearest object depth\n", rho.to_string())


def occlusion(bx, overlap=0.10, ratio=0.85):
    b = bx[bx.indoor & bx.lens.notna()][K + ["unit", "cat", "real", "main", "d", "xmin", "ymin", "xmax", "ymax"]].copy()
    b["fid"] = b.groupby(K, sort=False).ngroup(); b["bid"] = np.arange(len(b))
    b["area"] = ((b.xmax - b.xmin) * (b.ymax - b.ymin)).clip(lower=1)
    occ = np.zeros(len(b), bool)
    cols = ["fid", "bid", "d", "xmin", "ymin", "xmax", "ymax", "area"]
    for lo in range(0, b.fid.max() + 1, 40000):
        A = b[(b.fid >= lo) & (b.fid < lo + 40000)][cols]
        P = A.merge(A, on="fid", suffixes=("", "_o"))
        P = P[P.bid != P.bid_o]
        iw = (np.minimum(P.xmax, P.xmax_o) - np.maximum(P.xmin, P.xmin_o)).clip(lower=0)
        ih = (np.minimum(P.ymax, P.ymax_o) - np.maximum(P.ymin, P.ymin_o)).clip(lower=0)
        fr_ = iw * ih / P.area
        hit = (fr_ >= overlap) & (fr_ < 0.9) & (P.d_o < ratio * P.d)
        occ[P.bid[hit].unique()] = True
    b["occ"] = occ
    return b


def occlusion_truncation(bx):
    rows = []
    for ov, ra in ((0.10, 0.85), (0.25, 0.70)):
        t0 = time.time(); b = occlusion(bx, ov, ra)
        for nm, sel in (("all objects", b), ("real main-set objects", b[b.real & b.main])):
            u = sel.groupby(["dataset", "unit"]).occ.mean().reset_index()
            rows.append(dict(rule=f"overlap {ov:.0%}-90%, nearer by > {1 - ra:.0%}", objects=nm, **boot_units(u, "occ")))
        print(f"   occlusion rule {ov}/{ra}: {time.time() - t0:.0f}s", flush=True)
    O = pd.DataFrame(rows); O.to_csv(RES / "scene_occlusion.csv", index=False)
    print("\n== 4 occlusion: share of objects partly covered by a nearer detected object (indoor frames)\n", O.round(3).to_string(index=False))

    b = bx[bx.indoor & bx.lens.notna() & bx.real & bx.main].copy()
    b["trunc"] = (b.xmin <= EDGE * b.width) | (b.ymin <= EDGE * b.height) | (b.xmax >= (1 - EDGE) * b.width) | (b.ymax >= (1 - EDGE) * b.height)
    b["dbin"] = pd.cut(b.d, [0, .5, 1, 2, 4, np.inf], labels=["<0.5", "0.5-1", "1-2", "2-4", ">4 m"], right=False)
    T = b.groupby(["dataset", "dbin"], observed=True).agg(boxes=("trunc", "size"), truncated_share=("trunc", "mean")).reset_index()
    T["share_of_boxes"] = T.boxes / T.groupby("dataset").boxes.transform("sum")
    rows = []
    for ds, g in b.groupby("dataset"):
        m = g.groupby(["cat", "trunc"]).d.apply(lambda x: np.log(x).median()).unstack().dropna()
        n = g.groupby(["cat", "trunc"]).size().unstack().reindex(m.index)
        m = m[(n[True] >= 20) & (n[False] >= 20)]
        dd = (m[True] - m[False]).values
        bs = np.array([rng.choice(dd, len(dd)).mean() for _ in range(10000)])
        rows.append(dict(dataset=ds, categories=len(dd), truncated_vs_untruncated_depth_ratio=np.exp(dd.mean()),
                         lo=np.exp(np.percentile(bs, 2.5)), hi=np.exp(np.percentile(bs, 97.5)), cats_truncated_nearer=(dd < 0).mean()))
    W = pd.DataFrame(rows)
    T.to_csv(RES / "scene_truncation_by_depth.csv", index=False); W.to_csv(RES / "scene_truncation_depth_within_category.csv", index=False)
    print("\n   truncation by depth bin (real main-set objects, indoor)\n", T.round(3).to_string(index=False),
          "\n   within category: depth of truncated / untruncated boxes\n", W.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="dp2"); ap.add_argument("--parts", default="", help="test: comma-separated part indices, e.g. 0,18")
    a = ap.parse_args()
    t0 = time.time()
    fr, bx, _ = DA.load(a.model, "all", coords=True, parts={int(x) for x in a.parts.split(",") if x})
    fr = fr[fr.lens.notna()]; bx = bx[bx.lens.notna()]
    print(f"loaded {len(fr):,} frames, {len(bx):,} boxes in {time.time() - t0:.0f}s; VEDB lenses:",
          fr[fr.dataset == "vedb"].groupby("lens").unit.nunique().to_dict(), flush=True)
    size_decomposition(bx)
    F = frame_table(fr, bx); F.to_csv(DA.D_IN / f"scene_frames_{a.model}.csv.gz", index=False)
    near_space(F)
    clutter_vs_depth(F)
    occlusion_truncation(bx)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
