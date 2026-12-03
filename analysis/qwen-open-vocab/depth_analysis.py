#!/usr/bin/env python3
"""How far away are the objects children see? Metric depth per detected object (2026-12-01).

Input: depth/depth_run.py shards (Depth Pro 2 H+ by default; --model dp1 for Depth Pro), clutter-sample frames
(0.2 Hz; up to 200 per child, 10 per VEDB session), Qwen boxes without body parts.
Object depth = median depth in the central half of the box (less background than the whole box).
Camera scale: depth is proportional to the focal length used, so each frame's depth is rescaled from the model's own
focal estimate to a fixed focal length per camera:
  BabyView  GoPro Hero Bones, 70 x 118 deg at 1920 x 1080, frames rotated to 512 x 910. Wide-angle (not pinhole):
            equidistant (fisheye) focal = (half side) / (half FOV, rad) = 419 px (short side) and 442 px (long side);
            used: F_BV = 430 px. Pinhole on the short side (366 px) and the model's own estimate as sensitivity.
            The spec applies to every BabyView recording (same camera and setting throughout).
  VEDB      FLIR Chameleon3, 2048 x 1536, 3.45 um pixels (1/1.8"), two lenses (VEDB paper, arXiv 2404.18934): 4 mm
            (551 sessions, 101 deg) -> 1159 px; 3.6 mm fisheye (166 sessions, 125 deg) -> 1043 px. Lens per session from
            vignetting (corner / center brightness, bimodal; out/private/depth/vedb_vignetting.csv, 2-component mixture).
  Sensitivity: the model's own focal estimate per frame for both datasets.
Analyses:
  0 Main comparison: real objects (Qwen format "real") of the main set, in frames without real outdoor objects
    (car, building, tree, sky, road, ...; VEDB has outdoor sessions, BabyView is mostly at home); and the same
    category in both datasets (real objects, >= 20 boxes in each).
  1 BabyView vs VEDB: per unit (child / session), median object depth; mean over units; bootstrap CI (10,000) of the
    difference and ratio. All objects, the main set (150) only, and boxes centered in the middle of the frame (less lens
    distortion).
  2 Same category, both datasets (>= 20 boxes in each): median depth ratio per category; share of categories nearer.
  3 Age (BabyView): mixed model, log depth (per unit-frame median) ~ within-child age + child-mean age, random intercept.
  4 Validation without ground truth: within category, log box area ~ log depth should have slope near -2
    (projected area falls with the square of distance).
Full run: --frames all (out/private/depth/dp2_all_v1024; outputs suffixed _all).
Outputs: results/depth/depth_summary.csv, depth_by_category.csv, depth_age.csv, depth_validation.csv
"""
import argparse
import glob
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import clutter_measures as C

warnings.filterwarnings("ignore")
D_IN = C.HERE / "out" / "private" / "depth"
RES = C.HERE / "results" / "depth"
F_BV, F_BV_PINHOLE = 430.0, 256 / np.tan(np.radians(35))
F_VEDB = {"4mm": 4 / 3.45e-3, "3.6mm": 3.6 / 3.45e-3}
OUTDOOR = {"car", "building", "tree", "sky", "cloud", "sun", "road", "street", "grass", "bus", "truck", "street sign",
           "traffic light", "sidewalk"}
MAIN = {l.strip() for l in open(C.HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()}


def load(model, frames="sample", coords=False, parts=()):
    """frames='sample': flat shard files of the clutter sample; 'all': the full 0.2 Hz run (chunked parts, VEDB downscaled
    to 1024 px, so the physical focal length is multiplied by `scale` to match the model's focal estimate).
    coords=True adds the original-pixel box coordinates (xmin..xmax) from {frames}_boxes.csv.gz (same box order per frame)."""
    if frames == "sample":
        ff, bf = (sorted(glob.glob(str(D_IN / f"{model}_{t}_shard*of*.csv.gz"))) for t in ("frames", "boxes"))
    else:
        sub = D_IN / f"{model}_all_v1024"
        ff, bf = (sorted(f for f in glob.glob(str(sub / f"{t}_shard*of*_part*.csv.gz"))
                         if not parts or int(f.rsplit("_part", 1)[1].split(".")[0]) in parts) for t in ("frames", "boxes"))
    fr = pd.concat([pd.read_csv(f, dtype={"video_id": str, "unit": str}) for f in ff], ignore_index=True)
    bx = pd.concat([pd.read_csv(f, dtype={"video_id": str}) for f in bf], ignore_index=True)
    if "scale" not in fr:
        fr["scale"] = 1.0
    lens = pd.read_csv(D_IN / "vedb_vignetting.csv", index_col=0).lens_guess
    lens.index = lens.index.astype(str); fr["unit"] = fr.unit.astype(str)
    f_vedb = fr.unit.map(lens).map(F_VEDB)
    fr["f_phys"] = np.where(fr.dataset == "bv", F_BV, f_vedb)                 # original pixel grid
    fr["f_fixed"] = fr.f_phys * fr.scale                                       # model's pixel grid
    fr["f_pinhole"] = np.where(fr.dataset == "bv", F_BV_PINHOLE, f_vedb) * fr.scale
    fr["lens"] = np.where(fr.dataset == "bv", "bv", fr.unit.map(lens))
    fr["scene_d"] = fr.frame_median_m * fr.f_fixed / fr.focal_px
    k = ["dataset", "video_id", "frame_number"]
    if coords:
        src = pd.read_csv(D_IN / f"{frames}_boxes.csv.gz", usecols=k + ["label", "xmin", "ymin", "xmax", "ymax"], dtype={"video_id": str})
        src["_j"] = src.groupby(k, sort=False).cumcount(); bx["_j"] = bx.groupby(k, sort=False).cumcount()
        bx = bx.merge(src.rename(columns={"label": "_lab"}), on=k + ["_j"], how="left")
        ok = (bx._lab.astype(str) == bx.label.astype(str)).mean()
        assert ok > .999, f"box alignment failed ({ok:.4f})"
        bx = bx.drop(columns=["_j", "_lab"]); del src
    bx = bx.merge(fr[k + ["focal_px", "f_phys", "f_fixed", "f_pinhole", "lens", "unit", "age_months", "width", "height"]], on=k)
    bx["d_model"] = bx.depth_center_m
    bx["d"] = bx.depth_center_m * bx.f_fixed / bx.focal_px
    bx["d_pinhole"] = bx.depth_center_m * bx.f_pinhole / bx.focal_px
    bx["central"] = bx.cx.between(.25, .75) & bx.cy.between(.25, .75)
    bx["main"] = bx.cat.isin(MAIN)
    bx["real"] = bx.format.astype(str) == "real"
    of = bx[bx.cat.isin(OUTDOOR) & bx.real][k].drop_duplicates().assign(_o=1)
    bx = bx.merge(of, how="left", on=k); bx["indoor"] = bx._o.isna(); bx = bx.drop(columns="_o")
    fr = fr.merge(of, how="left", on=k); fr["indoor"] = fr._o.isna(); fr = fr.drop(columns="_o")
    bx = bx[np.isfinite(bx.d) & (bx.d > 0)]
    return fr, bx, fr[fr.dataset == "vedb"].focal_px.median()


def compare(bx, col, rng):
    u = bx.groupby(["dataset", "unit"])[col].median().reset_index()
    xb, xv = u[u.dataset == "bv"][col].values, u[u.dataset == "vedb"][col].values
    bs = np.array([rng.choice(xb, len(xb)).mean() / rng.choice(xv, len(xv)).mean() for _ in range(10000)])
    return dict(bv=xb.mean(), bv_se=xb.std(ddof=1) / np.sqrt(len(xb)), vedb=xv.mean(), vedb_se=xv.std(ddof=1) / np.sqrt(len(xv)),
                ratio=xb.mean() / xv.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                p=max(2 * min((bs <= 1).mean(), (bs >= 1).mean()), 1e-4), n_bv=len(xb), n_vedb=len(xv), boxes=len(bx))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="dp2"); ap.add_argument("--frames", default="sample", choices=["sample", "all"])
    a = ap.parse_args(); tag = a.model + ("_all" if a.frames == "all" else "")
    RES.mkdir(parents=True, exist_ok=True)
    fr, bx, f_vedb = load(a.model, a.frames)
    rng = np.random.default_rng(0)
    print(fr[fr.dataset == "vedb"].groupby("lens").agg(sessions=("unit", "nunique"), focal_estimate_median=("focal_px", "median")).round(0).to_string())
    print(f"{a.model}: {len(fr):,} frames, {len(bx):,} boxes; focal estimate median BabyView "
          f"{fr[fr.dataset == 'bv'].focal_px.median():.0f} px (IQR {fr[fr.dataset == 'bv'].focal_px.quantile(.25):.0f}-"
          f"{fr[fr.dataset == 'bv'].focal_px.quantile(.75):.0f}; fixed {F_BV:.0f}), VEDB {f_vedb:.0f} px "
          f"(IQR {fr[fr.dataset == 'vedb'].focal_px.quantile(.25):.0f}-{fr[fr.dataset == 'vedb'].focal_px.quantile(.75):.0f})")
    rows = []
    sel0 = bx[bx.real & bx.main & bx.indoor]
    for nm, sel in (("real, main set, indoor frames", sel0), ("same, 4 mm VEDB sessions only", sel0[sel0.lens.isin(["bv", "4mm"])]),
                    ("real, main set", bx[bx.real & bx.main])):
        for col, sc in (("d", "BabyView 430 px; VEDB lens"), ("d_pinhole", "BabyView pinhole 366 px; VEDB lens"), ("d_model", "model's focal per frame")):
            rows.append(dict(objects=nm, scale=sc, **compare(sel, col, rng)))
    M0 = pd.DataFrame(rows); M0.to_csv(RES / f"depth_main_{tag}.csv", index=False)
    print("\n== MAIN: object depth (m), mean over units of the unit median; ratio BabyView / VEDB\n", M0.round(3).to_string(index=False))
    rows = []
    for col in ("d", "d_pinhole", "d_model"):
        r_ = bx[bx.real]; cc = r_.groupby(["cat", "dataset"])[col].agg(["median", "size"]).unstack()
        cc = cc[(cc["size"]["bv"] >= 20) & (cc["size"]["vedb"] >= 20)]; k = cc["median"]["bv"] / cc["median"]["vedb"]; mk = k.index.isin(MAIN)
        rows.append(dict(scale=col, categories=len(k), bv_nearer=(k < 1).mean(), median_ratio=k.median(),
                         main_set_categories=int(mk.sum()), main_bv_nearer=(k[mk] < 1).mean(), main_median_ratio=k[mk].median()))
    SC = pd.DataFrame(rows); SC.to_csv(RES / f"depth_same_category_real_{tag}.csv", index=False)
    print("\n== same category, real objects\n", SC.round(3).to_string(index=False))
    rows = []
    for nm, sel in (("all objects", bx), ("main set", bx[bx.main]), ("central boxes", bx[bx.central]),
                    ("main set, central", bx[bx.main & bx.central])):
        for col, sc in (("d", "fixed focal (BabyView 430 px)"), ("d_pinhole", "BabyView pinhole 366 px"), ("d_model", "model's focal per frame")):
            rows.append(dict(objects=nm, scale=sc, **compare(sel, col, rng)))
    S = pd.DataFrame(rows); S.to_csv(RES / f"depth_summary_{tag}.csv", index=False)
    print("\n== object depth (m), mean over units of the unit median; ratio BabyView / VEDB\n", S.round(3).to_string(index=False))

    c = bx.groupby(["cat", "dataset"]).d.agg(["median", "size"]).unstack()
    c = c[(c["size"]["bv"] >= 20) & (c["size"]["vedb"] >= 20)]
    K = pd.DataFrame({"bv": c["median"]["bv"], "vedb": c["median"]["vedb"], "n_bv": c["size"]["bv"], "n_vedb": c["size"]["vedb"]})
    K["ratio"] = K.bv / K.vedb; K["main"] = K.index.isin(MAIN); K.to_csv(RES / f"depth_by_category_{tag}.csv")
    print(f"\n== same category in both datasets: {len(K)} categories; BabyView nearer in {100 * (K.ratio < 1).mean():.0f}%; "
          f"median ratio {K.ratio.median():.2f}; main set ({K.main.sum()}): nearer in {100 * (K[K.main].ratio < 1).mean():.0f}%, "
          f"median ratio {K[K.main].ratio.median():.2f}")
    print(K.sort_values("ratio").round(2).iloc[np.r_[0:6, -6:0]].to_string())

    b = bx[bx.dataset == "bv"]
    f = b.groupby(["unit", "video_id", "frame_number"]).agg(d=("d", "median"), age=("age_months", "first")).reset_index()
    if a.frames == "all":                                         # ~1M frames: child x age-month medians
        f = f.assign(m=f.age.round()).groupby(["unit", "m"]).agg(d=("d", "median"), age=("age", "mean")).reset_index()
    f["ld"] = np.log(f.d); f["ay"] = f.age / 12; f["cm"] = f.groupby("unit").ay.transform("mean"); f["wc"] = f.ay - f.cm
    r = smf.mixedlm("ld ~ wc + cm", f, groups=f.unit).fit()
    A = pd.DataFrame([dict(model=a.model, pct_per_year=100 * (np.exp(r.params["wc"]) - 1), se_log=r.bse["wc"], p=r.pvalues["wc"],
                           frames=len(f), children=f.unit.nunique())])
    f["bin"] = pd.cut(f.age, [0, 12, 18, 24, 48], labels=["<12", "12-18", "18-24", "24+"], right=False)
    byb = f.groupby(["bin", "unit"], observed=True).d.median().groupby("bin", observed=True).agg(["mean", "size"])
    A.to_csv(RES / f"depth_age_{tag}.csv", index=False)
    print("\n== age (BabyView, frame median object depth)\n", A.round(4).to_string(index=False), "\n", byb.round(2))

    V = []
    for ds, g in bx[bx.main].groupby("dataset"):
        g = g[(g.area > 0)]
        g = g.assign(la=np.log(g.area), ldd=np.log(g.d))
        g = g.assign(la=g.la - g.groupby("cat").la.transform("mean"), ldd=g.ldd - g.groupby("cat").ldd.transform("mean"))
        V.append(dict(dataset=ds, slope_log_area_on_log_depth=np.polyfit(g.ldd, g.la, 1)[0],
                      spearman=g.la.corr(g.ldd, method="spearman"), boxes=len(g)))
    V = pd.DataFrame(V); V.to_csv(RES / f"depth_validation_{tag}.csv", index=False)
    print("\n== validation: within category, log area vs log depth (expect slope near -2)\n", V.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
