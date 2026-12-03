#!/usr/bin/env python3
"""Aggregate checks for depth numbers in Supplemental 1.4 that were only printed to logs (2026-12-02).

Recomputes each number from the saved per-frame / per-box depth outputs (no model is run) and writes one tidy table of
aggregates: results/depth/depth_text_checks.csv, one row per quantity (columns: quantity, dataset, measure, value, n,
n_units, how). No frame paths or per-frame rows are written.

Quantities (same definitions as depth_analysis.py / depth_scene.py, which printed them):
  frames_dp2_all           frames in the Depth Pro 2 full run (out/private/depth/dp2_all_v1024), all datasets
  focal_model_median       median of the model's own focal-length estimate per frame (stored-frame pixels; BabyView
                           frames at 512 x 910, VEDB at the 1024 px grid of the run), per dataset
  age_bin_depth            BabyView, depth_analysis.py age block: per frame the median object distance (all non-body-part
                           boxes, BabyView 430 px focal), median per child x age-month, median per child within age bin
                           (<12, 12-18, 18-24, 24+ months; by the child-month's mean age), mean over children
  same_category_n_cats     depth_scene.py size decomposition: categories of real main-set objects in indoor frames with
                           >= 20 boxes in each dataset (full run)
  rho_dp1_dp2_box          box-level Spearman, Depth Pro vs Depth Pro 2 raw object depth (median of the box's central
                           half, model's own focal), on the 14,087-frame clutter sample, per dataset
  rho_vedb_1024_vs_full    VEDB, 600 frames run at 1024 px (dp2_sample_v1024_vedb_limit) vs full resolution (the
                           Depth Pro 2 sample run): box-level Spearman of raw object depth; and of the frame median depth
  rho_scene_depth_clutter  depth_scene.py clutter_vs_depth: Spearman between scene depth (frame median, 430 px / lens
                           focal) and each image clutter measure on the clutter sample, per dataset

  python depth_text_checks.py
"""
import glob

import numpy as np
import pandas as pd

import clutter_measures as C
import depth_analysis as DA

K = ["dataset", "video_id", "frame_number"]
OUT = DA.RES / "depth_text_checks.csv"


def _read(pattern, **kw):
    return pd.concat([pd.read_csv(f, dtype={"video_id": str, "unit": str}, **kw) for f in sorted(glob.glob(str(DA.D_IN / pattern)))],
                     ignore_index=True)


def full_run(rows):
    """One pass over the full-run parts (frames and boxes of a frame are in the same part)."""
    lens = pd.read_csv(DA.D_IN / "vedb_vignetting.csv", index_col=0).lens_guess
    lens.index = lens.index.astype(str)
    sub = DA.D_IN / "dp2_all_v1024"
    nfr, focal, bvf, counts = {}, {"bv": [], "vedb": []}, [], []
    parts = sorted(glob.glob(str(sub / "frames_shard*of*_part*.csv.gz")))
    for ff in parts:
        fr = pd.read_csv(ff, dtype={"video_id": str, "unit": str}, usecols=K + ["scale", "focal_px", "unit", "age_months"])
        bx = pd.read_csv(ff.replace("/frames_", "/boxes_"), dtype={"video_id": str},
                         usecols=K + ["cat", "format", "depth_center_m"])
        for ds, g in fr.groupby("dataset"):
            nfr[ds] = nfr.get(ds, 0) + len(g); focal[ds].append(g.focal_px.values)
        fr["unit"] = fr.unit.astype(str)
        fr["lens"] = np.where(fr.dataset == "bv", "bv", fr.unit.map(lens))
        f_phys = np.where(fr.dataset == "bv", DA.F_BV, fr.unit.map(lens).map(DA.F_VEDB))
        fr["f_fixed"] = f_phys * fr.scale
        bx = bx.merge(fr[K + ["focal_px", "f_fixed", "unit", "age_months", "lens"]], on=K)
        bx["d"] = bx.depth_center_m * bx.f_fixed / bx.focal_px
        real = bx.format.astype(str) == "real"
        of = bx[bx.cat.isin(DA.OUTDOOR) & real][K].drop_duplicates().assign(_o=1)
        bx = bx.merge(of, how="left", on=K); bx["indoor"] = bx._o.isna()
        bx = bx[np.isfinite(bx.d) & (bx.d > 0)]
        b = bx[bx.dataset == "bv"]
        bvf.append(b.groupby(["unit", "video_id", "frame_number"]).agg(d=("d", "median"), age=("age_months", "first")).reset_index())
        s = bx[(bx.format.astype(str) == "real") & bx.cat.isin(DA.MAIN) & bx.indoor & bx.lens.notna()]
        counts.append(s.groupby(["cat", "dataset"]).size())
        print(f"  {ff.rsplit('/', 1)[1]}", flush=True)
    how = "Depth Pro 2 full run (dp2_all_v1024 frame tables)"
    rows.append(dict(quantity="frames_dp2_all", dataset="all", value=sum(nfr.values()), n=sum(nfr.values()), how=how))
    for ds in ("bv", "vedb"):
        rows.append(dict(quantity="frames_dp2_all", dataset=ds, value=nfr[ds], n=nfr[ds], how=how))
        x = np.concatenate(focal[ds])
        rows.append(dict(quantity="focal_model_median", dataset=ds, value=np.median(x), n=len(x),
                         how="median over frames of the model's focal estimate (px, stored-frame grid); full run"))
        rows.append(dict(quantity="focal_model_p25", dataset=ds, value=np.percentile(x, 25), n=len(x), how="25th percentile, as above"))
        rows.append(dict(quantity="focal_model_p75", dataset=ds, value=np.percentile(x, 75), n=len(x), how="75th percentile, as above"))
    f = pd.concat(bvf, ignore_index=True)
    f = f.assign(m=f.age.round()).groupby(["unit", "m"]).agg(d=("d", "median"), age=("age", "mean")).reset_index()
    f["bin"] = pd.cut(f.age, [0, 12, 18, 24, 48], labels=["<12", "12-18", "18-24", "24+"], right=False)
    byb = f.groupby(["bin", "unit"], observed=True).d.median().groupby("bin", observed=True).agg(["mean", "size"])
    for bn, r in byb.iterrows():
        rows.append(dict(quantity="age_bin_depth", dataset="bv", measure=str(bn), value=r["mean"], n=int(r["size"]), n_units=int(r["size"]),
                         how="BabyView frame-median object distance (m, 430 px); child-month median; child median in bin; mean over children"))
    c = pd.concat(counts).groupby(level=[0, 1]).sum().unstack()
    nc = int(((c.get("bv", 0) >= 20) & (c.get("vedb", 0) >= 20)).sum())
    rows.append(dict(quantity="same_category_n_cats", dataset="both", value=nc, n=nc,
                     how="real main-set objects, indoor frames, VEDB lens known; categories with >= 20 boxes in each dataset"))


def sample_checks(rows):
    b1, b2 = _read("dp1_boxes_shard*of3.csv.gz"), _read("dp2_boxes_shard*of3.csv.gz")
    nfr = _read("dp2_frames_shard*of3.csv.gz", usecols=K)
    for b in (b1, b2):
        b["_j"] = b.groupby(K, sort=False).cumcount()
    m = b1.merge(b2, on=K + ["_j"], suffixes=("_1", "_2"))
    assert (m.label_1.astype(str) == m.label_2.astype(str)).mean() > .999
    for ds, g in m.groupby("dataset"):
        g = g[np.isfinite(g.depth_center_m_1) & np.isfinite(g.depth_center_m_2)]
        rows.append(dict(quantity="rho_dp1_dp2_box", dataset=ds, value=g.depth_center_m_1.corr(g.depth_center_m_2, method="spearman"),
                         n=len(g), n_units=int((nfr.dataset == ds).sum()),
                         how="box-level Spearman, Depth Pro vs Depth Pro 2 raw central-half depth; clutter sample (n_units = frames)"))
    v = _read("dp2_sample_v1024_vedb_limit/boxes_shard0of1_part0.csv.gz")
    vf = _read("dp2_sample_v1024_vedb_limit/frames_shard0of1_part0.csv.gz")
    v["_j"] = v.groupby(K, sort=False).cumcount()
    r = v.merge(b2, on=K + ["_j"], suffixes=("_v", "_f"))
    assert (r.label_v.astype(str) == r.label_f.astype(str)).mean() > .999
    r = r[np.isfinite(r.depth_center_m_v) & np.isfinite(r.depth_center_m_f)]
    rows.append(dict(quantity="rho_vedb_1024_vs_full", dataset="vedb", measure="box depth", n=len(r), n_units=r[K].drop_duplicates().shape[0],
                     value=r.depth_center_m_v.corr(r.depth_center_m_f, method="spearman"),
                     how="box-level Spearman of raw central-half depth, 1024 px vs full resolution (n_units = frames)"))
    f2 = _read("dp2_frames_shard*of3.csv.gz")
    rf = vf.merge(f2, on=K, suffixes=("_v", "_f"))
    rows.append(dict(quantity="rho_vedb_1024_vs_full", dataset="vedb", measure="frame median depth", n=len(rf), n_units=len(rf),
                     value=rf.frame_median_m_v.corr(rf.frame_median_m_f, method="spearman"),
                     how="frame-level Spearman of raw frame median depth, 1024 px vs full resolution"))


def clutter_rho(rows):
    meas = ["edge_density", "n_segments", "fc", "fc_contrast"]
    Cl = pd.read_csv(C.OUT / "frame_clutter.csv.gz", dtype={"video_id": str, "unit": str}, usecols=K + meas)
    F = pd.read_csv(DA.D_IN / "scene_frames_dp2.csv.gz", dtype={"video_id": str, "unit": str}, usecols=K + ["scene_d"])
    Cl = Cl.merge(F, on=K)
    for ds, g in Cl.groupby("dataset"):
        for m_ in meas:
            ok = g[[m_, "scene_d"]].dropna()
            rows.append(dict(quantity="rho_scene_depth_clutter", dataset=ds, measure=m_, value=ok[m_].corr(ok.scene_d, method="spearman"),
                             n=len(ok), how="frame-level Spearman, scene depth (frame median, fixed focal) vs clutter measure; clutter sample"))


def main():
    rows = []
    clutter_rho(rows)
    sample_checks(rows)
    full_run(rows)
    T = pd.DataFrame(rows)[["quantity", "dataset", "measure", "value", "n", "n_units", "how"]]
    T.to_csv(OUT, index=False)
    print(T.drop(columns="how").to_string(index=False))


if __name__ == "__main__":
    main()
