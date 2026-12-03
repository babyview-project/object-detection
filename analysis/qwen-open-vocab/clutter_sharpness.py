#!/usr/bin/env python3
"""Sharpness control for the image-level clutter comparison (2026-12-01).

clutter_measures.py already puts both datasets on the same pixel grid (center square, 384 x 384). That equalizes
resolution in pixels, not effective sharpness (optics, sensor, compression, motion blur). Here:
  blur      no-reference blur metric of Crete et al. (2007; skimage.measure.blur_effect; 0 sharp .. 1 blurry), which
            compares an image with a re-blurred copy and so depends less on scene content than Laplacian variance.
  A degrade each VEDB frame to BabyView's blur distribution: a VEDB frame at blur quantile u gets the Gaussian blur
            (sigma on a 0-3 px grid, on the 384 x 384 image) that brings it closest to BabyView's blur at quantile u;
            frames already blurrier than their target are left as they are. All measures are recomputed.
  B reweight (no degradation): VEDB frames weighted to BabyView's blur distribution (BabyView blur deciles).
Outputs: out/private/clutter/frame_sharpness.csv.gz (private); results/clutter/clutter_sharpness_summary.csv
  nice -n 19 env OMP_NUM_THREADS=1 python clutter_sharpness.py [--workers 8]
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from skimage.measure import blur_effect

import clutter_measures as C

SIGMAS = np.round(np.arange(0, 3.01, 0.2), 2)
MEAS = ["edge_density", "n_segments", "fc", "fc_color", "fc_contrast", "fc_orientation"]


def blur_of(im):
    return float(blur_effect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0))


def gblur(im, s):
    return im if s == 0 else cv2.GaussianBlur(im, (0, 0), s)


def stage1(row):
    ds, vid, fno = row
    im = C.load(ds, vid, fno)
    return None if im is None else (ds, vid, int(fno), blur_of(im))


def stage2(row):
    vid, fno, target = row
    im = C.load("vedb", vid, fno)
    if im is None:
        return None
    best, bb = 0.0, None
    for s in SIGMAS:                                   # blur rises with sigma; stop once past the target
        b = blur_of(gblur(im, s))
        if bb is None or abs(b - target) < abs(bb - target):
            best, bb = s, b
        if b >= target:
            break
    return dict(video_id=vid, frame_number=int(fno), sigma=best, blur_after=bb, **C.measure_img(gblur(im, best)))


def unit_compare(bv, vd, w=None):
    """BabyView vs VEDB on unit means (VEDB optionally frame-weighted); bootstrap over units."""
    rng = np.random.default_rng(0); rows = []
    ub = bv.groupby("unit")[MEAS].mean()
    if w is None:
        uv = vd.groupby("unit")[MEAS].mean()
    else:
        vd = vd.assign(_w=w)
        uv = vd.groupby("unit").apply(lambda g: pd.Series({m: np.average(g[m], weights=g._w) if g._w.sum() > 0 else np.nan for m in MEAS})).dropna()
    for m in MEAS:
        xb, xv = ub[m].values, uv[m].values
        bs = np.array([rng.choice(xb, len(xb)).mean() - rng.choice(xv, len(xv)).mean() for _ in range(10000)])
        d = xb.mean() - xv.mean()
        rows.append(dict(measure=m, bv=xb.mean(), vedb=xv.mean(), pct_diff=100 * d / xv.mean(), lo=100 * np.percentile(bs, 2.5) / xv.mean(),
                         hi=100 * np.percentile(bs, 97.5) / xv.mean(), p=max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1e-4), n_vedb=len(xv)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    F = pd.read_csv(C.OUT / "frame_clutter.csv.gz")
    with Pool(a.workers) as p:
        r = [x for x in p.imap(stage1, list(zip(F.dataset, F.video_id.astype(str), F.frame_number)), chunksize=16) if x]
    B = pd.DataFrame(r, columns=["dataset", "video_id", "frame_number", "blur"])
    F = F.merge(B, on=["dataset", "video_id", "frame_number"])
    bv, vd = F[F.dataset == "bv"].copy(), F[F.dataset == "vedb"].copy()
    print("blur (median, IQR): BabyView", round(bv.blur.median(), 3), bv.blur.quantile([.25, .75]).round(3).tolist(),
          "| VEDB", round(vd.blur.median(), 3), vd.blur.quantile([.25, .75]).round(3).tolist(), flush=True)
    vd["u"] = vd.blur.rank(pct=True); vd["target"] = np.quantile(bv.blur, vd.u.clip(0, 1))
    with Pool(a.workers) as p:
        r = [x for x in p.imap(stage2, list(zip(vd.video_id.astype(str), vd.frame_number, vd.target)), chunksize=8) if x]
    Dg = pd.DataFrame(r).merge(vd[["video_id", "frame_number", "unit", "blur", "target"]], on=["video_id", "frame_number"])
    Dg.to_csv(C.OUT / "frame_sharpness.csv.gz", index=False)
    F.to_csv(C.OUT / "frame_clutter_blur.csv.gz", index=False)
    print("VEDB degraded: blur median", round(Dg.blur_after.median(), 3), "| sigma median", Dg.sigma.median(), flush=True)

    out = [unit_compare(bv, vd).assign(analysis="as measured"), unit_compare(bv, Dg).assign(analysis="A: VEDB degraded to BabyView blur")]
    edges = np.quantile(bv.blur, np.linspace(0, 1, 11)); edges[0], edges[-1] = -np.inf, np.inf
    db = np.histogram(bv.blur, edges)[0] / len(bv); dv = np.histogram(vd.blur, edges)[0] / len(vd)
    w = (db / np.where(dv > 0, dv, np.nan))[np.clip(np.searchsorted(edges, vd.blur.values, side="right") - 1, 0, 9)]
    out.append(unit_compare(bv, vd, np.nan_to_num(w)).assign(analysis="B: VEDB reweighted to BabyView blur"))
    S = pd.concat(out, ignore_index=True)
    (C.HERE / "results" / "clutter").mkdir(parents=True, exist_ok=True)
    S.to_csv(C.HERE / "results" / "clutter" / "clutter_sharpness_summary.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
