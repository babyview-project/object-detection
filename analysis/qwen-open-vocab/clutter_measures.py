#!/usr/bin/env python3
"""Image-level clutter of children's vs adults' frames (2026-12-01).

Question: are children's head-camera frames lower in pixel-level clutter than adults' (as a talk on infant clutter
concluded), and does clutter rise with age? Complements our object-level measures (objects / categories per frame,
box size), which come from Qwen.

Frames: the 0.2 Hz frames of the manuscript analysis (frames.csv.gz from build_frame_stats.py; frames whose only boxes
were body parts are not in it). Random sample: up to N_BV frames per child, up to N_VEDB per VEDB session (adults).
Preprocessing, the same for both datasets: center square crop (BabyView frames are 512 x 910 portrait, VEDB 2048 x 1536
landscape), resized to 384 x 384 (INTER_AREA). The cameras still differ in field of view and image quality.

Measures per frame:
  edge_density   share of pixels that are Canny edges (grayscale, sigma 1.5, thresholds .05 / .10)
  n_segments     number of Felzenszwalb segments (scale 200, sigma .8, min size 100)
  fc_color, fc_contrast, fc_orientation, fc
                 Feature Congestion, our implementation following Rosenholtz, Li & Nakano (2007), not their code:
                 3-level Gaussian pyramid; at each level, local (Gaussian-pooled) covariance of CIELab color,
                 local SD of a difference-of-Gaussians contrast response on L, and local covariance of an
                 orientation vector from oriented energy at 0/45/90/135 degrees; per pixel, the max over levels;
                 color clutter = det(cov)^(1/6), orientation = det(cov)^(1/4) (geometric-mean SD); each map averaged
                 over the image. fc = 0.2088 color + 0.0660 contrast + 0.0269 orientation (Rosenholtz's weights;
                 our component scales are not identical to theirs, so compare fc only within this analysis).
Only numbers are saved; no image is written or shown.

Outputs (private, frame IDs): out/private/clutter/frame_clutter.csv.gz
  nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python clutter_measures.py [--workers 8] [--n-bv 200] [--n-vedb 10]
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import canny
from skimage.segmentation import felzenszwalb

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
FRAMES = HERE / "out" / "private" / "bv_vedb_renamed" / "frames.csv.gz"
OUT = HERE / "out" / "private" / "clutter"
ROOT = {"bv": ("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps", "{:05d}"),
        "vedb": ("/ccn2a/dataset/babyview/related_data/vedb_1612/extracted_frames_1fps", "{:08d}")}
SIZE = 384
POOL_SIGMA = 3.0       # Gaussian pooling window (pixels at each pyramid level)
LEVELS = 3


def load(ds, vid, fno):
    root, fmt = ROOT[ds]
    im = cv2.imread(f"{root}/{vid}/{fmt.format(int(fno))}.jpg")
    if im is None:
        return None
    h, w = im.shape[:2]; s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def gpool(x):
    return cv2.GaussianBlur(x, (0, 0), POOL_SIGMA)


def local_cov(chans, eps):
    """Gaussian-pooled covariance matrix per pixel: array (H, W, k, k)."""
    k = len(chans); m = [gpool(c) for c in chans]
    C = np.empty(chans[0].shape + (k, k), np.float64)
    for i in range(k):
        for j in range(i, k):
            v = gpool(chans[i] * chans[j]) - m[i] * m[j]
            C[..., i, j] = C[..., j, i] = v
    C[..., range(k), range(k)] += eps
    return C


def oriented_energy(L):
    """Energy at 0/45/90/135 degrees from second-derivative-of-Gaussian responses (steerable basis)."""
    s = 1.5
    g = cv2.GaussianBlur(L, (0, 0), s)
    gxx = cv2.Sobel(g, cv2.CV_64F, 2, 0, ksize=3); gyy = cv2.Sobel(g, cv2.CV_64F, 0, 2, ksize=3)
    gxy = cv2.Sobel(g, cv2.CV_64F, 1, 1, ksize=3)
    out = []
    for th in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        c, si = np.cos(th), np.sin(th)
        r = c * c * gxx + 2 * c * si * gxy + si * si * gyy
        out.append(gpool(r * r))
    return out


def feature_congestion(bgr):
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).astype(np.float64)   # L 0-100, a/b ~ -128-127
    pyr = [lab]
    for _ in range(LEVELS - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    col, con, ori = [], [], []
    for p in pyr:
        L, a, b = p[..., 0], p[..., 1], p[..., 2]
        Cc = local_cov([L, a, b], eps=np.array([1.0, 1.0, 1.0]))
        col.append(np.clip(np.linalg.det(Cc), 1e-12, None) ** (1 / 6))
        dog = cv2.GaussianBlur(L, (0, 0), 1.0) - cv2.GaussianBlur(L, (0, 0), 3.0)
        con.append(np.sqrt(np.clip(gpool(dog * dog) - gpool(dog) ** 2, 0, None)))
        e0, e45, e90, e135 = oriented_energy(L)
        tot = e0 + e45 + e90 + e135 + 1.0
        ox, oy = (e0 - e90) / tot, (e45 - e135) / tot
        Co = local_cov([ox, oy], eps=np.array([1e-3, 1e-3]))
        ori.append(np.clip(np.linalg.det(Co), 1e-12, None) ** (1 / 4))
    up = lambda maps: np.max([cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) for m in maps], axis=0)  # noqa: E731
    c, ct, o = up(col).mean(), up(con).mean(), up(ori).mean()
    return c, ct, o, 0.2088 * c + 0.0660 * ct + 0.0269 * o


def measure(row):
    ds, vid, fno = row
    im = load(ds, vid, fno)
    if im is None:
        return None
    return dict(dataset=ds, video_id=vid, frame_number=int(fno), **measure_img(im))


def measure_img(im):
    """All measures for one preprocessed (384 x 384 BGR uint8) image."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    ed = canny(gray, sigma=1.5, low_threshold=0.05, high_threshold=0.10).mean()
    nseg = int(felzenszwalb(im[..., ::-1].astype(np.float64) / 255.0, scale=200, sigma=0.8, min_size=100).max() + 1)
    c, ct, o, fc = feature_congestion(im)
    return dict(edge_density=ed, n_segments=nseg, fc_color=c, fc_contrast=ct, fc_orientation=o, fc=fc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-bv", type=int, default=200)
    ap.add_argument("--n-vedb", type=int, default=10)
    a = ap.parse_args()
    f = pd.read_csv(FRAMES, low_memory=False,
                    usecols=["dataset", "video_id", "frame_number", "unit", "age_months", "n_obj", "n_distinct", "median_area"])
    parts = []
    for ds, n in (("bv", a.n_bv), ("vedb", a.n_vedb)):
        g = f[f.dataset == ds]
        parts.append(g.groupby("unit", group_keys=False).apply(lambda x: x.sample(min(n, len(x)), random_state=0)))
    s = pd.concat(parts, ignore_index=True)
    print(s.groupby("dataset").agg(frames=("unit", "size"), units=("unit", "nunique")), flush=True)
    jobs = list(zip(s.dataset, s.video_id.astype(str), s.frame_number))
    rows = []
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap(measure, jobs, chunksize=8)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 1000 == 0:
                print(f"{i + 1:,}/{len(jobs):,}", flush=True)
    m = pd.DataFrame(rows).merge(s, on=["dataset", "video_id", "frame_number"], how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT / "frame_clutter.csv.gz", index=False)
    print(f"{len(m):,} frames measured ({len(jobs) - len(m)} missing)")


if __name__ == "__main__":
    main()
