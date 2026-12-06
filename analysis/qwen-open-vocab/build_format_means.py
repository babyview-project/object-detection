#!/usr/bin/env python3
"""DINOv3 sums per (child, category) for each non-real format separately (2026-11-30), so depictions can be split into
toys vs. pictures and screens. Same boxes, category mapping (build_open_means.basic_of, renamed labels via
variant.py) and normalization (L2-normalized vectors, summed) as build_open_means.py; format from the shard, as there.
Formats: toy, drawing, photo, screen (real is already in sums_dinov3.npz).
Output (private, per-child tables; on /data2): out/private/open<variant>_formats/sums_dinov3_formats.npz with
subjects, categories, formats, sums (subject x category x format x 768), n (subject x category x format)
  QOV_LABELS=renamed python build_format_means.py [--workers 8]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import build_open_means as B
import variant as V

FORMATS = ["toy", "drawing", "photo", "screen"]
OFF = Path("/data2/j7yang/object-detection-offload/analysis/qwen-open-vocab/out/private")


def accumulate(args):
    stem, cmap, cats, labels = args
    ix = {c: i for i, c in enumerate(cats)}; fi = {f: i for i, f in enumerate(FORMATS)}
    with np.load(B.STORE / "shards" / f"{stem}.npz", allow_pickle=True) as z:
        if len(z["image_id"]) == 0:
            return None
        lab = z["label"] if labels is None else labels
        b = np.array([cmap.get(str(l), "") for l in lab], dtype=object)
        fmt = z["format"].astype(str)
        keep = np.array([x in ix for x in b]) & np.isin(fmt, FORMATS)
        if not keep.any():
            return None
        ci = np.array([ix[x] for x in b[keep]]); fj = np.array([fi[f] for f in fmt[keep]])
        X = z["dino_emb"][keep].astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        S = np.zeros((len(cats), len(FORMATS), X.shape[1]), np.float64); np.add.at(S, (ci, fj), X)
        n = np.zeros((len(cats), len(FORMATS)), np.int64); np.add.at(n, (ci, fj), 1)
    return B.unit_of(stem), S, n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    src = V.out_dir(B.HERE / "out" / "private" / "open")
    ref = np.load(src / "sums_dinov3.npz", allow_pickle=True)
    subjects, cats = list(ref["subjects"]), list(ref["categories"])          # same rows/columns as the main sums
    out = OFF / (src.name + "_formats"); out.mkdir(parents=True, exist_ok=True)
    ix = V.read_index(B.STORE, usecols=["video_id", "label"]); ix["label"] = ix.label.astype(str)
    cmap = B.basic_of(ix.label.unique())
    lab_by_video = ({v: g.label.values for v, g in ix.groupby("video_id", sort=False)} if V.LABELS == "renamed" else {})
    del ix
    si = {s: i for i, s in enumerate(subjects)}
    S = np.zeros((len(subjects), len(cats), len(FORMATS), 768), np.float64); N = np.zeros((len(subjects), len(cats), len(FORMATS)), np.int64)
    stems = sorted(p.stem for p in (B.STORE / "shards").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(accumulate, [(s, cmap, cats, lab_by_video.get(s)) for s in stems], chunksize=4)):
            if r is not None and r[0] in si:
                S[si[r[0]]] += r[1]; N[si[r[0]]] += r[2]
            if i % 1000 == 0:
                print(f"  {i:,}/{len(stems):,} videos", flush=True)
    np.savez(out / "sums_dinov3_formats.npz", subjects=np.array(subjects), categories=np.array(cats),
             formats=np.array(FORMATS), sums=S.astype(np.float32), n=N)
    print("done ->", out, "boxes per format:", dict(zip(FORMATS, N.sum((0, 1)).tolist())))


if __name__ == "__main__":
    main()
