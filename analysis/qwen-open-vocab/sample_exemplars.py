#!/usr/bin/env python3
"""Random samples of individual detections' DINOv3 embeddings for the main-set categories (2026-11-23), so that
category means can be recomputed from the same number of exemplars (matched-n controls).

For each of the 150 main-set categories, three uniform random samples of up to N_MAX detections each (reservoir by
random key, seed fixed): all formats, real only, depicted only (toy, picture, screen). Each sampled detection keeps its
L2-normalized DINOv3 vector (float16, as in the category means), its format and its child / session.
Reads the Qwen stores' shards (no GPU). Output (private): out/private/exemplar_sample/{bv,vedb}.npz
  QOV_LABELS=renamed python sample_exemplars.py --dataset bv|vedb [--workers 8]
"""
import argparse
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import build_open_means as BO

HERE = Path(__file__).resolve().parent
N_MAX = 600
STREAMS = ("all", "real", "depicted")
CATS = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()]
STORES = {"bv": Path("/data2/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1"),
          "vedb": Path("/data2/dataset/babyview/related_data/vedb_1612/qwen3.8-27b_setupB_t1_pixbv_adults")}


def work(args):
    stem, cmap, store, labels, seed = args
    ix = {c: i for i, c in enumerate(CATS)}
    with np.load(store / "shards" / f"{stem}.npz", allow_pickle=True) as z:
        if len(z["image_id"]) == 0:
            return None
        lab = z["label"] if labels is None else labels
        c = np.array([ix.get(cmap.get(str(l), ""), -1) for l in lab])
        keep = c >= 0
        if not keep.any():
            return None
        X = z["dino_emb"][keep].astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        fmt = z["format"].astype(str)[keep]; c = c[keep]
    rng = np.random.default_rng([seed, zlib.crc32(stem.encode())])        # reproducible per video
    key = rng.random(len(c))
    out = []
    for s_i, s in enumerate(STREAMS):
        m = np.ones(len(c), bool) if s == "all" else (fmt == "real") if s == "real" else (fmt != "real")
        for ci in np.unique(c[m]):
            j = np.flatnonzero(m & (c == ci)); j = j[np.argsort(key[j])[:N_MAX]]
            out.append((s_i, ci, key[j], X[j].astype(np.float16), fmt[j]))
    return BO.unit_of(stem), out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=list(STORES), default="bv")
    ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    import variant as V
    store = STORES[a.dataset]
    ix = V.read_index(store, usecols=["video_id", "label"]); ix["label"] = ix.label.astype(str)
    cmap = BO.basic_of(ix.label.unique())
    lab_by_video = {v: g.label.values for v, g in ix.groupby("video_id", sort=False)} if V.LABELS == "renamed" else {}
    del ix
    stems = sorted(p.stem for p in (store / "shards").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    K = {(s, c): np.zeros(0) for s in range(3) for c in range(len(CATS))}
    E = {k: np.zeros((0, 768), np.float16) for k in K}; F = {k: np.zeros(0, object) for k in K}; U = {k: np.zeros(0, object) for k in K}
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, [(s, cmap, store, lab_by_video.get(s), 2026) for s in stems], chunksize=4)):
            if r is not None:
                unit, out = r
                for s_i, ci, key, X, fmt in out:
                    k = (s_i, ci)
                    kk = np.concatenate([K[k], key]); o = np.argsort(kk)[:N_MAX]
                    K[k] = kk[o]; E[k] = np.concatenate([E[k], X])[o]; F[k] = np.concatenate([F[k], fmt])[o]
                    U[k] = np.concatenate([U[k], np.full(len(key), unit, object)])[o]
            if i % 500 == 0:
                print(f"  {i:,}/{len(stems):,} videos", flush=True)
    od = HERE / "out" / "private" / "exemplar_sample"; od.mkdir(parents=True, exist_ok=True)
    rows = [(s, c) for s in range(3) for c in range(len(CATS)) if len(K[(s, c)])]
    np.savez(od / f"{a.dataset}.npz", categories=np.array(CATS), streams=np.array(STREAMS),
             stream=np.concatenate([np.full(len(K[k]), k[0]) for k in rows]), cat=np.concatenate([np.full(len(K[k]), k[1]) for k in rows]),
             emb=np.concatenate([E[k] for k in rows]), fmt=np.concatenate([F[k] for k in rows]).astype(str),
             unit=np.concatenate([U[k] for k in rows]).astype(str))
    print("done ->", od / f"{a.dataset}.npz")


if __name__ == "__main__":
    main()
