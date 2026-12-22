#!/usr/bin/env python3
"""Repeated views control (2026-12-19; revision, response to Reviewer 1 and Bria's checklist).

Concern: a few physical objects, books or toy sets seen again and again within a recording could dominate a category's
mean and inflate domain clustering. Here every video counts once per category:

  one_k     one randomly chosen exemplar per category per video (K = 5 independent draws, seeds 0-4)
  video_mean  the mean of the category's exemplars within each video, then the mean over videos (equal weight per video)

Category means are then treated exactly as in the main analysis (DINOv3, L2-normalized box vectors, z-scored across the
150 main-set categories, cosine RDM, THINGS-27 domains, Delta/SD: make_manuscript_figures.domain_stats). Differences from
the main BabyView RDM (all exemplars) use the within-domain category bootstrap of the main text (10,000 draws, shared
across versions); RDM agreement with the main RDM and with VEDB / THINGS is Spearman over category pairs.

  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 nice -n 19 python repeated_views.py [--workers 16]
Outputs: results/repeated_views/{repeated_views_dsd.csv, repeated_views_diff.csv, repeated_views_counts.csv}
Per-category sums (private): out/private/repeated_views/sums_dinov3.npz
"""
import argparse
import zlib
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("QOV_LABELS", "renamed"); os.environ.setdefault("QOV_CATS", "core")
os.environ.setdefault("QOV_DOMAINS", "things27")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import build_open_means as B  # noqa: E402
import make_manuscript_figures as M  # noqa: E402
import variant as V  # noqa: E402

Q = M.Q
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "repeated_views"
PRIV = HERE / "out" / "private" / "repeated_views"
K, N_BOOT = 5, 10_000
MAIN = list(Q.CORE)


def per_video(args):
    stem, cmap, labels = args
    ix = {c: i for i, c in enumerate(MAIN)}
    with np.load(B.STORE / "shards" / f"{stem}.npz", allow_pickle=True) as z:
        if len(z["image_id"]) == 0:
            return None
        lab = z["label"] if labels is None else labels
        cat = np.array([ix.get(cmap.get(str(l), ""), -1) for l in lab])
        keep = cat >= 0
        if not keep.any():
            return None
        X = z["dino_emb"][keep].astype(np.float64)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    ci = cat[keep]
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    vm = np.zeros((len(MAIN), X.shape[1])); one = np.zeros((K, len(MAIN), X.shape[1]))
    present = np.zeros(len(MAIN), bool); nbox = np.bincount(ci, minlength=len(MAIN))
    for c in np.unique(ci):
        rows = np.flatnonzero(ci == c)
        vm[c] = X[rows].mean(0); present[c] = True
        one[:, c] = X[rng.choice(rows, K)]
    return vm, one, present, nbox


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); PRIV.mkdir(parents=True, exist_ok=True)
    f = PRIV / "sums_dinov3.npz"
    if not f.exists():
        ix = V.read_index(B.STORE, usecols=["video_id", "label"]); ix["label"] = ix.label.astype(str)
        cmap = B.basic_of(ix.label.unique())
        lab_by_video = {v: g.label.values for v, g in ix.groupby("video_id", sort=False)} if V.LABELS == "renamed" else {}
        del ix
        stems = sorted(p.stem for p in (B.STORE / "shards").glob("*.npz") if not p.name.endswith(".tmp.npz"))
        VM = np.zeros((len(MAIN), 768)); ONE = np.zeros((K, len(MAIN), 768))
        NV = np.zeros(len(MAIN)); NB = np.zeros(len(MAIN))
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(per_video, [(s, cmap, lab_by_video.get(s)) for s in stems], chunksize=4)):
                if r is not None:
                    VM += r[0]; ONE += r[1]; NV += r[2]; NB += r[3]
                if i % 1000 == 0:
                    print(f"  {i:,}/{len(stems):,} videos", flush=True)
        np.savez(f, categories=np.array(MAIN), video_mean=VM, one=ONE, n_videos=NV, n_boxes=NB)
    z = np.load(f)
    NV, NB = z["n_videos"], z["n_boxes"]
    T = Q.tables()
    versions = {"all exemplars (main)": T["bv"].loc[MAIN],
                "video mean": pd.DataFrame(z["video_mean"] / NV[:, None], index=MAIN)}
    for k in range(K):
        versions[f"one per video, draw {k}"] = pd.DataFrame(z["one"][k] / NV[:, None], index=MAIN)
    R = {k: Q.rdm(v, MAIN) for k, v in versions.items()}
    Rv, Rt = Q.rdm(T["vedb"], MAIN), Q.rdm(T["things"], MAIN)
    iu = np.triu_indices(len(MAIN), 1)
    draws = M.strat_draws(MAIN, N_BOOT, np.random.default_rng(0))
    boot = {k: np.array([M.domain_stats(D, MAIN, idx=ix) for ix in draws]) for k, D in R.items()}
    rows, diffs = [], []
    base = "all exemplars (main)"
    for k, D in R.items():
        rows.append(dict(version=k, dsd=M.domain_stats(D, MAIN), se=boot[k].std(ddof=1),
                         rho_main=spearmanr(D[iu], R[base][iu]).statistic, rho_vedb=spearmanr(D[iu], Rv[iu]).statistic,
                         rho_things=spearmanr(D[iu], Rt[iu]).statistic))
        if k != base:
            d = boot[k] - boot[base]
            p = min(1, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 2 / N_BOOT))
            diffs.append(dict(version=k, diff=rows[-1]["dsd"] - M.domain_stats(R[base], MAIN),
                              ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), p=p))
    pd.DataFrame(rows).to_csv(OUT / "repeated_views_dsd.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "repeated_views_diff.csv", index=False)
    c = pd.DataFrame(dict(category=MAIN, n_boxes=NB, n_videos=NV, boxes_per_video=NB / NV))
    c.to_csv(OUT / "repeated_views_counts.csv", index=False)
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(rows).round(3).to_string(index=False)); print(pd.DataFrame(diffs).round(3).to_string(index=False))
        print(c.describe().round(1).to_string())


if __name__ == "__main__":
    main()
