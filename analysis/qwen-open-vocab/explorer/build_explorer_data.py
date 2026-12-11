#!/usr/bin/env python3
"""Payload for the lab-internal Qwen + DINOv3 explorer (explorer/index.html).

Source: the BabyView rows of the bv_vedb embedding sample (build_bv_vedb_data.py, QOV_LABELS=renamed:
out/private/bv_vedb_renamed/sample_dinov3.npz), restricted to the 150-category main set
(data/included_categories_qwen_core.txt). That sample is random, up to 150 boxes per (age bin, category), all formats.

What is built:
  * Explorer crops: PER_BIN boxes per (category, age bin), random (seed 0), so 60 per category and about 9,000 crops.
  * Layouts: t-SNE and UMAP of the crops' DINOv3 vectors (L2-normalized, feature-wise z-scored on the dispersion pool
    below, PCA to 50 dimensions). Layout positions carry no metric meaning.
  * Category dispersion (exploratory, not a manuscript measure): CCN 2026 definitions on DINOv3. Per category, N_DISP
    random boxes from the full BabyView main-set sample (equal n, because kNN distance depends on n), Euclidean distance
    in the z-scored space. Global = mean distance to the category centroid; local = mean distance to the K nearest
    neighbors. Averaged over N_DRAWS draws.
  * Per category: frame prevalence (results/main_set_things27/prevalence.csv), depicted share of boxes
    (geometry.csv.gz, BabyView, summed over age bins) and THINGS-27 domain.
  * Frame context: a 288 x 512 thumbnail of each crop's frame and every Qwen box in that frame (boxes_index_renamed).

Outputs (private, family homes): OUT = /data2/j7yang/object-detection-offload/qwen_explorer/
  points.json  features.json  crops/<i>.jpg  frames/<j>.jpg
explorer/data is a symlink to OUT (git-ignored).

  python build_explorer_data.py [--per-bin 15] [--workers 32]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
QOV = HERE.parent
REPO = QOV.parents[1]
sys.path.insert(0, str(QOV)); sys.path.insert(0, str(REPO / "annotation" / "qwen_pilot"))

SAMPLE = QOV / "out" / "private" / "bv_vedb_renamed" / "sample_dinov3.npz"
GEOMETRY = QOV / "out" / "private" / "bv_vedb_renamed" / "geometry.csv.gz"
PREVALENCE = QOV / "results" / "main_set_things27" / "prevalence.csv"
EXCLUDE = {"glasses"}   # eyewear crops are mostly faces (identifiable); left out of the explorer (2026-12-11)
MAIN = [l.strip() for l in open(REPO / "data" / "included_categories_qwen_core.txt") if l.strip() and l.strip() not in EXCLUDE]
INDEX = Path("/ccn2b/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1/boxes_index_renamed.csv.gz")
FRAMES = Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps")
OUT = Path("/data2/j7yang/object-detection-offload/qwen_explorer")
AGE_BINS = ["<12 mo", "12-18 mo", "18-24 mo", "24+ mo"]
FORMATS = ["real", "toy", "drawing", "photo", "screen"]
N_DISP, N_DRAWS, K = 250, 10, 5
CROP_EDGE, FRAME_W = 128, 288
SEED = 0


def dispersion(Z: np.ndarray) -> tuple[float, float]:
    """CCN 2026 category metrics on one category's rows: (global, local kNN)."""
    g = float(np.linalg.norm(Z - Z.mean(0), axis=1).mean())
    sq = (Z * Z).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0))
    np.fill_diagonal(D, np.inf)
    loc = float(np.sort(D, axis=1)[:, :K].mean())
    return g, loc


def cut(job):
    """Crop thumbnails and one frame thumbnail for every explorer box in one frame."""
    frame_file, frame_out, boxes = job
    im = Image.open(frame_file).convert("RGB")
    for crop_out, (x0, y0, x1, y1) in boxes:
        c = im.crop((max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)))
        c.thumbnail((CROP_EDGE, CROP_EDGE), Image.LANCZOS)
        c.save(crop_out, quality=85)
    f = im.resize((FRAME_W, round(im.height * FRAME_W / im.width)), Image.LANCZOS)
    f.save(frame_out, quality=80)
    return im.width, im.height


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bin", type=int, default=15)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    z = np.load(SAMPLE, allow_pickle=True)
    keep = (z["dataset"] == "bv") & np.isin(z["category"], MAIN)
    rows = np.flatnonzero(keep)
    meta = pd.DataFrame({k: z[k][rows] for k in ("unit", "age_bin", "category", "format", "home", "video_id",
                                                  "frame_number")})
    meta["row"] = rows
    print(f"BabyView main-set sample: {len(meta):,} boxes, {meta.category.nunique()} categories")

    # ---- z-scoring and dispersion on an equal-n pool --------------------------------------------------------
    emb = z["emb"]
    def l2(X):
        X = X.astype(np.float32); return X / np.linalg.norm(X, axis=1, keepdims=True)
    draws = []
    for d in range(N_DRAWS):
        pick = np.concatenate([rng.choice(g.row.values, N_DISP, replace=False)
                               for _, g in meta.groupby("category", sort=True)])
        draws.append(pick)
    pool = l2(emb[np.unique(np.concatenate(draws))])
    mu, sd = pool.mean(0), pool.std(0) + 1e-8
    del pool
    gl = {c: [] for c in MAIN}; lo = {c: [] for c in MAIN}
    cat_of_row = pd.Series(meta.category.values, index=meta.row.values)
    for pick in draws:
        Zp = (l2(emb[pick]) - mu) / sd
        cats = cat_of_row.loc[pick].values
        for c in MAIN:
            g, l_ = dispersion(Zp[cats == c])
            gl[c].append(g); lo[c].append(l_)
    print("dispersion done")

    # ---- explorer crops ---------------------------------------------------------------------------------------
    sel = (meta.groupby(["category", "age_bin"], group_keys=False)
           .apply(lambda g: g.sample(min(len(g), a.per_bin), random_state=SEED)))
    sel = sel.sort_values(["category", "age_bin", "row"]).reset_index(drop=True)
    print(f"explorer crops: {len(sel):,}")
    X = (l2(emb[sel.row.values]) - mu) / sd
    bbox = z["bbox"][sel.row.values].astype(float)

    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    P = PCA(50, random_state=SEED).fit_transform(X)
    def unit(Y):
        Y = Y - Y.mean(0); return Y / np.abs(Y).max() * 100
    tsne = unit(TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(P))
    um = unit(umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(P))
    print("layouts done")

    # ---- ages, per-category tables ---------------------------------------------------------------------------
    from build_bv_vedb_data import age_table
    ages = age_table(sel.video_id.unique())
    sel["age_months"] = sel.video_id.map(ages).astype(float)
    prev = pd.read_csv(PREVALENCE, index_col=0)
    geo = pd.read_csv(GEOMETRY); geo = geo[geo.dataset == "bv"]
    geo["dep"] = geo.depicted_share * geo.boxes
    geo = geo.groupby("category")[["dep", "boxes"]].sum()
    dep_share = (geo.dep / geo.boxes).reindex(MAIN)
    domains = sorted(prev.loc[MAIN, "domain"].unique(), key=lambda d: (d == "other", d))

    # ---- crops + frames ----------------------------------------------------------------------------------------
    for sub in ("crops", "frames"):                 # start empty: no images left over from an earlier build
        if (OUT / sub).exists():
            shutil.rmtree(OUT / sub)
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    OUT.chmod(0o700)
    sel["frame_key"] = sel.video_id + "/" + sel.frame_number.astype(int).map("{:05d}".format)
    fkeys = list(dict.fromkeys(sel.frame_key))
    fidx = {k: j for j, k in enumerate(fkeys)}
    sel["frame_i"] = sel.frame_key.map(fidx)
    jobs = []
    for k, g in sel.groupby("frame_key", sort=False):
        jobs.append((str(FRAMES / f"{k}.jpg"), str(OUT / "frames" / f"{fidx[k]:05d}.jpg"),
                     [(str(OUT / "crops" / f"{i:05d}.jpg"), tuple(bbox[i])) for i in g.index]))
    with Pool(a.workers) as pool_:
        sizes = pool_.map(cut, jobs, chunksize=16)
    odd = [s for s in sizes if s != (512, 910)]
    if odd:
        print(f"WARNING: {len(odd)} frames not 512 x 910: {set(odd)}")
    print(f"cut {len(sel):,} crops from {len(fkeys):,} frames")

    # ---- every Qwen box in those frames ----------------------------------------------------------------------
    want = set(fkeys); ctx = {k: [] for k in fkeys}
    for ch in pd.read_csv(INDEX, chunksize=2_000_000, usecols=["video_id", "frame_number", "label_renamed", "format",
                                                                "xmin", "ymin", "xmax", "ymax"]):
        key = ch.video_id + "/" + ch.frame_number.map("{:05d}".format)
        ch = ch[key.isin(want) & ~ch.label_renamed.isin(EXCLUDE)]   # excluded categories are not drawn either
        for k, r in zip(key[ch.index], ch.itertuples(index=False)):
            ctx[k].append([str(r.label_renamed), FORMATS.index(r.format) if r.format in FORMATS else -1,
                           int(r.xmin), int(r.ymin), int(r.xmax), int(r.ymax)])
    print(f"frame context: {sum(map(len, ctx.values())):,} boxes")

    # ---- payload ----------------------------------------------------------------------------------------------
    children = sorted(sel.unit.unique())
    cat_i = {c: i for i, c in enumerate(MAIN)}
    r3 = lambda v: [round(float(x), 3) for x in v]
    D = {
        "n": len(sel),
        "categories": MAIN,
        "domains": domains,
        "cat_domain": [domains.index(prev.loc[c, "domain"]) for c in MAIN],
        "formats": FORMATS, "age_bins": AGE_BINS, "children": children,
        "frame_wh": [512, 910], "frame_thumb_w": FRAME_W,
        "points": {
            "cat": [cat_i[c] for c in sel.category],
            "fmt": [FORMATS.index(f) for f in sel.format],
            "child": [children.index(u) for u in sel.unit],
            "age_bin": [AGE_BINS.index(b) for b in sel.age_bin],
            "age": [round(v, 1) for v in sel.age_months],
            "home": [int(h) for h in sel.home],
            "frame": sel.frame_i.tolist(),
            "video": sel.video_id.tolist(),
            "fnum": sel.frame_number.astype(int).tolist(),
            "bbox": [[int(round(v)) for v in b] for b in bbox],
            "layouts": {"tsne": {"x": r3(tsne[:, 0]), "y": r3(tsne[:, 1])},
                        "umap": {"x": r3(um[:, 0]), "y": r3(um[:, 1])}},
        },
        "frame_boxes": [ctx[k] for k in fkeys],
        "category_metrics": {
            "global": r3([np.mean(gl[c]) for c in MAIN]),
            "local": r3([np.mean(lo[c]) for c in MAIN]),
            "prevalence": [float(prev.loc[c, "bv_all"]) for c in MAIN],
            "prevalence_real": [float(prev.loc[c, "bv_real"]) for c in MAIN],
            "depicted_share": r3(dep_share.values),
            "n_sample": [int((meta.category == c).sum()) for c in MAIN],
        },
        "meta": {
            "source": "Qwen3.8-27B open-vocabulary boxes (renamed labels), BabyView 2025.2, 150-category main set; "
                      "random sample from bv_vedb_renamed/sample_dinov3.npz",
            "model": "DINOv3 ViT-B/16 (pooler output) of the box crop",
            "per_bin": a.per_bin, "n_disp": N_DISP, "n_draws": N_DRAWS, "k": K, "seed": SEED,
        },
    }
    json.dump(D, open(OUT / "points.json", "w"), separators=(",", ":"))
    json.dump({"pca50": [r3(p) for p in P]}, open(OUT / "features.json", "w"), separators=(",", ":"))
    for f in ("points.json", "features.json"):
        print(f, f"{(OUT / f).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
