#!/usr/bin/env python3
"""Fig. 5A with visual referents: the five percentile RDMs (as in make_manuscript_figures.fig5a_rdms), and under them,
per CDI domain (rows, in RDM order) and dataset (columns), two montages of exemplars (2 x 2 images each).

  BabyView   the domain's two most typical categories: lowest mean DINOv3 RDM distance to the domain's other categories
  others     the category whose RDM row agrees MOST with BabyView's (Spearman over all other core categories), and the
             one that agrees LEAST, within the domain; the montage title gives that row agreement (rho)

Exemplars (candidates ranked by sharpness and box size, well-exposed first; full-bleed square tiles; LVIS boxes with
short side >= LVIS_MIN px): BabyView / VEDB crops from the Qwen stores (renamed labels; frames where Qwen found any person or face are
skipped; one box per video, spread over children; short side >= 48 px); THINGS images, LVIS box crops and ImageNet
images of the mapped items. Every candidate (all datasets) is screened with OpenCV YuNet (score >= 0.5 -> dropped).
Seeded.

Private (BabyView / VEDB frames): out/private/rdm_referents/{fig5a_rdm_referents.png,pdf, picks.csv, tiles/}
NOTE for publication: THINGS images are not licensed for reproduction (THINGSplus has CC0 images); check ImageNet/LVIS.
  QOV_LABELS=renamed /data/j7yang/anaconda3/bin/python make_rdm_referents.py [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QOV_LABELS", "renamed")
HERE = Path(__file__).resolve().parent
TALK = HERE.parent / "talk-figures" / "unr-2026"
sys.path.insert(0, str(TALK)); sys.path.insert(0, str(HERE))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

import make_manuscript_figures as M  # noqa: E402
import make_crossdataset_montages as XM  # noqa: E402
import make_talk_montages as TM  # noqa: E402

Q, ts = M.Q, M.ts
OUT = HERE / "out" / "private" / "rdm_referents"; TILES = OUT / "tiles"
KEYS = ["bv", "vedb", "lvis", "things", "imagenet"]
TILE, N, FACE_MIN, LVIS_MIN, DUP = 150, 4, 0.5, 64, 0.8
KEPT = []                                                  # (dataset, category, child unit, video) of every kept tile
YUNET_PY, YUNET = "/data/j7yang/venvs/qwen/bin/python", "/data/j7yang/models/yunet/face_detection_yunet_2023mar.onnx"


def faces(paths):
    """Max YuNet face score per image (1x and 2x), in the qwen venv (has OpenCV)."""
    code = f"""
import cv2, json, sys
det = cv2.FaceDetectorYN.create({YUNET!r}, "", (320, 320), score_threshold=0.3); out = []
for p in json.load(sys.stdin):
    im = cv2.imread(p); best = 0.0
    for s in (1, 2):
        x = cv2.resize(im, None, fx=s, fy=s) if s != 1 else im
        det.setInputSize((x.shape[1], x.shape[0])); _, f = det.detect(x)
        if f is not None and len(f): best = max(best, float(f[:, -1].max()))
    out.append(best)
print(json.dumps(out))"""
    r = subprocess.run([YUNET_PY, "-c", code], input=json.dumps([str(p) for p in paths]), capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def window(im, x0, y0, x1, y1, pad=0.05):
    """Square window around a box (slides to stay inside the image, capped at its short side): full-bleed tile."""
    sz = min(max(x1 - x0, y1 - y0) * (1 + 2 * pad), im.width, im.height)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L = int(min(max(cx - sz / 2, 0), im.width - sz)); T = int(min(max(cy - sz / 2, 0), im.height - sz))
    return im.crop((L, T, L + int(sz), T + int(sz))).resize((TILE, TILE), Image.LANCZOS)


def fill(im):
    """Centre square crop of a whole image (THINGS, ImageNet): full-bleed tile, no padding."""
    sz = min(im.size); L, T = (im.width - sz) // 2, (im.height - sz) // 2
    return im.crop((L, T, L + sz, T + sz)).resize((TILE, TILE), Image.LANCZOS)


def quality(t):
    g = np.asarray(t.convert("L"), dtype=float)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return lap.var(), g.mean()


def best(key, cat, tiles, sizes=None, units=None):
    """Rank candidates by sharpness (+ box size when given), well-exposed first (mean grey 55-215); keep the top N that
    YuNet finds no face in. Returns (tiles, n face-flagged)."""
    if not tiles:
        return [], 0
    q = np.array([quality(t) for t in tiles])
    score = rankdata(q[:, 0]) + (2 * rankdata(sizes) if sizes is not None else 0) + 1e4 * ((q[:, 1] >= 55) & (q[:, 1] <= 215))
    paths, us = [], []
    for j, i in enumerate(np.argsort(-score)):
        pth = TILES / f"{key}_{cat}_{j}_n{N}.jpg"; tiles[i].save(pth, quality=92); paths.append(pth)
        us.append(units[i] if units is not None else (None, j))
    sc = faces(paths)
    keep, sig, seen = [], [], set()
    for pth, x, (u, v) in zip(paths, sc, us):           # face-free, one per child and per video, no near-duplicates
        if x >= FACE_MIN or len(keep) == N or u in seen or v in seen:
            continue
        im = Image.open(pth); v_ = np.asarray(im.convert("L").resize((24, 24)), dtype=float).ravel()
        v_ = (v_ - v_.mean()) / (v_.std() + 1e-6)
        if any(float(v_ @ w_) / len(v_) > DUP for w_ in sig):
            continue
        keep.append(im); sig.append(v_); seen |= {u, v} - {None}; KEPT.append((key, cat, u, v))
    return keep, int(sum(x >= FACE_MIN for x in sc))


def candidates(key, cat, src, rng, k):
    """k candidate tiles (and box sizes) for one category in one dataset."""
    tiles, sizes, units = [], [], []
    if key in ("bv", "vedb"):
        g = src[key]; g = g[(g.category == cat) & (g.side >= TM.MIN_SIDE)]
        for r in TM.pick(g, k, rng).itertuples():
            if (str(r.video_id), str(r.frame_number)) in TM.EXCLUDE:
                continue
            try:
                tiles.append(window(Image.open(TM.FRAMES[key](r.video_id, r.frame_number)).convert("RGB"),
                                    r.xmin, r.ymin, r.xmax, r.ymax)); sizes.append(r.side)
                vid = str(r.video_id)                                  # child = BabyView subject id; VEDB: session
                units.append((("child", vid[:9]) if key == "bv" else ("child", vid), ("video", vid)))
            except Exception:
                continue
        return tiles, sizes, units
    if key == "lvis":
        c = src["lvis_crops"]; c = c[c.category_id.isin(set(src["ml"][src["ml"].category == cat].id))]
        c = c[np.minimum(c.xmax - c.xmin, c.ymax - c.ymin) >= LVIS_MIN]
        for r in c.sample(min(k, len(c)), random_state=int(rng.integers(1 << 30))).itertuples():
            try:
                tiles.append(window(Image.open(r.path).convert("RGB"), r.xmin, r.ymin, r.xmax, r.ymax))
                sizes.append(min(r.xmax - r.xmin, r.ymax - r.ymin))
            except Exception:
                continue
        return tiles, sizes, None
    if key == "things":
        files = [f for i in src["mt"][src["mt"].category == cat].id for f in sorted((XM.THINGS_IMG / i).glob("*.jpg"))]
    else:
        files = [f for w in src["mi"][src["mi"].category == cat].id for f in XM.imagenet_files().get(w, [])[:300]]
    for f in [files[j] for j in rng.choice(len(files), min(k, len(files)), replace=False)] if files else []:
        try:
            tiles.append(fill(Image.open(f).convert("RGB")))
        except Exception:
            continue
    return tiles, None, None


def montage(ims):
    """N = 4: 2 x 2; otherwise one row of N."""
    cols = 2 if N == 4 else N; rows_ = (N + cols - 1) // cols
    m = Image.new("RGB", (cols * TILE + 4 * (cols - 1), rows_ * TILE + 4 * (rows_ - 1)), (255, 255, 255))
    for k, im in enumerate(ims[:N]):
        m.paste(im.resize((TILE, TILE)), ((k % cols) * (TILE + 4), (k // cols) * (TILE + 4)))
    return m


def sources(cats):
    data = {}
    for key in ("bv", "vedb"):
        ix = TM.load(key); data[key] = ix[ix.category.isin(cats)]
    mt, ml, mi = (pd.read_csv(HERE / "mapping" / f"map_{d}.csv") for d in ("things", "lvis", "imagenet"))
    old = pd.read_csv(XM.CD_MAP / "lvis_crop_manifest.csv").merge(
        pd.read_csv(XM.CD_MAP / "lvis_crop_metadata.csv.gz", usecols=["crop_id", "category_id"]), left_on="image_id", right_on="crop_id")
    crops = old[["category_id", "path", "xmin", "ymin", "xmax", "ymax"]]
    ex = XM.XD / "lvis_extra_crops_sample.npz"
    if ex.exists():
        ex = np.load(ex, allow_pickle=True); b = ex["bbox"]
        crops = pd.concat([crops, pd.DataFrame({"category_id": ex["category_id"], "path": ex["path"], "xmin": b[:, 0],
                                                "ymin": b[:, 1], "xmax": b[:, 2], "ymax": b[:, 3]})])
    return dict(data, lvis_crops=crops, mt=mt, ml=ml, mi=mi)


def setup():
    T = Q.tables()
    z = np.load(HERE / f"out/crossdataset_renamed{M._T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    order = Q._rdm_order(T); n = len(order)
    R = {k: Q.rdm(T[k], order) for k in KEYS}
    doms = [Q.DDOM[c] for c in order]
    starts = [0] + [i for i in range(1, n) if doms[i] != doms[i - 1]]; ends = starts[1:] + [n]
    agree = {k: np.array([spearmanr(np.delete(R[k][i], i), np.delete(R["bv"][i], i)).statistic for i in range(n)])
             for k in KEYS[1:]}
    return order, R, doms, starts, ends, agree


def draw_rdms(fig, R, doms, starts, ends, x0, w, gap, yr, top_h, H):
    n = len(doms); iu = np.triu_indices(n, 1)
    axs = [fig.add_axes([x0 + i * (w + gap), yr + 0.06 * top_h / H, w, 0.78 * top_h / H]) for i in range(5)]
    for ax, k in zip(axs, KEYS):
        im = ax.imshow(Q._pct(R[k]), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        Q._blocks(ax, starts, lw=0.6)
        ax.set_title({"bv": "BabyView (child)", "vedb": "VEDB (adult)"}.get(k, M.L[k]), fontsize=12, fontweight="bold",
                     color=M.C[k], pad=18)
        if k != "bv":
            ax.text(0.5, 1.01, f"ρ with BabyView = {spearmanr(R[k][iu], R['bv'][iu]).statistic:.2f}", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=9.5, color=ts.MUTED)
    ax0 = axs[0]; mids = [(a_ + b_ - 1) / 2 for a_, b_ in zip(starts, ends)]; ys = list(mids); g_ = n * 0.07
    for _ in range(50):
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < g_:
                ys[i] = ys[i - 1] + g_
        if ys[-1] > n - 1:
            ys = [y_ - (ys[-1] - (n - 1)) for y_ in ys]
    for a_, m_, y_ in zip(starts, mids, ys):
        d_ = doms[a_]
        ax0.annotate(M.DL.get(d_, d_), xy=(-0.5, m_), xytext=(-n * 0.08, y_), ha="right", va="center", fontsize=9,
                     color=M.DC.get(d_, M.DC["other"]), fontweight="bold", annotation_clip=False,
                     arrowprops=dict(arrowstyle="-", color=M.DC.get(d_, M.DC["other"]), lw=0.7, shrinkA=1, shrinkB=0))
    cax = fig.add_axes([x0 + 5 * (w + gap), yr + 0.2 * top_h / H, 0.008, 0.5 * top_h / H])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 1]); cb.ax.set_yticklabels(["0", "100"], fontsize=8); cb.outline.set_visible(False)
    cax.set_title("dissimilarity\npercentile", fontsize=8, loc="left")


def main_one(a):
    """One category per domain, the same in every dataset: BabyView's most typical category in the domain (lowest mean
    within-domain RDM distance) for which every dataset gives N face-free exemplars; under each montage, that category's
    RDM-row agreement with BabyView."""
    global N
    N = a.n; tag = "_one" + ("" if N == 4 else f"_n{N}") + ("_picked" if a.cats else "")
    TILES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    order, R, doms, starts, ends, agree = setup()
    src = sources(set(order))
    picks, mont = [], {}
    for s, e in zip(starts, ends):
        d = doms[s]; idx = np.arange(s, e)
        typ = R["bv"][np.ix_(idx, idx)].sum(1) / max(len(idx) - 1, 1)
        want = [i for i in idx if order[i] in a.cats.split(",")]
        for rank, i in enumerate(want + [i for i in idx[np.argsort(typ)] if i not in want]):
            c = order[i]; got, nf = {}, 0
            for k in KEYS:
                tiles, sizes, units = candidates(k, c, src, rng, N * 8)
                ims, f = best(k, c, tiles, sizes, units); nf += f
                if len(ims) < N:
                    break
                got[k] = ims
            if len(got) == len(KEYS):
                break
            print(f"  {d}: skip {c} ({len(got)} datasets complete)", flush=True)
        for k in KEYS:
            mont[(d, k)] = montage(got[k])
        picks.append(dict(domain=d, category=c, typicality_rank=int(np.where(idx[np.argsort(typ)] == i)[0][0]), face_dropped=nf,
                          **{f"rho_{k}": agree[k][i] for k in KEYS[1:]}))
        print(f"{d:16s} {c}", flush=True)
    P = pd.DataFrame(picks); P.to_csv(OUT / f"picks{tag}.csv", index=False)
    K = pd.DataFrame([k for k in KEPT if k[2] is not None and (k[0], k[1]) in set(zip(["bv"] * len(P), P.category)) |
                      set(zip(["vedb"] * len(P), P.category))], columns=["dataset", "category", "child", "video"])
    K.to_csv(OUT / f"tile_sources{tag}.csv", index=False)
    print(K.groupby(["dataset", "category"]).agg(n=("video", "size"), children=("child", "nunique"), videos=("video", "nunique")).to_string())

    rows = list(P.domain)
    W, top_h = 15.0, 3.9
    w = 0.158; x0 = 0.115; gap = 0.012
    cols = 2 if N == 4 else N; rows_ = (N + cols - 1) // cols
    mw_in = W * w; row_h = mw_in * rows_ / cols + 0.32
    H = top_h + 0.15 + row_h * len(rows)
    fig = plt.figure(figsize=(W, H)); yr = 1 - top_h / H
    draw_rdms(fig, R, doms, starts, ends, x0, w, gap, yr, top_h, H)
    mh = (row_h - 0.32) / H
    for j, r in enumerate(P.itertuples()):
        d = r.domain; col = M.DC.get(d, M.DC["other"])
        y = yr - (0.15 + row_h * (j + 1)) / H + 0.26 / H
        fig.text(x0 - 0.014, y + mh / 2 + 0.1 / H, M.DL.get(d, d), ha="right", va="bottom", fontsize=9.5, color=col)
        fig.text(x0 - 0.014, y + mh / 2 - 0.02 / H, r.category, ha="right", va="top", fontsize=11, color="#1F1F1F",
                 fontweight="bold")
        fig.patches.append(plt.Rectangle((x0 - 0.009, y), 0.0035, mh, transform=fig.transFigure, color=col, lw=0))
        for i, k in enumerate(KEYS):
            ax = fig.add_axes([x0 + i * (w + gap), y, w, mh])
            ax.imshow(mont[(d, k)]); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if k != "bv":
                ax.text(0.5, -0.03, f"row ρ = {getattr(r, 'rho_' + k):.2f}",
                        transform=ax.transAxes, ha="center", va="top", fontsize=8, color=ts.MUTED)
    ts.bolden(fig, ts.TEXT_SCALE)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5a_rdm_referents{tag}.{ext}", bbox_inches="tight", pad_inches=0.08, dpi=200)
    print("wrote", OUT / f"fig5a_rdm_referents{tag}.png", "| face-flagged tiles dropped:", int(P.face_dropped.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=4, help="images per montage (4: 2 x 2; else one row)")
    ap.add_argument("--one", action="store_true", help="one category per domain, shown in every dataset")
    ap.add_argument("--cats", default="", help="with --one: comma list of categories to use (one per domain; others automatic)")
    a = ap.parse_args()
    if a.one:
        return main_one(a)
    global N
    N = a.n; tag = "" if N == 4 else f"_n{N}"
    TILES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    T = Q.tables()
    z = np.load(HERE / f"out/crossdataset_renamed{M._T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    order = Q._rdm_order(T); n = len(order); iu = np.triu_indices(n, 1)
    R = {k: Q.rdm(T[k], order) for k in KEYS}
    doms = [Q.DDOM[c] for c in order]
    starts = [0] + [i for i in range(1, n) if doms[i] != doms[i - 1]]; ends = starts[1:] + [n]
    # row agreement with BabyView
    agree = {k: np.array([spearmanr(np.delete(R[k][i], i), np.delete(R["bv"][i], i)).statistic for i in range(n)])
             for k in KEYS[1:]}
    picks = []
    for s, e in zip(starts, ends):
        d = doms[s]; idx = np.arange(s, e)
        sub = R["bv"][np.ix_(idx, idx)]; typ = sub.sum(1) / max(len(idx) - 1, 1)
        for rank, i in enumerate(idx[np.argsort(typ)][:2]):
            picks.append(dict(domain=d, dataset="bv", slot=rank, category=order[i], rho=np.nan, why="typical"))
        for k in KEYS[1:]:
            r = agree[k][idx]
            picks.append(dict(domain=d, dataset=k, slot=0, category=order[idx[np.argmax(r)]], rho=r.max(), why="most like BV"))
            picks.append(dict(domain=d, dataset=k, slot=1, category=order[idx[np.argmin(r)]], rho=r.min(), why="least like BV"))
    P = pd.DataFrame(picks)
    # images
    need = set(P[P.dataset.isin(["bv", "vedb"])].category)
    data = {}
    for key in ("bv", "vedb"):
        ix = TM.load(key); data[key] = ix[ix.category.isin(need)]
    mt, ml, mi = (pd.read_csv(HERE / "mapping" / f"map_{d}.csv") for d in ("things", "lvis", "imagenet"))
    old = pd.read_csv(XM.CD_MAP / "lvis_crop_manifest.csv").merge(
        pd.read_csv(XM.CD_MAP / "lvis_crop_metadata.csv.gz", usecols=["crop_id", "category_id"]), left_on="image_id", right_on="crop_id")
    crops = old[["category_id", "path", "xmin", "ymin", "xmax", "ymax"]]
    ex = XM.XD / "lvis_extra_crops_sample.npz"
    if ex.exists():
        ex = np.load(ex, allow_pickle=True); b = ex["bbox"]
        crops = pd.concat([crops, pd.DataFrame({"category_id": ex["category_id"], "path": ex["path"], "xmin": b[:, 0],
                                                "ymin": b[:, 1], "xmax": b[:, 2], "ymax": b[:, 3]})])
    src = dict(data, lvis_crops=crops, mt=mt, ml=ml, mi=mi)
    mont, dropped = {}, []
    for r in P.itertuples():
        tiles, sizes, units = candidates(r.dataset, r.category, src, rng, N * 8)
        ims, nf = best(r.dataset, r.category, tiles, sizes, units); dropped.append(nf)
        mont[(r.domain, r.dataset, r.slot)] = montage(ims)
        print(f"{r.domain:16s} {r.dataset:9s} {r.category:16s} {len(ims)} images", flush=True)
    P["face_dropped"] = dropped
    P.to_csv(OUT / f"picks{tag}.csv", index=False)

    # figure: RDMs on top, referent grid below
    rows = [doms[s] for s in starts]
    W, top_h = 15.0, 3.9
    cols = 2 if N == 4 else N; rows_ = (N + cols - 1) // cols
    mw_in = W * ((0.158 - 0.006) / 2); row_h = mw_in * rows_ / cols + 0.42      # montage height (in) + titles
    H = top_h + 0.25 + row_h * len(rows)
    fig = plt.figure(figsize=(W, H))
    w = 0.158; x0 = 0.115; gap = 0.012
    yr = 1 - top_h / H
    axs = [fig.add_axes([x0 + i * (w + gap), yr + 0.06 * top_h / H, w, 0.78 * top_h / H]) for i in range(5)]
    for ax, k in zip(axs, KEYS):
        im = ax.imshow(Q._pct(R[k]), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        Q._blocks(ax, starts, lw=0.6)
        ax.set_title({"bv": "BabyView (child)", "vedb": "VEDB (adult)"}.get(k, M.L[k]), fontsize=12, fontweight="bold",
                     color=M.C[k], pad=18)
        if k != "bv":
            ax.text(0.5, 1.01, f"ρ with BabyView = {spearmanr(R[k][iu], R['bv'][iu]).statistic:.2f}", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=9.5, color=ts.MUTED)
    ax0 = axs[0]; mids = [(a_ + b_ - 1) / 2 for a_, b_ in zip(starts, ends)]; ys = list(mids); g_ = n * 0.07
    for _ in range(50):                                                   # domain labels, as in Fig. 5A
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < g_:
                ys[i] = ys[i - 1] + g_
        if ys[-1] > n - 1:
            ys = [y_ - (ys[-1] - (n - 1)) for y_ in ys]
    for a_, m_, y_ in zip(starts, mids, ys):
        d_ = doms[a_]
        ax0.annotate(M.DL.get(d_, d_), xy=(-0.5, m_), xytext=(-n * 0.08, y_), ha="right", va="center", fontsize=9,
                     color=M.DC.get(d_, M.DC["other"]), fontweight="bold", annotation_clip=False,
                     arrowprops=dict(arrowstyle="-", color=M.DC.get(d_, M.DC["other"]), lw=0.7, shrinkA=1, shrinkB=0))
    cax = fig.add_axes([x0 + 5 * (w + gap), yr + 0.2 * top_h / H, 0.008, 0.5 * top_h / H])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 1]); cb.ax.set_yticklabels(["0", "100"], fontsize=8); cb.outline.set_visible(False)
    cax.set_title("dissimilarity\npercentile", fontsize=8, loc="left")
    # column notes
    yh = yr - 0.02 / H
    for i, k in enumerate(KEYS):
        fig.text(x0 + i * (w + gap) + w / 2, yh, "two typical categories" if k == "bv" else "most  |  least like BabyView",
                 ha="center", va="center", fontsize=9, color=ts.MUTED)
    mw = (w - 0.006) / 2; mh = (row_h - 0.42) / H
    for j, d in enumerate(rows):
        y = yr - (0.25 + row_h * (j + 1)) / H + 0.05 / H
        fig.text(x0 - 0.014, y + mh / 2, M.DL.get(d, d), ha="right", va="center", fontsize=9.5,
                 color=M.DC.get(d, M.DC["other"]))
        fig.patches.append(plt.Rectangle((x0 - 0.009, y), 0.0035, mh, transform=fig.transFigure, color=M.DC.get(d, M.DC["other"]),
                                         lw=0))
        for i, k in enumerate(KEYS):
            for s in (0, 1):
                ax = fig.add_axes([x0 + i * (w + gap) + s * (mw + 0.006), y, mw, mh])
                ax.imshow(mont[(d, k, s)]); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                r = P[(P.domain == d) & (P.dataset == k) & (P.slot == s)].iloc[0]
                ax.text(0.5, 1.03, r.category, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
                        color="#1F1F1F")
                if k != "bv":
                    ax.text(0.5, -0.04, f"ρ {r.rho:.2f}".replace("0.", "."), transform=ax.transAxes, ha="center",
                            va="top", fontsize=7.5, color=ts.MUTED)
    ts.bolden(fig, ts.TEXT_SCALE)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5a_rdm_referents{tag}.{ext}", bbox_inches="tight", pad_inches=0.08, dpi=200)
    print("wrote", OUT / f"fig5a_rdm_referents{tag}.png", "| face-flagged tiles dropped:", int(P.face_dropped.sum()))


if __name__ == "__main__":
    main()
