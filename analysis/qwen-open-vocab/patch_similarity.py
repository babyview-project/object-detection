#!/usr/bin/env python3
"""Exploratory: how much of the background do the image embeddings carry? Patch-token similarity maps (2026-12-01).

The manuscript embeddings are pooled vectors (DINOv3 ViT-B/16 pooler_output = final-norm CLS token; CLIP ViT-B/32
get_image_features = projected CLS). This script reruns both models on a small sample and keeps the patch tokens, then
asks where in the image the pooled vector "looks like":

  CLS-patch map    cosine between the pooled embedding and every patch token (CLIP: patch tokens put through the same
                   post-layernorm + visual projection as the CLS, so both live in the 512-d embedding space)
  query-patch map  cosine between one patch (box center for full frames, image center otherwise) and every patch
  PCA map          first three principal components of the image's own DINOv3 patch tokens as RGB

Each model sees its own input, so maps are drawn on that input: DINOv3 squashes the image to 224 x 224 (14 x 14 patches);
CLIP resizes the short side to 224 and center-crops (7 x 7 patches; it never sees the sides of a wide frame).

Sample (seeded): per dataset, a main-set category drawn uniformly, then one image of it.
  BabyView, VEDB (adults), LVIS val: a box of that category covering 4-40% of the frame; two views per box, the full frame
                                     and the exact box crop (the crop is what the manuscript embeds)
  THINGS, ImageNet val:              a whole image of a concept / class mapped to that category (as embedded)
Summary measures (from the CLS-patch maps):
  in-box - out-of-box   full frames only: mean cosine over patches >= 50% inside the box minus patches fully outside
  interior - border     every view: mean cosine over interior patches minus the outer ring (1/7 of the side, ~49% of area)

  CUDA_VISIBLE_DEVICES=2 /data/j7yang/venvs/qwen/bin/python patch_similarity.py extract [--n 300 --n-viz 6]
  /data/j7yang/anaconda3/bin/python patch_similarity.py plot
Outputs (private: BabyView frames): out/private/patch_similarity/{tokens.npz, samples.csv, summary.csv,
  maps_<dataset>.png, overview.png, summary.png}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "out" / "private" / "patch_similarity"
MAIN_SET = REPO / "data" / "included_categories_qwen_core.txt"
BV_STORE = Path("/ccn2b/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1/boxes_index_renamed.csv.gz")
BV_FRAMES = Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps")
VEDB_STORE = Path("/data2/dataset/babyview/related_data/vedb_1612/qwen3.8-27b_setupB_t1_pixbv_adults/boxes_index_renamed.csv.gz")
VEDB_FRAMES = Path("/ccn2a/dataset/babyview/related_data/vedb_1612/extracted_frames_1fps_adults")
LVIS = Path("/data2/j7yang/lvis")
THINGS = Path("/data2/dataset/babyview/related_data/things/object_images")
IMAGENET_VAL = Path("/data2/j7yang/imagenet-1k/extracted/val")
CLIP_MODEL = "openai/clip-vit-base-patch32"
DINO_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DATASETS = ["bv", "vedb", "lvis", "things", "imagenet"]
BOXED = {"bv", "vedb", "lvis"}
AREA = (0.04, 0.40)
DINO_G, CLIP_G = 14, 7


def main_set() -> list[str]:
    return [l.strip() for l in open(MAIN_SET) if l.strip() and l.strip() not in {"person", "people"}]


# ---------------------------------------------------------------- sampling: candidate rows (path, category, box or None)
def candidates(ds: str, cats: list[str], rng) -> pd.DataFrame:
    if ds in ("bv", "vedb"):
        store = BV_STORE if ds == "bv" else VEDB_STORE
        b = pd.read_csv(store, usecols=["image_id", "video_id", "frame_number", "label_renamed", "xmin", "ymin", "xmax", "ymax"])
        b = b[b.label_renamed.isin(cats)].rename(columns={"label_renamed": "category"})
        if ds == "bv":
            b["path"] = [str(BV_FRAMES / v / f"{f:05d}.jpg") for v, f in zip(b.video_id, b.frame_number)]
        else:
            b["path"] = [str(VEDB_FRAMES / v / f"{f:08d}.jpg") for v, f in zip(b.video_id, b.frame_number)]
        return b[["path", "category", "xmin", "ymin", "xmax", "ymax"]]
    if ds == "lvis":
        mp = pd.read_csv(HERE / "mapping" / "map_lvis.csv")
        mp = mp[mp.category.isin(cats)]
        cat_of = dict(zip(mp.id, mp.category))
        d = json.load(open(LVIS / "annotations" / "lvis_v1_val.json"))
        img = {i["id"]: i for i in d["images"]}
        rows = []
        for a in d["annotations"]:
            if a["category_id"] in cat_of:
                i = img[a["image_id"]]; x, y, w, h = a["bbox"]
                if AREA[0] <= w * h / (i["width"] * i["height"]) <= AREA[1]:
                    f = i["coco_url"].split("/")[-2:]
                    rows.append((str(LVIS / "extracted" / f[0] / f[1]), cat_of[a["category_id"]], x, y, x + w, y + h))
        return pd.DataFrame(rows, columns=["path", "category", "xmin", "ymin", "xmax", "ymax"])
    if ds == "things":
        mp = pd.read_csv(HERE / "mapping" / "map_things.csv")
        mp = mp[mp.category.isin(cats)]
        rows = [(str(p), c) for i, c in zip(mp.id, mp.category) for p in sorted((THINGS / i).glob("*.jpg"))]
        return pd.DataFrame(rows, columns=["path", "category"])
    if ds == "imagenet":
        mp = pd.read_csv(HERE / "mapping" / "map_imagenet.csv")
        cat_of = dict(zip(mp.id, mp.category))
        rows = [(str(p), cat_of.get(p.stem.rsplit("_", 1)[1])) for p in sorted(IMAGENET_VAL.glob("*.JPEG"))]
        d = pd.DataFrame(rows, columns=["path", "category"])
        return d[d.category.isin(cats)]
    raise ValueError(ds)


def draw(ds: str, cats: list[str], n: int, seed: int) -> list[dict]:
    """n samples: category uniform over those present, then a random row; boxed datasets checked for box area."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    C = candidates(ds, cats, rng)
    by_cat = {c: g for c, g in C.groupby("category")}
    names = sorted(by_cat)
    out, seen, tries = [], set(), 0
    while len(out) < n and tries < n * 50:
        tries += 1
        g = by_cat[names[rng.integers(len(names))]]
        r = g.iloc[rng.integers(len(g))]
        if r.path in seen or not os.path.exists(r.path):
            continue
        s = dict(dataset=ds, category=r.category, path=r.path)
        if ds in BOXED:
            W, H = Image.open(r.path).size
            frac = (r.xmax - r.xmin) * (r.ymax - r.ymin) / (W * H)
            if not AREA[0] <= frac <= AREA[1]:
                continue
            s.update(W=W, H=H, xmin=r.xmin, ymin=r.ymin, xmax=r.xmax, ymax=r.ymax, area_frac=frac)
        seen.add(r.path); out.append(s)
    print(f"{ds}: {len(out)} samples from {len(names)} categories ({len(C):,} candidates)", flush=True)
    return out


# ---------------------------------------------------------------- model inputs (geometry reproduced so boxes line up)
def dino_view(im):
    from PIL import Image
    return im.resize((224, 224), Image.BILINEAR)


def clip_view(im):
    from PIL import Image
    W, H = im.size; s = 224 / min(W, H)
    w, h = max(224, round(W * s)), max(224, round(H * s))
    r = im.resize((w, h), Image.BICUBIC)
    L, T = (w - 224) // 2, (h - 224) // 2
    return r.crop((L, T, L + 224, T + 224))


def box_in_dino(b, W, H):
    return [b[0] * 224 / W, b[1] * 224 / H, b[2] * 224 / W, b[3] * 224 / H]


def box_in_clip(b, W, H):
    s = 224 / min(W, H); w, h = max(224, round(W * s)), max(224, round(H * s))
    L, T = (w - 224) // 2, (h - 224) // 2
    return [b[0] * s - L, b[1] * s - T, b[2] * s - L, b[3] * s - T]


def extract(args):
    os.environ.setdefault("HF_HOME", "/ccn2/u/khaiaw/.cache/huggingface")
    import torch
    from PIL import Image
    from transformers import AutoModel, CLIPModel
    dev = "cuda:0"
    cats = main_set()
    S = [s for i, ds in enumerate(DATASETS) for s in draw(ds, cats, args.n, args.seed + i)]
    dino = AutoModel.from_pretrained(DINO_MODEL, attn_implementation="sdpa").to(dev).eval()
    clip = CLIPModel.from_pretrained(CLIP_MODEL, attn_implementation="sdpa").to(dev).eval()
    nreg = dino.config.num_register_tokens
    DM, DS = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    CM, CS = np.array([0.48145466, 0.4578275, 0.40821073]), np.array([0.26862954, 0.26130258, 0.27577711])

    def tens(ims, m, sd):
        x = np.stack([(np.asarray(i, np.float32) / 255 - m) / sd for i in ims]).transpose(0, 3, 1, 2)
        return torch.tensor(x, dtype=torch.float32, device=dev)

    rows, viz = [], {}
    views = []                                         # (sample idx, view name, PIL image, box or None)
    for k, s in enumerate(S):
        im = Image.open(s["path"]).convert("RGB")
        if s["dataset"] in BOXED:
            b = (s["xmin"], s["ymin"], s["xmax"], s["ymax"])
            views.append((k, "full", im, b))
            views.append((k, "crop", im.crop(tuple(int(round(v)) for v in b)), None))
        else:
            views.append((k, "full", im, None))
    print(f"{len(S)} samples, {len(views)} views", flush=True)
    n_viz = {ds: 0 for ds in DATASETS}
    viz_keys = set()
    for k, s in enumerate(S):
        if n_viz[s["dataset"]] < args.n_viz:
            viz_keys.add(k); n_viz[s["dataset"]] += 1
    for st in range(0, len(views), args.batch):
        chunk = views[st:st + args.batch]
        dv = [dino_view(v[2]) for v in chunk]; cv = [clip_view(v[2]) for v in chunk]
        with torch.inference_mode():
            o = dino(pixel_values=tens(dv, DM, DS))
            assert torch.allclose(o.pooler_output, o.last_hidden_state[:, 0], atol=1e-4)
            d_cls = o.pooler_output; d_pat = o.last_hidden_state[:, 1 + nreg:]
            vo = clip.vision_model(pixel_values=tens(cv, CM, CS))
            c_cls = clip.visual_projection(vo.pooler_output)
            c_pat = clip.visual_projection(clip.vision_model.post_layernorm(vo.last_hidden_state[:, 1:]))
            nz = lambda x: torch.nn.functional.normalize(x.float(), dim=-1)
            d_map = torch.einsum("bd,bpd->bp", nz(d_cls), nz(d_pat)).cpu().numpy()
            c_map = torch.einsum("bd,bpd->bp", nz(c_cls), nz(c_pat)).cpu().numpy()
        for j, (k, vname, im, b) in enumerate(chunk):
            s = S[k]
            r = dict(sample=k, view=vname, **{c: s.get(c) for c in ("dataset", "category", "path", "area_frac")},
                     dino_map=d_map[j].round(5).tolist(), clip_map=c_map[j].round(5).tolist())
            if b is not None:
                r["dino_box"] = [round(v, 2) for v in box_in_dino(b, *im.size)]
                r["clip_box"] = [round(v, 2) for v in box_in_clip(b, *im.size)]
            rows.append(r)
            if k in viz_keys:
                key = f"{k}_{vname}"
                viz[f"{key}_dino_img"] = np.asarray(dv[j], np.uint8)
                viz[f"{key}_clip_img"] = np.asarray(cv[j], np.uint8)
                viz[f"{key}_dino_tok"] = d_pat[j].float().cpu().numpy().astype(np.float16)
                viz[f"{key}_clip_tok"] = c_pat[j].float().cpu().numpy().astype(np.float16)
        print(f"  {st + len(chunk)}/{len(views)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(OUT / "samples.jsonl", orient="records", lines=True)
    np.savez_compressed(OUT / "tokens.npz", **viz)
    print(f"wrote {OUT}/samples.jsonl ({len(rows)} views) and tokens.npz ({len(viz_keys)} viz samples)")


# ---------------------------------------------------------------- summary measures
def coverage(box, g):
    """share of each of the g x g patches (224 px input) covered by the box."""
    p = 224 / g; e = np.arange(g + 1) * p
    x0, y0, x1, y1 = box
    cx = np.clip(np.minimum(e[1:], x1) - np.maximum(e[:-1], x0), 0, None) / p
    cy = np.clip(np.minimum(e[1:], y1) - np.maximum(e[:-1], y0), 0, None) / p
    return np.outer(cy, cx)


def ring(g):
    w = g // 7                                         # 2 patches for DINOv3 (14), 1 for CLIP (7)
    m = np.ones((g, g), bool); m[w:g - w, w:g - w] = False
    return m


def measures(R: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in R.itertuples():
        for model, g in (("dinov3", DINO_G), ("clip", CLIP_G)):
            M = np.asarray(getattr(r, f"{model.replace('v3', '')}_map")).reshape(g, g)
            rg = ring(g)
            d = dict(dataset=r.dataset, view=r.view, sample=r.sample, category=r.category, model=model,
                     mean_cos=M.mean(), interior_minus_border=M[~rg].mean() - M[rg].mean(), in_minus_out=np.nan)
            box = getattr(r, f"{model.replace('v3', '')}_box")
            if isinstance(box, list):
                cov = coverage(box, g)
                if (cov >= .5).any() and (cov == 0).any():
                    d["in_minus_out"] = M[cov >= .5].mean() - M[cov == 0].mean()
            out.append(d)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- plots
def pca_rgb(tok, g):
    X = tok.astype(np.float64); X = X - X.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:3].T
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    return np.clip((P - lo) / (hi - lo + 1e-9), 0, 1).reshape(g, g, 3)


def qmap(tok, q):
    T = tok.astype(np.float64); T /= np.linalg.norm(T, axis=1, keepdims=True)
    return T @ T[q]


def query_patch(box, g):
    if box is None:
        return (g // 2) * g + g // 2, (g // 2, g // 2)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    i, j = int(np.clip(cy // (224 / g), 0, g - 1)), int(np.clip(cx // (224 / g), 0, g - 1))
    return i * g + j, (i, j)


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    sys.path.insert(0, str(HERE))
    import fig_style as FS
    FS.apply(base=8)
    R = pd.read_json(OUT / "samples.jsonl", lines=True)
    R["dino_box"] = R.get("dino_box", pd.Series([None] * len(R))).where(R.view == "full", None)
    R["clip_box"] = R.get("clip_box", pd.Series([None] * len(R))).where(R.view == "full", None)
    Z = np.load(OUT / "tokens.npz")
    viz = sorted({int(k.split("_")[0]) for k in Z.files})
    V = R[R["sample"].isin(viz)].reset_index(drop=True)

    # fixed color ranges per map type, shared across datasets so absolute levels compare
    def mapsof(model, g, kind):
        vals = []
        for r in V.itertuples():
            key = f"{r.sample}_{r.view}"
            if kind == "cls":
                vals.append(np.asarray(getattr(r, f"{model}_map")))
            else:
                box = getattr(r, f"{model}_box")
                vals.append(np.delete(qmap(Z[f"{key}_{model}_tok"], query_patch(box if isinstance(box, list) else None, g)[0]),
                                      query_patch(box if isinstance(box, list) else None, g)[0]))
        v = np.concatenate(vals)
        return np.percentile(v, 1), np.percentile(v, 99)
    RNG = {(m, k): mapsof(m, g, k) for m, g in (("dino", DINO_G), ("clip", CLIP_G)) for k in ("cls", "q")}

    cols = ["DINOv3 input", "DINOv3\nCLS–patch cos", "DINOv3\nquery–patch cos", "DINOv3\npatch PCA",
            "CLIP input", "CLIP\nCLS–patch cos", "CLIP\nquery–patch cos"]

    def draw_rows(rows, fname, title):
        n = len(rows)
        fig, axs = plt.subplots(n, 7, figsize=(7.0, 1.0 * n + 0.9), squeeze=False)
        ims = {}
        for i, r in enumerate(rows):
            key = f"{r.sample}_{r.view}"
            for m, g, c0 in (("dino", DINO_G, 0), ("clip", CLIP_G, 4)):
                img = Z[f"{key}_{m}_img"]; box = getattr(r, f"{m}_box"); box = box if isinstance(box, list) else None
                q, (qi, qj) = query_patch(box, g)
                axs[i, c0].imshow(img)
                cm = np.asarray(getattr(r, f"{m}_map")).reshape(g, g)
                qm = qmap(Z[f"{key}_{m}_tok"], q).reshape(g, g)
                for c, M, kind in ((c0 + 1, cm, "cls"), (c0 + 2, qm, "q")):
                    axs[i, c].imshow(img.mean(2), cmap="gray", vmin=0, vmax=255)
                    lo, hi = RNG[(m, kind)]
                    ims[c] = axs[i, c].imshow(M, cmap="magma", vmin=lo, vmax=hi, alpha=.78, extent=(0, 224, 224, 0),
                                              interpolation="nearest")
                p = 224 / g
                axs[i, c0 + 2].add_patch(Rectangle((qj * p, qi * p), p, p, fill=False, ec="#00E5FF", lw=1.1))
                if m == "dino":
                    axs[i, 3].imshow(pca_rgb(Z[f"{key}_dino_tok"], g), extent=(0, 224, 224, 0), interpolation="nearest")
                if box is not None:
                    for c in (c0, c0 + 1):
                        axs[i, c].add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False,
                                                      ec="#39FF14", lw=1.0))
            lab = f"{FS.DS_LABEL[r.dataset]}\n{r.category}" + ("\n(box crop)" if r.view == "crop" else "")
            axs[i, 0].set_ylabel(lab, fontsize=6.5, rotation=0, ha="right", va="center", fontweight="normal")
        for ax in axs.flat:
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 224); ax.set_ylim(224, 0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        for c, t in enumerate(cols):
            axs[0, c].set_title(t, fontsize=6.5)
        fig.subplots_adjust(left=.13, right=.99, top=1 - .62 / (n + .9), bottom=.55 / (n + .9), wspace=.04, hspace=.06)
        for c, im in ims.items():
            pos = axs[-1, c].get_position()
            cax = fig.add_axes([pos.x0 + pos.width * .1, pos.y0 - .3 / (n + .9), pos.width * .8, .06 / (n + .9)])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=5, length=2)
            cb.locator = matplotlib.ticker.MaxNLocator(3); cb.update_ticks()
        fig.suptitle(title, fontsize=8, fontweight="bold", y=1 - .08 / (n + .9))
        fig.savefig(OUT / fname, dpi=200); plt.close(fig)

    for ds in DATASETS:
        rows = list(V[V.dataset == ds].itertuples())
        draw_rows(rows, f"maps_{ds}.png", f"{FS.DS_LABEL[ds]}: patch-token similarity (green = object box; cyan = query patch)")
    first = [V[(V.dataset == ds) & (V["sample"] == V[V.dataset == ds]["sample"].min())] for ds in DATASETS]
    draw_rows(list(pd.concat(first).itertuples()), "overview.png", "Patch-token similarity, one sample per dataset")

    # summary
    M = measures(R)
    M.to_csv(OUT / "summary.csv", index=False)
    agg = (M.groupby(["model", "dataset", "view"])[["mean_cos", "interior_minus_border", "in_minus_out"]]
             .agg(["mean", "sem", "count"]).round(4))
    print(agg.to_string())
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 4.4), gridspec_kw=dict(width_ratios=[5, 5, 3, 3]))
    for i, model in enumerate(("dinov3", "clip")):
        sub = M[M.model == model]
        panels = [("mean_cos", [("full", d) for d in DATASETS], "Mean CLS–patch cosine\n(full images)"),
                  ("interior_minus_border", [("full", d) for d in DATASETS], "Interior − border\n(full images)"),
                  ("in_minus_out", [("full", d) for d in ("bv", "vedb", "lvis")], "In-box − out-of-box\n(full frames)"),
                  ("interior_minus_border", [(v, d) for d in ("bv", "vedb", "lvis") for v in ("crop",)],
                   "Interior − border\n(box crops)")]
        for j, (col, groups, ttl) in enumerate(panels):
            ax = axs[i, j]
            for x, (v, d) in enumerate(groups):
                y = sub[(sub.dataset == d) & (sub.view == v)][col].dropna().values
                FS.units(ax, x, y, FS.DS_COLOR[d], s=4, alpha=.35, seed=x)
                FS.mean_se(ax, x, y.mean(), y.std(ddof=1) / np.sqrt(len(y)))
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([FS.DS_LABEL[d] for _, d in groups], rotation=30, ha="right", fontsize=7)
            if col != "mean_cos":
                ax.axhline(0, color="#999999", lw=.7, zorder=0)
            ax.set_title(ttl if i == 0 else "", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{'DINOv3' if model == 'dinov3' else 'CLIP'}\ncosine", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=200); plt.close(fig)
    print(f"figures in {OUT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "plot"])
    ap.add_argument("--n", type=int, default=300, help="samples per dataset (summary measures)")
    ap.add_argument("--n-viz", type=int, default=6, help="samples per dataset kept with tokens for the map figures")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    extract(args) if args.stage == "extract" else plot(args)


if __name__ == "__main__":
    main()
