#!/usr/bin/env python3
"""LVIS side of the background-removed cross-dataset RDMs: the same SAM 3 pass and embeddings as the BabyView / VEDB
sample (sam3_crop_sample.py, embed_masked_sample.py), on LVIS v1 ground-truth boxes of the 182 core categories.

Stages (run in order; --sample needs no GPU):
  --sample  up to N (150) LVIS boxes per core category (LVIS categories mapped to it in mapping/map_lvis.csv, train + val),
            spread over images (one box per image before any image repeats), random otherwise; no size filter (as the
            LVIS crop embeddings of the main analysis; boxes under 1 px dropped)
  --sam     SAM 3 on the square crop of box + 25% on each side, prompted with the core category name; target = the
            highest-scoring instance that contains the box centre or overlaps the box with IoU >= 0.3 (as for BV / VEDB)
  --embed   CLIP ViT-B/32 + DINOv3 ViT-B/16 of four versions per box:
              original   the exact ground-truth box (as the main LVIS table)
              box        SAM 3's corrected box, background kept
              masked     SAM 3's corrected box, pixels outside SAM 3's mask set to grey 128
              gt_masked  the ground-truth box, pixels outside LVIS's own ground-truth mask set to grey (check on SAM 3)

Output: /data2/dataset/babyview/2025.2/outputs/object_detections/sam3_crop_sample_lvis/
  sample.csv  (row, ann_id, image_id, path, category, lvis_name, x0, y0, x1, y1, segmentation as JSON)
  sam3.npz    idx, score, n, box, crop, mask, mask_shape (as the BV / VEDB chunks)
  embeddings_{clip,dinov3}.npz   idx, original, box, masked, gt_masked (n, d) float16, NaN where a version is missing

  /data/j7yang/venvs/qwen/bin/python sam3_lvis_sample.py --sample
  CUDA_VISIBLE_DEVICES=7 /data/j7yang/venvs/qwen/bin/python sam3_lvis_sample.py --sam
  CUDA_VISIBLE_DEVICES=7 /data/j7yang/venvs/qwen/bin/python sam3_lvis_sample.py --embed
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LVIS = Path("/data2/j7yang/lvis")
OUT = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/sam3_crop_sample_lvis")
MODEL, CACHE = "facebook/sam3", "/data/j7yang/models/hf/hub"
CLIP_MODEL, DINO_MODEL = "openai/clip-vit-base-patch32", "facebook/dinov3-vitb16-pretrain-lvd1689m"
PAD, HIT_IOU, MIN_SCORE, BATCH, MASK_SIDE, THREADS = 0.25, 0.3, 0.05, 16, 256, 4
GREY, EBATCH, MIN_SIDE = 128, 128, 4


def sample(n: int, seed: int):
    core = [l.strip() for l in open(REPO / "data" / "included_categories_qwen_core182.txt") if l.strip()]
    mp = pd.read_csv(REPO / "analysis" / "qwen-open-vocab" / "mapping" / "map_lvis.csv")
    mp = mp[mp.category.isin(core)]
    cat_of, name_of = dict(zip(mp.id, mp.category)), dict(zip(mp.id, mp.name))
    rows = []
    for split in ("train", "val"):
        d = json.load(open(LVIS / "annotations" / f"lvis_v1_{split}.json"))
        img = {i["id"]: i["coco_url"].split("/")[-2:] for i in d["images"]}
        for a in d["annotations"]:
            if a["category_id"] in cat_of and min(a["bbox"][2], a["bbox"][3]) >= 1:
                x, y, w, h = a["bbox"]; f = img[a["image_id"]]
                rows.append(dict(ann_id=a["id"], image_id=a["image_id"], path=str(LVIS / "extracted" / f[0] / f[1]),
                                 category=cat_of[a["category_id"]], lvis_name=name_of[a["category_id"]],
                                 x0=x, y0=y, x1=x + w, y1=y + h, segmentation=json.dumps(a["segmentation"])))
    A = pd.DataFrame(rows); rng = np.random.default_rng(seed); keep = []
    for c, g in A.groupby("category"):
        g = g.sample(frac=1, random_state=int(rng.integers(1 << 30))).copy()
        g["r"] = g.groupby("image_id").cumcount()
        keep.append(g.sort_values("r", kind="stable").head(n).drop(columns="r"))
    S = pd.concat(keep).reset_index(drop=True); S.insert(0, "row", np.arange(len(S)))
    OUT.mkdir(parents=True, exist_ok=True); S.to_csv(OUT / "sample.csv", index=False)
    per = S.groupby("category").size().reindex(core).fillna(0)
    print(f"{len(S):,} LVIS boxes, {S.image_id.nunique():,} images; per core category: median {per.median():.0f}, "
          f"min {per.min():.0f}; < 20: {(per < 20).sum()} ({', '.join(per.index[per < 20])})")


def padded(bx, W, H):
    x0, y0, x1, y1 = bx
    side = max(x1 - x0, y1 - y0) * (1 + 2 * PAD); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L, T = max(0, cx - side / 2), max(0, cy - side / 2)
    return int(L), int(T), int(min(W, cx + side / 2) + .999), int(min(H, cy + side / 2) + .999)


def iou_m(A, B):
    A, B = np.asarray(A, float).reshape(-1, 4), np.asarray(B, float).reshape(-1, 4)
    ix = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    i = ix * iy; ar = lambda X: (X[:, 2] - X[:, 0]) * (X[:, 3] - X[:, 1])
    return i / np.maximum(ar(A)[:, None] + ar(B)[None, :] - i, 1e-9)


def sam():
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); torch.set_num_threads(2)
    S = pd.read_csv(OUT / "sample.csv", usecols=["row", "path", "category", "x0", "y0", "x1", "y1"])
    S = S.sort_values("path")                                                # each image read once per batch
    bbox = S[["x0", "y0", "x1", "y1"]].to_numpy(float); rows = S.row.to_numpy(); cats = S.category.to_numpy(); paths = S.path.to_numpy()
    dev = "cuda:0"
    proc = Sam3Processor.from_pretrained(MODEL, cache_dir=CACHE)
    model = Sam3Model.from_pretrained(MODEL, cache_dir=CACHE, dtype=torch.bfloat16).to(dev).eval()
    keep = {f: [] for f in ("idx", "score", "n", "box", "crop", "mask", "mask_shape")}

    def load(j):
        im = Image.open(paths[j]).convert("RGB"); L, T, R, B = padded(bbox[j], *im.size)
        box = (L, T, max(R, L + 2), max(B, T + 2))
        return j, im.crop(box), box

    pool, t0 = ThreadPoolExecutor(THREADS), time.time()
    batches = [list(range(s, min(s + BATCH, len(S)))) for s in range(0, len(S), BATCH)]
    nxt = pool.submit(lambda b: [load(j) for j in b], batches[0])
    for bi, b in enumerate(batches):
        items = nxt.result()
        if bi + 1 < len(batches):
            nxt = pool.submit(lambda bb: [load(j) for j in bb], batches[bi + 1])
        crops = [c for _, c, _ in items]
        inp = proc(images=crops, text=[str(cats[j]) for j, _, _ in items], return_tensors="pt").to(dev)
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            out = model(**inp)
        res = proc.post_process_instance_segmentation(out, threshold=MIN_SCORE, mask_threshold=0.5, target_sizes=[c.size[::-1] for c in crops])
        for (j, c, (L, T, R, B)), r in zip(items, res):
            boxes = r["boxes"].float().cpu().numpy() + np.array([L, T, L, T]); scores = r["scores"].float().cpu().numpy()
            qb = bbox[j]; cx, cy = (qb[0] + qb[2]) / 2, (qb[1] + qb[3]) / 2
            hit = (((boxes[:, 0] <= cx) & (cx <= boxes[:, 2]) & (boxes[:, 1] <= cy) & (cy <= boxes[:, 3])) | (iou_m([qb], boxes)[0] >= HIT_IOU)
                   if len(boxes) else np.array([], bool))
            if hit.any():
                k = int(np.argmax(np.where(hit, scores, -1)))
                m = r["masks"][k].bool().cpu().numpy(); h, w = m.shape; s = min(1.0, MASK_SIDE / max(h, w))
                if s < 1:
                    m = np.asarray(Image.fromarray(m).resize((max(1, round(w * s)), max(1, round(h * s))), Image.NEAREST))
                keep["score"].append(float(scores[k])); keep["box"].append(boxes[k]); keep["mask"].append(np.packbits(m.ravel()))
                keep["mask_shape"].append(m.shape)
            else:
                keep["score"].append(0.0); keep["box"].append([np.nan] * 4); keep["mask"].append(np.zeros(0, np.uint8)); keep["mask_shape"].append((0, 0))
            keep["idx"].append(int(rows[j])); keep["n"].append(len(boxes)); keep["crop"].append((L, T, R, B))
        if bi % 100 == 0 or bi == len(batches) - 1:
            el = time.time() - t0; nd = min((bi + 1) * BATCH, len(S))
            print(f"  {nd:,}/{len(S):,} boxes, {nd / el:.1f} boxes/s, {el / 3600:.2f} h", flush=True)
    np.savez(OUT / "sam3.npz", idx=np.array(keep["idx"]), score=np.array(keep["score"], np.float32), n=np.array(keep["n"], np.int16),
             box=np.array(keep["box"], np.float32).reshape(-1, 4), crop=np.array(keep["crop"], np.int32).reshape(-1, 4),
             mask=np.array(keep["mask"], dtype=object), mask_shape=np.array(keep["mask_shape"], np.int16).reshape(-1, 2))
    sc = np.array(keep["score"]); print(f"SAM 3 found the object for {(sc > 0).mean():.1%} of {len(sc):,} LVIS boxes", flush=True)


def versions(r, s, S3):
    """The four crops of sample row r (S3 row s, or None if SAM 3 found nothing)."""
    from PIL import Image, ImageDraw
    im = np.asarray(Image.open(r.path).convert("RGB")); H, W = im.shape[:2]

    def cut(x0, y0, x1, y1):
        X0, Y0, X1, Y1 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0))), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
        return (X0, Y0, X1, Y1) if X1 - X0 >= 1 and Y1 - Y0 >= 1 else None

    out = {}
    g = cut(r.x0, r.y0, r.x1, r.y1)
    if g:
        out["original"] = im[g[1]:g[3], g[0]:g[2]]
        gm = Image.new("1", (W, H), 0); dr = ImageDraw.Draw(gm)
        seg = json.loads(r.segmentation)
        for poly in (seg if isinstance(seg, list) else []):
            if len(poly) >= 6:
                dr.polygon(list(zip(poly[0::2], poly[1::2])), fill=1)
        gm = np.asarray(gm, bool)[g[1]:g[3], g[0]:g[2]]
        if gm.any():
            out["gt_masked"] = np.where(gm[..., None], out["original"], GREY).astype(np.uint8)
    if s is not None:
        L, T, R, B = (int(v) for v in S3["crop"][s]); h, w = (int(v) for v in S3["mask_shape"][s])
        m = np.unpackbits(S3["mask"][s])[: h * w].reshape(h, w).astype(bool)
        m = np.asarray(Image.fromarray(m).resize((max(1, R - L), max(1, B - T)), Image.NEAREST))
        full = np.zeros((H, W), bool); full[T:T + m.shape[0], L:L + m.shape[1]] = m[: H - T, : W - L]
        b = cut(*S3["box"][s])
        if b and b[2] - b[0] >= MIN_SIDE and b[3] - b[1] >= MIN_SIDE:
            c = im[b[1]:b[3], b[0]:b[2]]
            out["box"] = c; out["masked"] = np.where(full[b[1]:b[3], b[0]:b[2], None], c, GREY).astype(np.uint8)
    return out


def embed():
    os.environ["HF_HOME"] = "/ccn2/u/khaiaw/.cache/huggingface"           # CLIP / DINOv3 weights (as embed_masked_sample.py)
    import torch
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); torch.set_num_threads(2)
    S = pd.read_csv(OUT / "sample.csv"); S3 = dict(np.load(OUT / "sam3.npz", allow_pickle=True))
    srow = {int(i): k for k, i in enumerate(S3["idx"]) if S3["score"][k] > 0}
    dev = "cuda:0"
    cp = CLIPProcessor.from_pretrained(CLIP_MODEL)
    clip = CLIPModel.from_pretrained(CLIP_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    dp = AutoImageProcessor.from_pretrained(DINO_MODEL)
    dino = AutoModel.from_pretrained(DINO_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    VERS = ("original", "box", "masked", "gt_masked")
    out = {m: {v: np.full((len(S), dm), np.nan, np.float16) for v in VERS} for m, dm in (("clip", 512), ("dinov3", 768))}

    def run(crops):
        with torch.inference_mode():
            c = clip.get_image_features(**{a: b.to(dev) for a, b in cp(images=crops, return_tensors="pt").items()})
            c = (c.pooler_output if hasattr(c, "pooler_output") else c).float()
            d = dino(**{a: b.to(dev) for a, b in dp(images=crops, return_tensors="pt").items()}).pooler_output.float()
        return c.cpu().numpy(), d.cpu().numpy()

    pool, t0 = ThreadPoolExecutor(THREADS), time.time()
    recs = list(S.itertuples())
    for s0 in range(0, len(recs), EBATCH):
        b = recs[s0:s0 + EBATCH]
        made = list(pool.map(lambda r: versions(r, srow.get(int(r.row)), S3), b))
        for v in VERS:
            ok = [(int(r.row), x[v]) for r, x in zip(b, made) if v in x]
            if ok:
                c, d = run([x for _, x in ok])
                out["clip"][v][[i for i, _ in ok]] = c; out["dinov3"][v][[i for i, _ in ok]] = d
        if (s0 // EBATCH) % 20 == 0:
            print(f"  {s0 + len(b):,}/{len(recs):,} boxes, {(s0 + len(b)) / (time.time() - t0):.0f} boxes/s", flush=True)
    for m in out:
        np.savez(OUT / f"embeddings_{m}.npz", idx=S.row.to_numpy(), **out[m])
    print("versions present:", {v: int(np.isfinite(out["dinov3"][v][:, 0].astype(float)).sum()) for v in VERS}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true"); ap.add_argument("--sam", action="store_true")
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--n", type=int, default=150); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.sample:
        sample(a.n, a.seed)
    if a.sam:
        sam()
    if a.embed:
        embed()
