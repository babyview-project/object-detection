#!/usr/bin/env python3
"""Prolific crowd validation of Qwen's names, 182 core categories (objects-gallerize, like annotation/precision_868h/).

Sample: N BabyView boxes per core category (renamed labels), drawn at random from all of Qwen's boxes for the category,
spread over children and videos (round-robin over the 35 children, one box per video before any video repeats). No size
or format filter, so the sample matches what the analyses use. A box is skipped (and the next one taken) if its
padded crop overlaps a face box Qwen found in the same frame, or its frame cannot be read.

Crop: the Qwen box padded by PAD (25%) of its width / height on every side, clipped at the frame edge, so objects that
Qwen's box cuts off are still visible; optionally the original box drawn as a thin outline (--outline). Long side
scaled to <= 360 px (small crops enlarged up to 4x).

Candidates: N (45) per category in spread order, so crops with a face (face_check.py) can be dropped and the next
candidate taken; finalize.py keeps the first 30 face-free ones and makes the buckets.

Outputs
  out/private/candidates.csv   item_id -> child, video, frame, box, padded crop box, Qwen label and format, rank (private)
  out/private/candidates/<class>/<item_id>.jpg   the crops (private)

  /data/j7yang/anaconda3/bin/python sample_crowd.py [--n 45] [--pad 0.25] [--outline] [--seed 0]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
Q = REPO / "analysis" / "qwen-open-vocab"
sys.path.insert(0, str(Q)); sys.path.insert(0, str(REPO / "annotation" / "qwen_pilot"))
os.environ.setdefault("QOV_LABELS", "renamed")
import variant as V  # noqa: E402

OUT = HERE / "out" / "private"
GAL = HERE / "gallerize"
STORE = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1")
FRAME = lambda v, f: Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps") / v / f"{int(f):05d}.jpg"
FACE = re.compile(r"\bfaces?\b")
MAGENTA = (236, 0, 140)


def load() -> tuple[pd.DataFrame, dict]:
    from build_open_means import basic_of
    core = [l.strip() for l in open(REPO / "data" / "included_categories_qwen_core182.txt") if l.strip()]
    ix = V.read_index(STORE, usecols=["video_id", "frame_number", "label", "format", "xmin", "ymin", "xmax", "ymax"])
    ix["label"] = ix.label.astype(str); ix["video_id"] = ix.video_id.astype(str)
    face = ix[ix.label.str.lower().str.contains(FACE)]
    faces = {k: g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float) for k, g in face.groupby(["video_id", "frame_number"])}
    ix["category"] = ix.label.map(basic_of(ix.label.unique()))
    ix = ix[ix.category.isin(core)].copy()
    ix["unit"] = ix.video_id.str[:9]
    return ix, faces


def spread(d: pd.DataFrame, rng) -> pd.DataFrame:
    """Every box, ordered round-robin over children, one box per video before any video repeats."""
    d = d.sample(frac=1, random_state=int(rng.integers(1 << 30))).copy()
    d["v_rank"] = d.groupby("video_id").cumcount()
    d = d.sort_values("v_rank", kind="stable")
    d["u_rank"] = d.groupby("unit").cumcount()
    return d.sort_values(["u_rank", "v_rank"], kind="stable").drop(columns=["v_rank", "u_rank"])


def padded(r, W, H, pad):
    w, h = r.xmax - r.xmin, r.ymax - r.ymin
    return (max(0, int(r.xmin - pad * w)), max(0, int(r.ymin - pad * h)),
            min(W, int(np.ceil(r.xmax + pad * w))), min(H, int(np.ceil(r.ymax + pad * h))))


def overlaps(box, F) -> bool:
    if F is None:
        return False
    L, T, R, B = box
    return bool(((F[:, 0] < R) & (F[:, 2] > L) & (F[:, 1] < B) & (F[:, 3] > T)).any())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--pad", type=float, default=0.25)
    ap.add_argument("--outline", action="store_true", help="draw Qwen's original box in the padded crop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extend", nargs="+", default=None,
                    help="only these categories: add candidates (ranks continue after the existing ones) up to --n in total")
    a = ap.parse_args()
    (OUT / "candidates").mkdir(parents=True, exist_ok=True)
    ix, faces = load()
    print(f"{len(ix):,} boxes in {ix.category.nunique()} core categories; {len(faces):,} frames with a face box", flush=True)
    rng = np.random.default_rng(a.seed); rows = []; skipped = {"face": 0, "frame": 0}
    old = pd.read_csv(OUT / "candidates.csv") if a.extend else None
    for cat in (sorted(a.extend) if a.extend else sorted(ix.category.unique())):
        got, have = 0, set()
        if a.extend:                                   # a fresh spread order per category; skip boxes already rendered
            rng = np.random.default_rng([a.seed, int.from_bytes(cat.encode(), "little") % (1 << 31)])
            have = set(old[old.category == cat].item_id); got = len(have)
        for r in spread(ix[ix.category == cat], rng).itertuples():
            if got == a.n:
                break
            p = FRAME(r.video_id, r.frame_number)
            try:
                im = Image.open(p); W, H = im.size
            except Exception:
                skipped["frame"] += 1; continue
            box = padded(r, W, H, a.pad)
            if overlaps(box, faces.get((r.video_id, r.frame_number))):
                skipped["face"] += 1; continue
            c = im.convert("RGB").crop(box)
            if a.outline:
                ImageDraw.Draw(c).rectangle((r.xmin - box[0], r.ymin - box[1], r.xmax - box[0], r.ymax - box[1]),
                                            outline=MAGENTA, width=max(1, round(max(c.size) / 150)))
            s = 360 / max(c.size); s = min(s, 4)
            if s != 1:
                c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.LANCZOS)
            iid = hashlib.sha1(f"crowd|{r.video_id}|{r.frame_number}|{r.xmin}|{r.ymin}|{cat}".encode()).hexdigest()[:12]
            if iid in have:
                continue
            (OUT / "candidates" / cat).mkdir(exist_ok=True)
            c.save(OUT / "candidates" / cat / f"{iid}.jpg", quality=90)
            rows.append(dict(item_id=iid, category=cat, rank=got, unit=r.unit, video_id=r.video_id,
                             frame_number=int(r.frame_number), xmin=r.xmin, ymin=r.ymin, xmax=r.xmax, ymax=r.ymax,
                             crop_l=box[0], crop_t=box[1], crop_r=box[2], crop_b=box[3], frame_w=W, frame_h=H,
                             qwen_label=r.label, qwen_format=str(r.format), pool=int((ix.category == cat).sum())))
            got += 1
        if got < a.n:
            print(f"  {cat}: only {got} of {a.n}", flush=True)
    m = pd.DataFrame(rows)
    if a.extend:
        m = pd.concat([old, m], ignore_index=True)
    m.to_csv(OUT / "candidates.csv", index=False)
    print(f"wrote {len(m):,} candidates ({m.category.nunique()} categories, {m.unit.nunique()} children); skipped {skipped}")

if __name__ == "__main__":
    main()
