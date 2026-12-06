#!/usr/bin/env python3
"""Practice pages and attention-check crops for the crowd study, from the RA-corrected gold set (annotation/gold_set,
out/private/ra_scores/boxes.csv), so every practice answer and every check is verified by an RA.

Practice (two pages: chair, cup), candidates rendered like the task crops (Qwen box + 25% on every side):
  valid          Qwen named it the category and the RA kept the box and the category (IoU >= .5 with the RA box)
  other          Qwen named it the category, the RA renamed it to a different basic-level category
  not_object     Qwen named it the category, the RA deleted the box (nothing there / not an object)
Attention checks: large RA boxes (>= 5% of the frame) of core categories, crop = RA box + 10%; the RA's name is the
truth. finalize.py gives each task page checks from another CDI domain whose frame has no RA box of the page's
category overlapping the crop.

Outputs (private): out/private/practice_candidates.csv, out/private/practice/<id>.jpg,
                   out/private/check_candidates.csv,    out/private/checks/<id>.jpg
  /data/j7yang/anaconda3/bin/python make_practice_checks.py
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis" / "qwen-open-vocab")); sys.path.insert(0, str(REPO / "annotation" / "qwen_pilot"))
os.environ.setdefault("QOV_LABELS", "renamed")
GOLD = REPO / "annotation" / "gold_set" / "out" / "private"
OUT = HERE / "out" / "private"
PRACTICE = ["chair", "cup"]


def crop(path, x0, y0, x1, y1, pad):
    im = Image.open(path).convert("RGB"); W, H = im.size; w, h = x1 - x0, y1 - y0
    box = (max(0, int(x0 - pad * w)), max(0, int(y0 - pad * h)), min(W, int(np.ceil(x1 + pad * w))), min(H, int(np.ceil(y1 + pad * h))))
    c = im.crop(box); s = min(360 / max(c.size), 4)
    if s != 1:
        c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.LANCZOS)
    return c, box


def main():
    from build_open_means import basic_of
    core = [l.strip() for l in open(REPO / "data" / "included_categories_qwen_core182.txt") if l.strip()]
    B = pd.read_csv(GOLD / "ra_scores" / "boxes.csv")
    fp = pd.read_csv(GOLD / "frames_qwen_t1.csv").drop_duplicates("frame_uid").set_index("frame_uid").frame_path
    names = pd.concat([B.q_name, B.ra_name]).dropna().astype(str).unique()
    bo = basic_of(names)
    B["q_cat"] = B.q_name.map(bo); B["ra_cat"] = B.ra_name.map(bo); B["path"] = B.frame_uid.map(fp)
    B = B[B.path.notna()].drop_duplicates(["frame_uid", "q_x0", "q_y0", "ra_x0", "ra_y0"])
    rng = np.random.default_rng(0)
    (OUT / "practice").mkdir(parents=True, exist_ok=True); (OUT / "checks").mkdir(parents=True, exist_ok=True)
    rows = []
    for cat in PRACTICE:
        q = B[B.q_cat == cat]
        kinds = {"valid": q[(q.outcome == "matched") & (q.ra_cat == cat) & (q.iou >= .5)],
                 "other": q[(q.outcome == "matched") & q.ra_cat.notna() & (q.ra_cat != cat)],
                 "not_object": q[q.outcome == "deleted"]}
        for kind, g in kinds.items():
            g = g.sample(frac=1, random_state=int(rng.integers(1 << 30))).head(40 if kind == "valid" else 30)
            for r in g.itertuples():
                c, box = crop(r.path, r.q_x0, r.q_y0, r.q_x1, r.q_y1, .25)
                iid = "p" + hashlib.sha1(f"{r.frame_uid}|{r.q_x0}|{r.q_y0}|{cat}".encode()).hexdigest()[:11]
                c.save(OUT / "practice" / f"{iid}.jpg", quality=90)
                rows.append(dict(item_id=iid, category=cat, kind=kind, ra_name=r.ra_name, ra_format=r.ra_format,
                                 frame_uid=r.frame_uid, subject_id=r.subject_id))
    P = pd.DataFrame(rows); P.to_csv(OUT / "practice_candidates.csv", index=False)
    print("practice candidates:", P.groupby(["category", "kind"]).size().to_dict())
    # attention checks: large RA boxes of core categories (matched or added), the RA's own box and name
    R = B[B.outcome.isin(["matched", "added"]) & B.ra_cat.isin(core)].copy()
    R["area"] = (R.ra_x1 - R.ra_x0) * (R.ra_y1 - R.ra_y0) / (512 * 910)
    R = R[R.area >= .05]
    R = R.groupby("ra_cat", group_keys=False).apply(lambda g: g.sample(min(len(g), 8), random_state=0))
    rows = []
    for r in R.itertuples():
        c, box = crop(r.path, r.ra_x0, r.ra_y0, r.ra_x1, r.ra_y1, .10)
        iid = "c" + hashlib.sha1(f"{r.frame_uid}|{r.ra_x0}|{r.ra_y0}|{r.ra_cat}".encode()).hexdigest()[:11]
        c.save(OUT / "checks" / f"{iid}.jpg", quality=90)
        rows.append(dict(item_id=iid, category=r.ra_cat, frame_uid=r.frame_uid, crop_l=box[0], crop_t=box[1], crop_r=box[2],
                         crop_b=box[3], area=r.area, subject_id=r.subject_id))
    C = pd.DataFrame(rows); C.to_csv(OUT / "check_candidates.csv", index=False)
    # every RA box per check frame, for the overlap test in finalize.py
    fr = B[B.frame_uid.isin(set(C.frame_uid)) & B.outcome.isin(["matched", "added"])]
    fr[["frame_uid", "ra_cat", "ra_x0", "ra_y0", "ra_x1", "ra_y1"]].to_csv(OUT / "check_frame_boxes.csv", index=False)
    print(f"check candidates: {len(C)} crops of {C.category.nunique()} categories from {C.frame_uid.nunique()} frames")


if __name__ == "__main__":
    main()
