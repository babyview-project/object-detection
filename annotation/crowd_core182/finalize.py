#!/usr/bin/env python3
"""Final crowd-study set: face-free crops, buckets, practice pages and attention checks -> gallerize input.

  task      per core category the first N (30) face-free candidates in spread order (sample_crowd.py, face_check.py),
            alternately into BUCKETS (2) buckets of 15
  practice  two pages (chair, cup) from practice_ids.csv (hand-picked from the face-free gold-set candidates)
  checks    per category K (6) check crops: RA-verified large boxes of a core category from ANOTHER CDI domain, whose
            frame has no RA box of the page's category overlapping the check crop; face-free; not in check_drop.csv
            (missed in the pilot); aspect ratio <= ASPECT
Outputs:
  out/private/img/{task/<class>,practice,checks}/<id>.jpg   what the gallerize server serves (IMG_DIR)
  out/private/manifest.csv                                   final task crops -> sources (private)
  gallerize/annotations.csv   shuffled_index, class, filename, stem, trial_type (regular / check / practice),
                              bucket_trial_index, kind, ra_name, ra_format   (opaque ids only)
  out/private/review/*.jpg    contact sheets of everything participants will see
  /data/j7yang/anaconda3/bin/python finalize.py
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "out" / "private"
GAL = HERE / "gallerize"
N, BUCKETS, K, ASPECT = 30, 2, 6, 2.5


def sheet(paths, title, name, t=120, cols=15):
    rows = (len(paths) + cols - 1) // cols
    im = Image.new("RGB", (cols * t, rows * t + 18), "white"); ImageDraw.Draw(im).text((4, 3), title, fill="black")
    for k, p in enumerate(paths):
        x = Image.open(p); x.thumbnail((t - 4, t - 4)); im.paste(x, ((k % cols) * t + 2, 18 + (k // cols) * t + 2))
    return im


def stack(ims, path):
    W = max(i.width for i in ims); out = Image.new("RGB", (W, sum(i.height for i in ims)), "white"); y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height
    out.save(path, quality=85)


def main():
    faces = pd.read_csv(OUT / "faces.csv").set_index("path").face
    face = lambda p: bool(faces.get(str(p), True))                     # unchecked counts as a face
    img = OUT / "img"
    if img.exists():
        shutil.rmtree(img)
    (img / "practice").mkdir(parents=True); (img / "checks").mkdir()
    # task crops
    C = pd.read_csv(OUT / "candidates.csv")
    C["src"] = [OUT / "candidates" / c / f"{i}.jpg" for c, i in zip(C.category, C.item_id)]
    C["face"] = [face(p) for p in C.src]
    keep = C[~C.face].sort_values(["category", "rank"]).groupby("category").head(N).copy()
    short = keep.groupby("category").size(); short = short[short < N]
    keep["bucket"] = keep.groupby("category").cumcount() % BUCKETS + 1
    for r in keep.itertuples():
        (img / "task" / r.category).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r.src, img / "task" / r.category / f"{r.item_id}.jpg")
    keep.drop(columns=["src"]).to_csv(OUT / "manifest.csv", index=False)
    rows = [dict(shuffled_index=r.bucket, **{"class": r.category}, filename=f"task/{r.category}/{r.item_id}.jpg", stem=r.item_id,
                 trial_type="regular") for r in keep.itertuples()]
    # practice (hand-picked ids)
    P = pd.read_csv(OUT / "practice_candidates.csv").drop_duplicates("item_id").set_index("item_id")
    pick = pd.read_csv(HERE / "practice_ids.csv")
    for r in pick.itertuples():
        src = OUT / "practice" / f"{r.item_id}.jpg"; assert not face(src), f"practice {r.item_id} has a face"
        shutil.copyfile(src, img / "practice" / f"{r.item_id}.jpg"); p = P.loc[r.item_id]
        rows.append(dict(shuffled_index=0, **{"class": p.category}, filename=f"practice/{r.item_id}.jpg", stem=r.item_id,
                         trial_type="practice", kind=p.kind, ra_name=str(p.ra_name).replace(",", " "), ra_format=p.ra_format,
                         note=str(r.note if isinstance(r.note, str) else "").replace(",", ";")))
    # attention checks
    dom = pd.read_csv(REPO / "analysis" / "qwen-open-vocab" / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain
    K_ = pd.read_csv(OUT / "check_candidates.csv")
    K_ = K_[[not face(OUT / "checks" / f"{i}.jpg") for i in K_.item_id]]
    # pilot fix: drop check crops missed in the pilot (check_drop.csv; many showed the page's object or were unclear)
    # and thin slivers (long side > ASPECT x short side), which are hard to read at thumbnail size
    if (HERE / "check_drop.csv").exists():
        K_ = K_[~K_.item_id.isin(pd.read_csv(HERE / "check_drop.csv").stem)]
    ar = [max(s) / min(s) for s in (Image.open(OUT / "checks" / f"{i}.jpg").size for i in K_.item_id)]
    K_ = K_[[a <= ASPECT for a in ar]]
    FB = pd.read_csv(OUT / "check_frame_boxes.csv")
    rng = np.random.default_rng(0); used = set()
    for cat in sorted(keep.category.unique()):
        e = K_[K_.category.map(dom) != dom.get(cat)]
        fb = FB[FB.ra_cat == cat]
        bad = {r.item_id for r in e.itertuples()
               if ((fb.frame_uid == r.frame_uid) & (fb.ra_x0 < r.crop_r) & (fb.ra_x1 > r.crop_l) & (fb.ra_y0 < r.crop_b) & (fb.ra_y1 > r.crop_t)).any()}
        e = e[~e.item_id.isin(bad)].drop_duplicates("category")             # K different check categories per page
        for r in e.sample(min(K, len(e)), random_state=int(rng.integers(1 << 30))).itertuples():
            rows.append(dict(shuffled_index=0, **{"class": cat}, filename=f"checks/{r.item_id}.jpg", stem=r.item_id, trial_type="check"))
            used.add(r.item_id)
    for i in used:
        shutil.copyfile(OUT / "checks" / f"{i}.jpg", img / "checks" / f"{i}.jpg")
    A = pd.DataFrame(rows)
    A["bucket_trial_index"] = A.groupby(["trial_type", "shuffled_index"]).cumcount() + 1
    for c in ("kind", "ra_name", "ra_format", "note"):
        A[c] = A.get(c, "").fillna("") if c in A else ""
    assert not A.drop(columns=[]).astype(str).apply(lambda s: s.str.contains(",")).any().any()
    GAL.mkdir(exist_ok=True)
    A[["shuffled_index", "class", "filename", "stem", "trial_type", "bucket_trial_index", "kind", "ra_name", "ra_format", "note"]] \
        .to_csv(GAL / "annotations.csv", index=False)
    # review sheets: every task crop (12 categories per sheet), practice and checks
    rv = OUT / "review"; rv.mkdir(exist_ok=True)
    for f in rv.glob("*.jpg"):
        f.unlink()
    cats = sorted(keep.category.unique())
    for s in range(0, len(cats), 12):
        stack([sheet([img / "task" / c / f"{i}.jpg" for i in keep[keep.category == c].item_id], c, "") for c in cats[s:s + 12]],
              rv / f"task_{s // 12 + 1:02d}.jpg")
    stack([sheet([img / "practice" / f"{i}.jpg" for i in pick[pick.item_id.map(P.category) == c].item_id], f"practice {c}", "")
           for c in ("chair", "cup")], rv / "practice.jpg")
    stack([sheet(sorted((img / "checks").glob("*.jpg"))[s:s + 150], "checks", "") for s in range(0, len(used), 150)], rv / "checks.jpg")
    print(f"task: {len(keep):,} crops, {keep.category.nunique()} categories, {keep.unit.nunique()} children; "
          f"faces dropped among candidates: {int(C.face.sum())}; categories short of {N}: {short.to_dict()}")
    print("per bucket:", keep.groupby("bucket").size().to_dict(), "| practice:", len(pick), "| check crops:", len(used),
          "| checks per page: min", int(A[A.trial_type == "check"].groupby("class").size().min()))


if __name__ == "__main__":
    main()
