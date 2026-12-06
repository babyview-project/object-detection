#!/usr/bin/env python3
"""Frame-level scene statistics without body parts (2026-11-22; privacy: body parts are left out of every analysis).

Recomputes out/private/bv_vedb_renamed/frames.csv.gz (the table build_bv_vedb_data.py writes) from the Qwen box index
with every body-part box removed first: boxes whose basic-level category is a body part (the CDI body-part categories
and the THINGS "body part" concepts: arm, ear, eye, face, feet, finger, foot, hair, hand, head, knee, leg, mouth, nose,
skull, toe, ...) or whose label is a face part. Frames whose only boxes were body parts drop out. Columns are unchanged
(n_hand and n_face are now 0 and are not reported). The earlier table is kept as frames_with_body_parts.csv.gz.
Only the frame table is rebuilt: the presence / geometry tables and the embedding sample are category-level (main set,
no body parts) and stay as they are, so the SAM 3 sample keyed to that embedding sample stays valid.

  QOV_LABELS=renamed python build_frame_stats.py
"""
import shutil

import numpy as np
import pandas as pd

import build_bv_vedb_data as B
from build_open_means import basic_of

BODY = {"arm", "beard", "ear", "eye", "eyes", "face", "feet", "finger", "fingers", "foot", "hair", "hair bun", "hand", "hands",
        "head", "knee", "leg", "legs", "lip", "lips", "mouth", "nose", "skeleton", "skull", "tattoo", "teeth", "toe", "toes",
        "thumb", "tongue", "wrist", "elbow", "shoulder", "neck", "chin", "cheek", "eyebrow", "forehead", "belly", "body"}


def main():
    cats = pd.read_csv(B.HERE / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain
    body = BODY | set(cats[cats == "body_parts"].index)
    tier1 = {l.strip() for l in open(B.HERE.parents[1] / "data" / "included_categories_qwen_open_tier1.txt") if l.strip()}
    home = B.HOME & tier1
    out = []
    for ds in ("bv", "vedb"):
        ix = B.load_index(ds)
        ix["cat"] = ix.label.map(basic_of(ix.label.unique())).fillna("")
        lab = ix.label.astype(str).str.lower()
        isbody = ix.cat.isin(body) | lab.isin(body) | lab.isin(B.FACE)
        print(f"{ds}: {len(ix):,} boxes, {isbody.sum():,} body-part boxes removed ({isbody.mean():.1%})", flush=True)
        ix = ix[~isbody].copy()
        if ds == "bv":
            ages = B.age_table(ix.video_id.cat.categories)
            ix["age_months"] = ix.video_id.astype(str).map(ages); ix["age_bin"] = ix.age_months.map(B.age_bin)
        else:
            ix["age_months"] = np.nan; ix["age_bin"] = "adult"
        W, H = B.FRAME_WH[ds]
        ix["area"] = (ix.xmax - ix.xmin) * (ix.ymax - ix.ymin) / (W * H); ix["cy"] = (ix.ymin + ix.ymax) / 2 / H
        fmt = ix.format.astype(str)
        f = ix.assign(is_t1=ix.cat.isin(tier1), person=ix.cat == "person", hand=False, face=False,
                      screen=fmt == "screen", depicted=fmt.isin(B.DEPICTED), home_obj=ix.cat.isin(home))
        g = f.groupby(["video_id", "frame_number"], observed=True)
        fr = pd.DataFrame({"n_obj": g.size(), "n_tier1": g.is_t1.sum(), "n_distinct": g.cat.nunique(),
                           "n_person": g.person.sum(), "n_hand": g.hand.sum(), "n_face": g.face.sum(),
                           "n_screen": g.screen.sum(), "n_depicted": g.depicted.sum(), "median_area": g.area.median(),
                           "mean_cy": g.cy.mean(), "home": g.home_obj.any()}).reset_index()
        fr["dataset"] = ds; fr["unit"] = fr.video_id.astype(str).map(B.unit_of)
        meta = ix.drop_duplicates("video_id")[["video_id", "age_months", "age_bin"]].set_index("video_id")
        out.append(fr.join(meta, on="video_id")); print(f"{ds}: {len(fr):,} frames", flush=True)
        del ix, f
    dst = B.OUT / "frames.csv.gz"; bak = B.OUT / "frames_with_body_parts.csv.gz"
    if not bak.exists():
        shutil.copy(dst, bak)
    old = pd.read_csv(bak, usecols=[0]).columns.tolist()
    new = pd.concat(out)
    cols = pd.read_csv(bak, nrows=1).columns.tolist()
    new[cols].to_csv(dst, index=False)
    print("wrote", dst, "(backup:", bak.name + ")")


if __name__ == "__main__":
    main()
