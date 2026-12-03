#!/usr/bin/env python3
"""Metric depth for detected objects in the clutter sample (2026-12-01). Replaces the 868-hour Intel/dpt-large run
for this purpose: DPT (MiDaS v3) gives relative inverse depth, rescaled per image, so it cannot compare distances
across frames, ages or cameras.

Model: Apple Depth Pro (apple/DepthPro-hf, transformers): zero-shot metric depth (meters) with its own focal-length
estimate per image, so the two cameras (BabyView, VEDB) need no intrinsics. Full frames go in uncropped (the focal
estimate needs the true field of view).
Frames: the clutter sample (analysis/qwen-open-vocab/out/private/clutter/frame_clutter.csv.gz; 0.2 Hz frames, up to 200
per child, 10 per VEDB session). Boxes: Qwen boxes of those frames, body parts removed as in build_frame_stats.py.
Per box: median depth in the box, in its central half (half width x half height; less background), and the 10th
percentile (nearest part). Per frame: median depth of the frame, focal length and horizontal field of view.
This script only prepares the inputs (analysis env, about 10 min): out/private/depth/sample_{frames,boxes}.csv.gz.
Depth itself: depth_run.py (Depth Pro 2 in its own env, Depth Pro 1 in the analysis env).
  QOV_LABELS=renamed python depth_pro_sample.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QOV = Path(__file__).resolve().parents[1] / "analysis" / "qwen-open-vocab"
sys.path.insert(0, str(QOV))
import build_bv_vedb_data as B          # noqa: E402
import build_frame_stats as BF          # noqa: E402
import clutter_measures as C            # noqa: E402
from build_open_means import basic_of   # noqa: E402

OUT = QOV / "out" / "private" / "depth"
MODEL = "apple/DepthPro-hf"


def boxes_for(sample):
    cats = pd.read_csv(QOV / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain
    body = BF.BODY | set(cats[cats == "body_parts"].index)
    out = []
    for ds in ("bv", "vedb"):
        keys = sample[sample.dataset == ds][["video_id", "frame_number"]]
        ix = B.load_index(ds)
        ix["video_id"] = ix.video_id.astype(str)
        ix = ix.merge(keys, on=["video_id", "frame_number"])
        ix["cat"] = ix.label.map(basic_of(ix.label.unique())).fillna("")
        lab = ix.label.astype(str).str.lower()
        ix = ix[~(ix.cat.isin(body) | lab.isin(body) | lab.isin(B.FACE))].copy()
        ix["dataset"] = ds
        out.append(ix[["dataset", "video_id", "frame_number", "label", "cat", "format", "xmin", "ymin", "xmax", "ymax"]])
    return pd.concat(out, ignore_index=True)


def main():
    """Prepare once (analysis env): the frames and their boxes, for depth_run.py.
    default: the clutter sample -> sample_{frames,boxes}.csv.gz; --all: every 0.2 Hz frame of the manuscript analysis
    (frames.csv.gz, frames with at least one non-body-part box) -> all_{frames,boxes}.csv.gz, sorted by frame."""
    tag = "all" if "--all" in sys.argv else "sample"
    if tag == "all":
        S = pd.read_csv(B.OUT / "frames.csv.gz", usecols=["dataset", "video_id", "frame_number", "unit", "age_months"], low_memory=False)
    else:
        S = pd.read_csv(C.OUT / "frame_clutter.csv.gz", usecols=["dataset", "video_id", "frame_number", "unit", "age_months"])
    S["video_id"] = S.video_id.astype(str)
    S = S.sort_values(["dataset", "video_id", "frame_number"]).reset_index(drop=True)
    Bx = boxes_for(S).sort_values(["dataset", "video_id", "frame_number"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / f"{tag}_frames.csv.gz", index=False); Bx.to_csv(OUT / f"{tag}_boxes.csv.gz", index=False)
    print(f"{len(S):,} frames, {len(Bx):,} boxes ->", OUT)


if __name__ == "__main__":
    main()
