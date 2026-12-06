#!/usr/bin/env python3
"""Flag crops that show a human face, so none reaches Prolific. Two detectors, a crop is flagged if EITHER fires:
  yunet   OpenCV YuNet (face_detection_yunet_2023mar.onnx), on the crop at 1x and 2x, score >= YUNET_MIN
  sam3    SAM 3 prompted with "human face", score >= SAM_MIN (catches profiles, partial and baby faces YuNet misses)
Low thresholds on purpose: a false alarm only costs a spare candidate. The final selection is also reviewed by eye.

Inputs: every jpg under out/private/{candidates,practice,checks}/.  Output: out/private/faces.csv
  (path, yunet, sam3 = max scores; face = flagged)
  /data/j7yang/venvs/qwen/bin/python face_check.py --yunet          # CPU
  CUDA_VISIBLE_DEVICES=7 /data/j7yang/venvs/qwen/bin/python face_check.py --sam3
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "private"
YUNET = "/data/j7yang/models/yunet/face_detection_yunet_2023mar.onnx"
MODEL, CACHE = "facebook/sam3", "/data/j7yang/models/hf/hub"
YUNET_MIN, SAM_MIN, PROMPT = 0.6, 0.35, "human face"


def files():
    return sorted(str(p) for d in ("candidates", "practice", "checks") for p in (OUT / d).rglob("*.jpg"))


def yunet(paths):
    import cv2
    det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), score_threshold=0.3)
    out = []
    for p in paths:
        im = cv2.imread(p); best = 0.0
        for s in (1, 2):
            x = cv2.resize(im, None, fx=s, fy=s) if s != 1 else im
            det.setInputSize((x.shape[1], x.shape[0])); _, f = det.detect(x)
            if f is not None and len(f):
                best = max(best, float(f[:, -1].max()))
        out.append(best)
    return out


def sam3(paths):
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    proc = Sam3Processor.from_pretrained(MODEL, cache_dir=CACHE)
    model = Sam3Model.from_pretrained(MODEL, cache_dir=CACHE, dtype=torch.bfloat16).to("cuda:0").eval()
    out = []
    for s in range(0, len(paths), 16):
        ims = [Image.open(p).convert("RGB") for p in paths[s:s + 16]]
        inp = proc(images=ims, text=[PROMPT] * len(ims), return_tensors="pt").to("cuda:0")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            o = model(**inp)
        res = proc.post_process_instance_segmentation(o, threshold=0.1, mask_threshold=0.5, target_sizes=[i.size[::-1] for i in ims])
        out += [float(r["scores"].max()) if len(r["scores"]) else 0.0 for r in res]
        if s % 1600 == 0:
            print(f"  sam3 {s:,}/{len(paths):,}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yunet", action="store_true"); ap.add_argument("--sam3", action="store_true")
    a = ap.parse_args()
    f = OUT / "faces.csv"
    T = pd.read_csv(f).set_index("path") if f.exists() else pd.DataFrame(index=pd.Index([], name="path"))
    paths = files(); T = T.reindex(paths)
    for k in ("yunet", "sam3"):
        if k not in T:
            T[k] = np.nan
    for k, fn, on in (("yunet", yunet, a.yunet), ("sam3", sam3, a.sam3)):
        todo = [p for p in paths if pd.isna(T.at[p, k])]          # only crops not checked yet
        if on and todo:
            T.loc[todo, k] = fn(todo); print(f"{k}: {len(todo):,} crops checked", flush=True)
    T["face"] = (T.yunet.fillna(0) >= YUNET_MIN) | (T.sam3.fillna(0) >= SAM_MIN)
    T.reset_index().to_csv(f, index=False)
    print(f"{len(T):,} crops; flagged: yunet {(T.yunet >= YUNET_MIN).sum()}, sam3 {(T.sam3 >= SAM_MIN).sum()}, either {T.face.sum()}")


if __name__ == "__main__":
    main()
