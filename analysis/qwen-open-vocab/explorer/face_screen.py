#!/usr/bin/env python3
"""Face screen for the lab-internal explorer (2026-12-11). Same detectors and thresholds as the crowd study's screen
(annotation/crowd_core182/face_check.py): a face is found if EITHER fires, thresholds low on purpose.
  yunet   OpenCV YuNet, at 1x and 2x, score >= YUNET_MIN
  sam3    SAM 3 prompted with "human face", score >= SAM_MIN (profiles, partial and baby faces YuNet misses)

  crops   every explorer crop, cut at native resolution from its frame: a crop with a face is left out of the explorer
  frames  every explorer frame (full 512 x 910): each face found is blurred in the frame before the crops and the frame
          thumbnail are cut (build_explorer_data.py)

Reads the selection written by `build_explorer_data.py --keys-only` (OUT/keys_crops.csv, OUT/keys_frames.csv) and
caches results in OUT/face_crops.csv (row, yunet, sam3, face) and OUT/face_frames.csv (frame_key, detector, score,
x0, y0, x1, y1; one line per face found, frames without faces listed with detector "none"). Only items not yet in
the cache are run.

  CUDA_VISIBLE_DEVICES=7 /data/j7yang/venvs/qwen/bin/python face_screen.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

OUT = Path("/data2/j7yang/object-detection-offload/qwen_explorer")
FRAMES = Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps")
YUNET = "/data/j7yang/models/yunet/face_detection_yunet_2023mar.onnx"
MODEL, CACHE = "facebook/sam3", "/data/j7yang/models/hf/hub"
YUNET_MIN, SAM_MIN, PROMPT = 0.6, 0.35, "human face"     # as in face_check.py
BATCH = 16


def yunet_faces(ims):
    """Per image: list of (score, x0, y0, x1, y1) in the image's pixels, from YuNet at 1x and 2x."""
    import cv2
    det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), score_threshold=0.3)
    out = []
    for im in ims:
        a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR); found = []
        for s in (1, 2):
            x = cv2.resize(a, None, fx=s, fy=s) if s != 1 else a
            det.setInputSize((x.shape[1], x.shape[0])); _, f = det.detect(x)
            for r in (f if f is not None else []):
                found.append((float(r[-1]), r[0] / s, r[1] / s, (r[0] + r[2]) / s, (r[1] + r[3]) / s))
        out.append(found)
    return out


class Sam3Faces:
    def __init__(self):
        import torch
        from transformers import Sam3Model, Sam3Processor
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.torch = torch
        self.proc = Sam3Processor.from_pretrained(MODEL, cache_dir=CACHE)
        self.model = Sam3Model.from_pretrained(MODEL, cache_dir=CACHE, dtype=torch.bfloat16).to("cuda:0").eval()

    def __call__(self, ims):
        """Per image: list of (score, x0, y0, x1, y1)."""
        torch = self.torch
        inp = self.proc(images=ims, text=[PROMPT] * len(ims), return_tensors="pt").to("cuda:0")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            o = self.model(**inp)
        res = self.proc.post_process_instance_segmentation(o, threshold=0.1, mask_threshold=0.5,
                                                           target_sizes=[i.size[::-1] for i in ims])
        return [[(float(s), *map(float, b)) for s, b in zip(r["scores"], r["boxes"])] for r in res]


def frame(k):
    return Image.open(FRAMES / f"{k}.jpg").convert("RGB")


def main():
    kc, kf = pd.read_csv(OUT / "keys_crops.csv"), pd.read_csv(OUT / "keys_frames.csv")
    fc, ff = OUT / "face_crops.csv", OUT / "face_frames.csv"
    C = pd.read_csv(fc) if fc.exists() else pd.DataFrame(columns=["row", "yunet", "sam3", "face"])
    F = pd.read_csv(ff) if ff.exists() else pd.DataFrame(columns=["frame_key", "detector", "score", "x0", "y0", "x1", "y1"])
    todo_c = kc[~kc.row.isin(C.row)]
    todo_f = kf[~kf.frame_key.isin(F.frame_key)]
    print(f"to screen: {len(todo_c):,} of {len(kc):,} crops, {len(todo_f):,} of {len(kf):,} frames", flush=True)
    sam = Sam3Faces() if len(todo_c) or len(todo_f) else None

    rows = []
    for s in range(0, len(todo_c), BATCH):
        b = todo_c.iloc[s:s + BATCH]
        ims = []
        for r in b.itertuples(index=False):
            im = frame(r.frame_key)
            ims.append(im.crop((max(0, r.x0), max(0, r.y0), min(im.width, r.x1), min(im.height, r.y1))))
        yu, sm = yunet_faces(ims), sam(ims)
        for r, y, m in zip(b.itertuples(index=False), yu, sm):
            ys, ss = max([f[0] for f in y], default=0.0), max([f[0] for f in m], default=0.0)
            rows.append(dict(row=r.row, yunet=round(ys, 3), sam3=round(ss, 3), face=bool(ys >= YUNET_MIN or ss >= SAM_MIN)))
        if s % (BATCH * 100) == 0:
            print(f"  crops {s:,}/{len(todo_c):,}", flush=True)
    if rows:
        C = pd.concat([C, pd.DataFrame(rows)], ignore_index=True); C.to_csv(fc, index=False)

    rows = []
    for s in range(0, len(todo_f), BATCH):
        b = todo_f.iloc[s:s + BATCH]
        ims = [frame(k) for k in b.frame_key]
        yu, sm = yunet_faces(ims), sam(ims)
        for k, y, m in zip(b.frame_key, yu, sm):
            hits = [("yunet", f) for f in y if f[0] >= YUNET_MIN] + [("sam3", f) for f in m if f[0] >= SAM_MIN]
            rows += [dict(frame_key=k, detector=d, score=round(f[0], 3), x0=round(f[1]), y0=round(f[2]), x1=round(f[3]),
                          y1=round(f[4])) for d, f in hits] or [dict(frame_key=k, detector="none")]
        if s % (BATCH * 100) == 0:
            print(f"  frames {s:,}/{len(todo_f):,}", flush=True)
    if rows:
        F = pd.concat([F, pd.DataFrame(rows)], ignore_index=True); F.to_csv(ff, index=False)
    for p in (fc, ff):
        p.chmod(0o600)

    C = C[C.row.isin(kc.row)]; F = F[F.frame_key.isin(kf.frame_key)]
    nf = F[F.detector != "none"]
    print(f"crops: {len(C):,} screened, {int(C.face.sum()):,} with a face (left out); "
          f"frames: {F.frame_key.nunique():,} screened, {nf.frame_key.nunique():,} with a face ({len(nf):,} regions blurred)")


if __name__ == "__main__":
    main()
