#!/usr/bin/env python3
"""Incident follow-up (2026-11-18): local NudeNet screen of the BabyView 2025.2 frames (extracted_frames_1fps; the
family-requested blackouts are already applied there). Stage 1: every STEP-th frame (5 = one per 5 s).
Sharded by video (--shard i --nshards n); resumable (one CSV per video, written when the video is done).
Per video CSV: frame, max_high, belly, classes (only frames with any exposed-class score >= 0.10 are written).
PRIVATE output (points to sensitive frames): /data2/j7yang/object-detection-offload/incident_screen_2025_2/
  nice -n 19 /data/j7yang/venvs/nudenet/bin/python screen_nudity_dataset.py --shard 0 --nshards 16 [--step 5]
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2  # noqa: E402
import nudenet  # noqa: E402
import onnxruntime as ort  # noqa: E402
from nudenet import NudeDetector  # noqa: E402

cv2.setNumThreads(1)


def detector():
    """NudeDetector with a single-threaded ONNX session (the default uses every core: 16 shards x 128 threads)."""
    det = NudeDetector()
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    det.onnx_session = ort.InferenceSession(os.path.join(os.path.dirname(nudenet.__file__), "320n.onnx"), so,
                                            providers=["CPUExecutionProvider"])
    return det

ROOT = Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps")
OUT = Path("/data2/j7yang/object-detection-offload/incident_screen_2025_2")
HI = ["FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED", "FEMALE_BREAST_EXPOSED",
      "MALE_BREAST_EXPOSED"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--step", type=int, default=5)
    a = ap.parse_args()
    out = OUT / f"step{a.step}"; out.mkdir(parents=True, exist_ok=True)
    videos = sorted(os.listdir(ROOT))[a.shard::a.nshards]
    det = detector()
    for k, v in enumerate(videos):
        dst = out / f"{v}.csv"
        if dst.exists():
            continue
        rows = []
        for f in sorted((ROOT / v).glob("*.jpg")):
            n = int(f.stem)
            if n % a.step:
                continue
            try:
                ds = det.detect(str(f))
            except Exception:
                continue
            s = {}
            for d in ds:
                if d["class"].endswith("_EXPOSED"):
                    s[d["class"]] = max(s.get(d["class"], 0.0), float(d["score"]))
            hi = max([s.get(c, 0.0) for c in HI]); be = s.get("BELLY_EXPOSED", 0.0)
            if max(s.values(), default=0) >= 0.10:
                rows.append((n, round(hi, 3), round(be, 3), ";".join(f"{c}:{x:.2f}" for c, x in sorted(s.items(), key=lambda t: -t[1]))))
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["frame", "max_high", "belly", "classes"]); w.writerows(rows)
        tmp.rename(dst)
        if k % 25 == 0:
            print(f"shard {a.shard}: {k}/{len(videos)} videos", flush=True)


if __name__ == "__main__":
    main()
