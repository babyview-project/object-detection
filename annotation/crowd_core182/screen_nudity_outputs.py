#!/usr/bin/env python3
"""Incident follow-up (2026-11-18): local NudeNet screen of every BabyView image used outside the crowd study:
source frames of talk montages (UNR 2026), gold-set RA frames, category-audit RA items (incident_frames_to_screen.csv),
saved RDM-referent tiles, and composite figure files (screened in overlapping 400-px windows, since tiles are small).
Same tiers as screen_nudity.py; a low score is not clearance. Output: out/private/incident_outputs_screen.csv
  /data/j7yang/venvs/nudenet/bin/python screen_nudity_outputs.py
"""
import csv, tempfile
from pathlib import Path
from nudenet import NudeDetector
import cv2

HERE = Path(__file__).resolve().parent; P = HERE / "out" / "private"; ROOT = HERE.parents[1]
HI = ["FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED", "FEMALE_BREAST_EXPOSED",
      "MALE_BREAST_EXPOSED"]
COMPOSITES = ["analysis/qwen-open-vocab/out/private/montages_crossdataset", "analysis/qwen-open-vocab/out/private/depiction_montages",
              "annotation/gold_set/out/private/interview_deck", "analysis/talk-figures/unr-2026/figures/private/montages",
              "analysis/qwen-open-vocab/out/private/rdm_referents"]
import os, nudenet, onnxruntime as ort
det = NudeDetector()
_so = ort.SessionOptions(); _so.intra_op_num_threads = 8; _so.inter_op_num_threads = 1   # shared machine: cap threads
det.onnx_session = ort.InferenceSession(os.path.join(os.path.dirname(nudenet.__file__), "320n.onnx"), _so,
                                        providers=["CPUExecutionProvider"])
cv2.setNumThreads(1)


def score(path):
    s = {}
    for d in det.detect(str(path)):
        s[d["class"]] = max(s.get(d["class"], 0.0), float(d["score"]))
    return max([s.get(c, 0.0) for c in HI]), s.get("BELLY_EXPOSED", 0.0), s


def tier(hi, belly):
    return "high" if hi >= .2 else "medium" if (belly >= .3 or hi >= .1) else "low"


def main():
    jobs = [(r["frame_path"], r["used_in"]) for r in csv.DictReader(open(P / "incident_frames_to_screen.csv")) if r["frame_path"]]
    jobs += [(str(p), "rdm_referent_tile") for p in sorted((ROOT / "analysis/qwen-open-vocab/out/private/rdm_referents/tiles").glob("bv_*.jpg"))]
    comps = [p for d in COMPOSITES for p in sorted((ROOT / d).glob("*.*")) if p.suffix in (".jpg", ".png")]
    rows = []
    for i, (p, use) in enumerate(jobs):
        hi, be, s = score(p); rows.append(dict(file=p, used_in=use, window="", tier=tier(hi, be), max_high=hi, belly=be))
        if i % 1000 == 0:
            print(i, len(jobs), flush=True)
    tmp = Path(tempfile.mkdtemp())
    for p in comps:
        im = cv2.imread(str(p)); H, W = im.shape[:2]; best = (0, 0, "")
        for y in range(0, max(H - 200, 1), 200):
            for x in range(0, max(W - 200, 1), 200):
                cv2.imwrite(str(tmp / "w.jpg"), im[y:y + 400, x:x + 400])
                hi, be, _ = score(tmp / "w.jpg")
                if (hi, be) > best[:2]:
                    best = (hi, be, f"{x},{y}")
        rows.append(dict(file=str(p), used_in="composite_figure", window=best[2], tier=tier(*best[:2]), max_high=best[0], belly=best[1]))
    rows.sort(key=lambda r: (-r["max_high"], -r["belly"]))
    with open(P / "incident_outputs_screen.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print("tiers by use:", sorted(Counter((r["used_in"], r["tier"]) for r in rows).items()))


if __name__ == "__main__":
    main()
