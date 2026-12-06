#!/usr/bin/env python3
"""Step 2 of the similar/dissimilar BabyView tiles (2026-11-24): screen every square window written by
make_talk_montages.py --only export_crowd_tiles, since a window shows more of the frame than the crowd-rated crop.
  --nudity  NudeNet, same tiers as annotation/crowd_core182/screen_nudity.py (a "low" tier is not clearance)
  --faces   OpenCV YuNet at 1x and 2x (face_check.py), face if score >= .6
Both write into figures/private/montages/crowd_tiles/screen.csv (item_id, category, tier, max_high, max_medium, yunet, face).
  /data/j7yang/venvs/nudenet/bin/python screen_crowd_tiles.py --nudity
  /data/j7yang/venvs/qwen/bin/python screen_crowd_tiles.py --faces
The final tiles are also reviewed by eye.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "figures" / "private" / "montages" / "crowd_tiles"
CC = HERE.parents[2] / "annotation" / "crowd_core182"
OUTF = D / "screen.csv"


def table():
    paths = sorted(D.glob("*/*.jpg"))
    t = pd.DataFrame({"path": [str(p) for p in paths], "item_id": [p.stem for p in paths], "category": [p.parent.name for p in paths]})
    if OUTF.exists():
        old = pd.read_csv(OUTF).drop(columns=["category"], errors="ignore")
        t = t.merge(old.drop(columns=["path"], errors="ignore"), on="item_id", how="left")
    return t


def nudity(t):
    sys.path.insert(0, str(CC))
    import os
    import nudenet
    import onnxruntime as ort
    from nudenet import NudeDetector
    from screen_nudity import HIGH, HIGH_CLASSES, MED, MED_CLASSES
    det = NudeDetector()
    so = ort.SessionOptions(); so.intra_op_num_threads = 8; so.inter_op_num_threads = 1      # shared machine
    det.onnx_session = ort.InferenceSession(os.path.join(os.path.dirname(nudenet.__file__), "320n.onnx"), so,
                                            providers=["CPUExecutionProvider"])
    tiers, his, mes = [], [], []
    for p in t.path:
        s = {}
        for d in det.detect(p):
            s[d["class"]] = max(s.get(d["class"], 0.0), float(d["score"]))
        hi = max([s.get(c, 0.0) for c in HIGH_CLASSES]); me = max([s.get(c, 0.0) for c in MED_CLASSES])
        tiers.append("high" if hi >= HIGH else "medium" if (me >= MED or hi >= 0.10) else "low"); his.append(hi); mes.append(me)
    t["tier"], t["max_high"], t["max_medium"] = tiers, his, mes
    return t


def faces(t):
    sys.path.insert(0, str(CC))
    from face_check import YUNET_MIN, yunet
    t["yunet"] = yunet(list(t.path)); t["face"] = t.yunet >= YUNET_MIN
    return t


if __name__ == "__main__":
    t = table()
    if "--nudity" in sys.argv:
        t = nudity(t)
    if "--faces" in sys.argv:
        t = faces(t)
    t.to_csv(OUTF, index=False)
    print(len(t), "windows;", t.get("tier", pd.Series(dtype=str)).value_counts().to_dict(),
          "faces:", int(t.get("face", pd.Series(dtype=bool)).fillna(False).sum()))
