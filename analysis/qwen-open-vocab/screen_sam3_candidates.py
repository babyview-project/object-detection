#!/usr/bin/env python3
"""Screen the SAM 3 example candidates (make_background_examples.py candidates) before they are shown (2026-11-24):
NudeNet tiers as annotation/crowd_core182/screen_nudity.py (run in the nudenet venv) and YuNet faces (qwen venv).
Writes out/private/sam3_example_candidates/screen.csv (file, tier, face).
  /data/j7yang/venvs/nudenet/bin/python screen_sam3_candidates.py --nudity
  /data/j7yang/venvs/qwen/bin/python screen_sam3_candidates.py --faces
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE / "out" / "private" / "sam3_example_candidates"
sys.path.insert(0, str(HERE.parent / "talk-figures" / "unr-2026"))
import screen_crowd_tiles as SC  # noqa: E402

import pandas as pd  # noqa: E402

OUTF = D / "screen.csv"
if __name__ == "__main__":
    ps = sorted(D.glob("*.jpg"))
    t = pd.DataFrame({"path": [str(x) for x in ps], "file": [x.name for x in ps]})
    if OUTF.exists():
        t = t.merge(pd.read_csv(OUTF).drop(columns=["path"], errors="ignore"), on="file", how="left")
    if "--nudity" in sys.argv:
        t = SC.nudity(t)
    if "--faces" in sys.argv:
        t = SC.faces(t)
    t.to_csv(OUTF, index=False)
    print(len(t), t.get("tier").value_counts().to_dict() if "tier" in t else "", "faces:", int(t.get("face", t.path.isna()).fillna(False).sum()))
