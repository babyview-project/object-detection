#!/usr/bin/env python3
"""Incident follow-up (2026-11-18): risk-ordered list of the 0.2 Hz frames (list_step5.csv) for the rest of the Qwen
screen (screen_vlm.py --list step5r). Frames already answered in any vlm/out_*.jsonl are skipped by screen_vlm.py itself.
Order: tier 1 = NudeNet (step 5 or 1 fps) gave any exposed class >= .10; tier 2 = within 30 s of a tier-1 frame;
tier 3 = everything else. Within a tier, by video and time.
PRIVATE output: /data2/j7yang/object-detection-offload/incident_screen_2025_2/vlm/list_step5r.csv
  /data/j7yang/anaconda3/bin/python build_vlm_risk_list.py
"""
import glob
import os

import pandas as pd

D = "/data2/j7yang/object-detection-offload/incident_screen_2025_2"
NEAR = 30


def main():
    L = pd.read_csv(f"{D}/vlm/list_step5.csv")
    L["video"] = L.frame_path.str.split("/").str[-2]
    L["t"] = L.frame_path.str[-9:-4].astype(int)
    hits = {}
    for step in (5, 1):
        for f in glob.glob(f"{D}/step{step}/*.csv"):
            x = pd.read_csv(f, usecols=["frame"])
            if len(x):
                hits.setdefault(os.path.basename(f)[:-4], set()).update(x.frame.tolist())
    tier = []
    for v, t in zip(L.video, L.t):
        h = hits.get(v)
        if not h:
            tier.append(3)
        elif t in h:
            tier.append(1)
        elif any(abs(t - u) <= NEAR for u in h):
            tier.append(2)
        else:
            tier.append(3)
    L["tier"] = tier
    L = L.sort_values(["tier", "video", "t"]).reset_index(drop=True)
    L["uid"] = range(len(L)); L["source"] = "step5r"
    seen = set()
    for f in glob.glob(f"{D}/vlm/out_*.jsonl"):
        seen.update(pd.read_json(f, lines=True).frame_path)
    print("tiers:", L.tier.value_counts().sort_index().to_dict(), "| already answered:", int(L.frame_path.isin(seen).sum()))
    L[["frame_path", "uid", "source", "tier"]].to_csv(f"{D}/vlm/list_step5r.csv", index=False)


if __name__ == "__main__":
    main()
