#!/usr/bin/env python3
"""Nudity screen of every crowd-study image (task, checks, practice), run locally with NudeNet (no image leaves the
machine). Added 2026-11-18 after a participant reported a naked child in a bathtub crop.

Each image gets NudeNet detections; we keep the max score per class. Risk tiers:
  high    any of genitalia / buttocks / anus / breast (female or male) EXPOSED >= HIGH (0.20)
  medium  belly or armpits EXPOSED >= MED (0.30), or any 'high' class >= 0.10
  low     otherwise
NudeNet is trained on adults, so a low score is NOT clearance: every image still needs a human look (contact sheets,
high and medium first). Bathtub crops (already quarantined) are included to see whether the screen catches the report.
Output: out/private/nudity_screen.csv (private: file names only, no images)
  /data/j7yang/venvs/nudenet/bin/python screen_nudity.py
"""
from pathlib import Path

import collections
import csv
from nudenet import NudeDetector

HERE = Path(__file__).resolve().parent
IMG = HERE / "out" / "private" / "img"
HIGH_CLASSES = ["FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED",
                "FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED"]
MED_CLASSES = ["BELLY_EXPOSED", "ARMPITS_EXPOSED"]
HIGH, MED = 0.20, 0.30


def main():
    files = sorted(IMG.rglob("*.jpg"))
    det = NudeDetector()
    rows = []
    for i, f in enumerate(files):
        s = {}
        for d in det.detect(str(f)):
            s[d["class"]] = max(s.get(d["class"], 0.0), float(d["score"]))
        hi = max([s.get(c, 0.0) for c in HIGH_CLASSES]); me = max([s.get(c, 0.0) for c in MED_CLASSES])
        tier = "high" if hi >= HIGH else "medium" if (me >= MED or hi >= 0.10) else "low"
        rel = f.relative_to(IMG)
        rows.append(dict(file=str(rel), kind=rel.parts[0], category=rel.parts[1] if rel.parts[0] == "task" else "",
                         tier=tier, max_high=hi, max_medium=me,
                         classes=";".join(f"{k}:{v:.2f}" for k, v in sorted(s.items(), key=lambda x: -x[1]))))
        if i % 500 == 0:
            print(i, len(files), flush=True)
    rows.sort(key=lambda r: (-r["max_high"], -r["max_medium"]))
    with open(HERE / "out" / "private" / "nudity_screen.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    C = collections.Counter
    print("tiers:", dict(C(r["tier"] for r in rows)))
    print("by kind:", dict(C((r["kind"], r["tier"]) for r in rows)))
    print("bathtub:", dict(C(r["tier"] for r in rows if r["category"] == "bathtub")))
    print("categories with high/medium:", C(r["category"] or r["kind"] for r in rows if r["tier"] != "low").most_common(25))
    print("top 15:", [(r["file"], round(r["max_high"], 2), r["classes"][:60]) for r in rows[:15]])

if __name__ == "__main__":
    main()
