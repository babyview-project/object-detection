#!/usr/bin/env python3
"""frames_total.csv = ALL sampled frames per child (BabyView) or session (VEDB), the denominator of frame prevalence
(2026-11-23). Prevalence of category x = frames with >= 1 detection of x (each frame counted once, however many boxes)
/ all sampled frames, including frames in which Qwen returned no box at all. Before this, the denominator was the frames
with at least one box (BabyView 1,027,925 of 1,030,672 sampled; VEDB 207,969 of 207,972).

Frames sampled = the Qwen run manifests: BabyView annotation/gemini_full_run/out/private/manifest.csv (every 5th 1 fps
frame of 2025.2 BV-main, S00270001 excluded); VEDB annotation/qwen_pilot/out/private/vedb_manifest.csv restricted to the
adult sessions (the sessions in the adults box index).
Writes out/private/open[_vedb]_renamed[_things27]/frames_total.csv (subject, frames) and keeps the old file as
frames_total_detected.csv.
  python build_frames_total.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ANN = HERE.parents[1] / "annotation"
PRIV = HERE / "out" / "private"
VEDB_ADULTS = Path("/data2/dataset/babyview/related_data/vedb_1612/qwen3.8-27b_setupB_t1_pixbv_adults/boxes_index_renamed.csv.gz")


def unit_of(v: str) -> str:
    return v.split("_")[1] if v.startswith("session_") else v.split("_")[0]


def main():
    bv = pd.read_csv(ANN / "gemini_full_run" / "out" / "private" / "manifest.csv", usecols=["video_id"])
    ve = pd.read_csv(ANN / "qwen_pilot" / "out" / "private" / "vedb_manifest.csv", usecols=["video_id"])
    adults = set(pd.read_csv(VEDB_ADULTS, usecols=["video_id"]).video_id)
    ve = ve[ve.video_id.isin(adults)]
    tot = {"bv": bv.video_id.map(unit_of).value_counts(), "vedb": ve.video_id.map(unit_of).value_counts()}
    for d in sorted(PRIV.glob("open*_renamed*")):
        f = d / "frames_total.csv"
        if not f.exists():
            continue
        old = pd.read_csv(f, dtype={"subject": str}).set_index("subject").frames
        if not (d / "frames_total_detected.csv").exists():
            old.to_csv(d / "frames_total_detected.csv")
        new = tot["vedb" if "vedb" in d.name else "bv"].reindex(old.index)
        assert new.notna().all() and (new >= old).all(), d
        new.rename("frames").rename_axis("subject").to_csv(f)
        print(f"{d.name}: {old.sum():,} frames with a detection -> {new.sum():,} sampled frames")


if __name__ == "__main__":
    main()
