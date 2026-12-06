#!/usr/bin/env python3
"""Rank the dataset nudity screen (screen_nudity_dataset.py) into video segments for human review by the BabyView team.

A frame is 'high' if any of genitalia / buttocks / anus / breast EXPOSED >= HIGH (.20). High frames closer than GAP
seconds join one segment. A segment's priority = number of high frames x mean max score (so long, confident runs come
first; single-frame hits, mostly false alarms on round skin-coloured objects, come last). Videos already
blackout-processed are marked. Frame numbers are seconds (1 fps).
PRIVATE output (points to sensitive frames): <screen dir>/segments_step<k>.csv, videos_step<k>.csv
  /data/j7yang/anaconda3/bin/python rank_screen_segments.py --step 5
"""
import argparse
import glob
import os

import pandas as pd

D = "/data2/j7yang/object-detection-offload/incident_screen_2025_2"
HIGH, GAP = 0.20, 30


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--step", type=int, default=5); a = ap.parse_args()
    segs = []
    files = sorted(glob.glob(f"{D}/step{a.step}/*.csv"))
    for f in files:
        v = os.path.basename(f)[:-4]
        x = pd.read_csv(f)
        x = x[x.max_high >= HIGH].sort_values("frame")
        if x.empty:
            continue
        g = (x.frame.diff() > GAP).cumsum()
        for _, s in x.groupby(g):
            segs.append(dict(video=v, subject=v[:9], blackout_processed="blackout_processed" in v, start_s=int(s.frame.min()),
                             end_s=int(s.frame.max()), high_frames=len(s), mean_score=round(s.max_high.mean(), 3),
                             max_score=round(s.max_high.max(), 3)))
    S = pd.DataFrame(segs)
    S["priority"] = S.high_frames * S.mean_score
    S["start"] = S.start_s.map(lambda t: f"{t // 60}:{t % 60:02d}"); S["end"] = S.end_s.map(lambda t: f"{t // 60}:{t % 60:02d}")
    S = S.sort_values("priority", ascending=False)
    S.to_csv(f"{D}/segments_step{a.step}.csv", index=False)
    V = S.groupby("video").agg(subject=("subject", "first"), segments=("start_s", "size"), high_frames=("high_frames", "sum"),
                               top_priority=("priority", "max")).sort_values("top_priority", ascending=False)
    V.to_csv(f"{D}/videos_step{a.step}.csv")
    multi = S[S.high_frames >= 3]
    print(f"{len(files)} videos screened; {V.shape[0]} with any high frame; {len(S)} segments "
          f"({len(multi)} with >= 3 high frames, in {multi.video.nunique()} videos, {multi.subject.nunique()} children)")
    print("segments by high frames:", S.high_frames.clip(upper=10).value_counts().sort_index().to_dict())
    inc = S[S.video.str.contains("recAJvn3aIXAdKMgA")]
    print("incident video segments (rank of", len(S), "):")
    for r in inc.itertuples():
        print(f"  {r.start}-{r.end} high_frames={r.high_frames} mean={r.mean_score} rank={S.index.get_loc(r.Index) + 1}")


if __name__ == "__main__":
    main()
