#!/usr/bin/env python3
"""Split the crowd study into shorter sessions: each crop bucket's 182 categories into PARTS parts (default 4, about 45
pages each), so a participant does one part of one bucket.

Reads gallerize/annotations.csv (finalize.py: regular rows have shuffled_index = crop bucket 1/2) and writes
gallerize/annotations_{PARTS}part.csv, where a regular row's shuffled_index = (bucket - 1) * PARTS + part, so there are
2 x PARTS assignment groups (the server fills each with RATERS_PER_BUCKET people; 5 raters per crop is unchanged).
Check and practice rows are unchanged. Categories are dealt to parts round-robin within each CDI domain (shuffled with a
fixed seed), so every part has a mix of domains; both buckets use the same split. Also writes gallerize/parts_{PARTS}.csv
(category -> part). No images change.

  /data/j7yang/anaconda3/bin/python make_parts.py [--parts 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
REPO = HERE.parents[1]
GAL = HERE / "gallerize"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", type=int, default=4)
    k = ap.parse_args().parts
    A = pd.read_csv(GAL / "annotations.csv", dtype=str, keep_default_na=False)
    dom = pd.read_csv(REPO / "analysis" / "qwen-open-vocab" / "out" / "private" / "open_renamed" / "categories.csv",
                      index_col=0).domain
    reg = A.trial_type == "regular"
    cats = sorted(A[reg]["class"].unique())
    rng = np.random.default_rng(0); part = {}; n = 0
    for d in sorted({str(dom.get(c, "other")) for c in cats}):
        cs = [c for c in cats if str(dom.get(c, "other")) == d]; rng.shuffle(cs)
        for c in cs:
            part[c] = n % k + 1; n += 1                          # continue the deal across domains: parts stay equal
    A.loc[reg, "shuffled_index"] = [str((int(b) - 1) * k + part[c]) for b, c in zip(A[reg].shuffled_index, A[reg]["class"])]
    A["bucket_trial_index"] = (A.groupby(["trial_type", "shuffled_index"]).cumcount() + 1).astype(str)
    A.to_csv(GAL / f"annotations_{k}part.csv", index=False)
    P = pd.DataFrame({"category": cats, "part": [part[c] for c in cats], "domain": [dom.get(c, "other") for c in cats]})
    P.to_csv(GAL / f"parts_{k}.csv", index=False)
    g = A[reg].groupby("shuffled_index")
    print(f"{k} parts; groups: {g.ngroups}; categories per group {g['class'].nunique().to_dict()}; crops per group "
          f"{g.size().to_dict()}")
    print(P.groupby(["part", "domain"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
