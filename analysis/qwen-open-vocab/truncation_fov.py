#!/usr/bin/env python3
"""Is children's higher truncation an artifact of the cameras' fields of view? (2026-12-04)

BabyView frames are portrait, 70 deg wide x 118 deg tall (GoPro Hero Bones, frames 512 x 910); VEDB frames are
landscape, 101 deg wide (4 mm lens, 551 sessions) or 125 deg (3.6 mm fisheye, 166 sessions) at 2048 x 1536, so
about 76 or 94 deg tall. A narrower view cuts more objects at its sides. Two checks on the main-set boxes
(same boxes and rule as the paper: truncated = box within 1% of a frame edge):
  1 by edge: share truncated at the left/right edges vs at the top/bottom edges;
  2 matched window: both datasets cut to the same angular window, 70 deg wide x 76 deg tall (the narrower of the two
    cameras in each direction), with angle taken as linear in pixels from the center (equidistant lens model;
    VEDB lens per session from vignetting, out/private/depth/vedb_vignetting.csv). Boxes whose center falls in the
    window are kept; truncated = box reaches within 1% of the window's edge.
Per child / session (>= 20 boxes in the cell), mean over units +- SE, overall and per THINGS-27 domain.
Output: results/depth/truncation_fov.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python truncation_fov.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_bv_vedb_data import FRAME_WH, load_index, unit_of  # noqa: E402
from build_open_means import basic_of  # noqa: E402

MAIN = {l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()}
DOM = pd.read_csv(HERE / "out/private/open_renamed_things27/categories.csv", index_col=0).domain.to_dict()
FOV = {"bv": (70.0, 118.0)}
VEDB_H = {"4mm": 101.0, "3.6mm": 125.0}
WIN = (70.0, 101.0 * 1536 / 2048)        # common window (deg): BabyView's width, VEDB 4 mm's height


def boxes(ds):
    ix = load_index(ds)
    ix["cat"] = ix.label.map(basic_of(ix.label.unique())).fillna("")
    ix = ix[ix.cat.isin(MAIN)].copy()
    ix["unit"] = ix.video_id.astype(str).map(unit_of)
    ix["domain"] = ix.cat.map(lambda c: DOM.get(c, "other")).map(lambda d: "other" if str(d).startswith("other") else d)
    return ix


def flags(ix, ds):
    W, H = FRAME_WH[ds]
    lr = (ix.xmin <= .01 * W) | (ix.xmax >= .99 * W); tb = (ix.ymin <= .01 * H) | (ix.ymax >= .99 * H)
    out = pd.DataFrame({"dataset": ds, "unit": ix.unit.values, "domain": ix.domain.values,
                        "edge": (lr | tb).values, "edge_lr": lr.values, "edge_tb": tb.values})
    if ds == "bv":
        hf, vf = FOV["bv"]; hfov = np.full(len(ix), hf); vfov = np.full(len(ix), vf)
    else:
        lens = pd.read_csv(HERE / "out/private/depth/vedb_vignetting.csv", dtype={"unit": str}).set_index("unit").lens_guess
        hfov = ix.unit.map(lens).map(VEDB_H).fillna(101.0).values; vfov = hfov * H / W
    hx = (W / 2) * WIN[0] / hfov; hy = (H / 2) * WIN[1] / vfov          # window half-sizes (px)
    cx, cy = (ix.xmin.values + ix.xmax.values) / 2 - W / 2, (ix.ymin.values + ix.ymax.values) / 2 - H / 2
    inside = (np.abs(cx) <= hx) & (np.abs(cy) <= hy)
    tol_x, tol_y = .01 * 2 * hx, .01 * 2 * hy
    m = ((ix.xmin.values - W / 2 <= -hx + tol_x) | (ix.xmax.values - W / 2 >= hx - tol_x) |
         (ix.ymin.values - H / 2 <= -hy + tol_y) | (ix.ymax.values - H / 2 >= hy - tol_y))
    out["in_window"] = inside; out["edge_matched"] = m
    return out


def summarize(f):
    rows = []
    for measure, sel in (("edge", None), ("edge_lr", None), ("edge_tb", None), ("edge_matched", "in_window")):
        d = f if sel is None else f[f[sel]]
        for dom in ["ALL"] + sorted(d.domain.unique()):
            x = d if dom == "ALL" else d[d.domain == dom]
            u = x.groupby(["dataset", "unit"])[measure].agg(["mean", "size"]).reset_index()
            u = u[u["size"] >= 20]
            s = u.groupby("dataset")["mean"].agg(["mean", "std", "count"])
            r = {"measure": measure, "domain": dom}
            for ds in ("bv", "vedb"):
                if ds in s.index:
                    r[f"{ds}_pct"] = 100 * s.loc[ds, "mean"]; r[f"{ds}_se"] = 100 * s.loc[ds, "std"] / np.sqrt(s.loc[ds, "count"])
                    r[f"{ds}_units"] = int(s.loc[ds, "count"])
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    f = pd.concat([flags(boxes(ds), ds) for ds in ("bv", "vedb")])
    print(f.groupby("dataset")[["in_window"]].mean())
    out = summarize(f)
    out["diff_pct"] = out.bv_pct - out.vedb_pct
    out.to_csv(HERE / "results/depth/truncation_fov.csv", index=False)
    print(out[out.domain.isin(["ALL", "furniture", "clothing", "animal"])].round(1).to_string())


if __name__ == "__main__":
    main()
