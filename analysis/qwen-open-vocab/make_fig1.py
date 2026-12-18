#!/usr/bin/env python3
"""Fig. 1 (2026-11-23): (A) dataset overview above (B) the pipeline, in one figure (one PDF, vector text, one image
object per tile) at print size, 7 in wide, short enough for one page with its caption.

(A) is make_dataset_overview_figure.draw (manuscript-2026/scripts; picks and annotated frames from its picks.json),
with shorter rows than the stand-alone version; (B) is make_pipeline_figure.build. Both show BabyView / VEDB images, so
the outputs go to revision_private only.

  QOV_LABELS=renamed QOV_CATS=core [QOV_DOMAINS=things27] python make_fig1.py [--mask]
  -> manuscript_revision/figures[_things27]/fig1_overview.{pdf,png}
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import make_pipeline_figure as PF  # noqa: E402

OV, M = PF.OV, PF.M
ROW_IN, ROW_SCALE = 0.62, {"BabyView": 1.6}     # (A) rows, inches; BabyView taller
LETTER_IN, GAP_IN = 0.20, 0.12                  # space for the panel letters; gap between the panels
EDGE_L = 0.20                                   # both panels' left edge (in): (A) row labels, (B) first column boxes;
                                                # the letters sit left of it. Right edge: (B)'s last box, = (A)'s images
B_X0, B_X1 = PF.B_X0, PF.B_X1                   # the pipeline's outer box edges (axes fraction; make_pipeline_figure)


def main():
    mask = "--mask" in sys.argv
    M.FS.apply(); plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    picks = json.loads((OV.OUT / "picks.json").read_text())
    ha = OV.overview_height(picks, ROW_IN, ROW_SCALE)
    W = PF.FIG_W
    wb = (W - EDGE_L) / B_X1                                  # (B) drawn this wide, flush right: its outer boxes span
    ob = W - wb                                               # EDGE_L .. W - (1 - B_X1) * wb
    edge_r = W - (1 - B_X1) * wb
    wa = edge_r - EDGE_L                                      # (A) drawn between the same edges
    PF.FIG_W = wb                                             # the pipeline's inch conversions use its own width
    tmp, hb = PF.build(); plt.close(tmp)                      # dry run: the pipeline's height
    hs = [LETTER_IN, ha, GAP_IN + LETTER_IN, hb]
    fig = plt.figure(figsize=(W, sum(hs)))
    sa_l, sa_row, sb_l, sb_row = fig.subfigures(4, 1, height_ratios=hs, hspace=0, wspace=0)
    for sf, letter in ((sa_l, "A"), (sb_l, "B")):
        sf.text(0.0, 0.05, letter, fontsize=11, fontweight="bold", va="bottom", ha="left")
    sa = sa_row.subfigures(1, 3, width_ratios=[EDGE_L, wa, W - edge_r], wspace=0, hspace=0)[1]
    sb = sb_row.subfigures(1, 2, width_ratios=[ob, wb], wspace=0, hspace=0)[1]
    OV.draw(sa, picks, wa, ROW_IN, PF.DPI, mask=mask, row_scale=ROW_SCALE)
    PF.build(sb); PF.check_fit(fig)
    print(f"plot edges (in): left {EDGE_L:.3f}, right {edge_r:.3f}; (A) images from {EDGE_L + OV.LABEL_IN:.3f}")
    if mask:
        fig.savefig(OV.OUT / "masked" / "fig1_overview_masked.png", dpi=150); print("wrote masked check"); return
    out = M.DRAFT / "fig1_overview"           # private only (family images)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix("." + ext), dpi=PF.DPI)
    print("wrote", out, f"({W} x {sum(hs):.2f} in)")


if __name__ == "__main__":
    main()
