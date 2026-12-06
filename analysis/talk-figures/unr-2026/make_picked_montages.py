#!/usr/bin/env python3
"""Manuscript montages from hand-picked tiles (2026-11-22; picks from make_montage_candidates.py's page).

Reads figures/private/montages/picks/picks.csv (panel, category, dataset, file) and writes, next to the earlier
montages, the hand-picked versions (same file names the manuscript copies, with a "_picked" suffix):
  similar_dissimilar_<things|lvis|imagenet|vedb>   per category: name, BabyView-vs-dataset cosine (results/main_set),
                                                   crowd precision; 6 BabyView tiles | 6 tiles of the dataset (2 x 3)
  fig3d_animals_by_format                          per animal: 3 x 3 BabyView tiles, border = Qwen's format
  grid_<a>_<b>                                     per category: 3 x 3 BabyView | 3 x 3 VEDB
  fig3b_most_depicted                              per category: % depicted (BabyView, VEDB), precision; 6 BabyView
                                                   depicted tiles | 3 VEDB tiles
Every BabyView tile was judged valid by the crowd; the label's crowd precision (share of a random sample of the
category's detections judged valid, 95% CI) states the error rate the montage does not show.
A panel is skipped (with a message) until every group in it has the number of picks asked for.

  python make_picked_montages.py
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import make_montage_candidates as MC
import make_talk_montages as MT

PK = MC.OUTD
T, G = 110, 3                      # tile size, gap
FONT = MT.FONT
PRINT_IN = {"similar_dissimilar": 7.0, "fig3d": 7.0, "grid": 3.4, "fig3b": 6.0}   # printed width of each panel (in): Fig. 3 at 0.85 textwidth


def f(sz):
    return ImageFont.truetype(FONT, int(sz))


def pt(points, width_px, print_in):
    """Font size in pixels that prints at `points` when the canvas is printed `print_in` inches wide."""
    return points * width_px / (print_in * 72)


def tile(path, fmt=None):
    im = MT._square(Image.open(PK / path).convert("RGB"), T)
    if fmt:                                                        # format border (Fig. 3 colors)
        t = Image.new("RGB", (T, T), MT.FMT.get({"photo": "picture", "drawing": "picture"}.get(fmt, fmt), MT.FMT["real"]))
        t.paste(im.resize((T - 8, T - 8)), (4, 4)); return t
    return im


def block(paths, cols, fmts=None):
    rows = -(-len(paths) // cols)
    b = Image.new("RGB", (cols * T + (cols - 1) * G, rows * T + (rows - 1) * G), "white")
    for k, p in enumerate(paths):
        b.paste(tile(p, fmts[k] if fmts else None), ((k % cols) * (T + G), (k // cols) * (T + G)))
    return b


def main():
    P = pd.read_csv(PK / "picks.csv"); C = pd.read_csv(PK / "candidates.csv")
    fmt = C.drop_duplicates("file").set_index("file").qwen_format.to_dict()
    prec = pd.read_csv(MC.CROWD / "crowd" / "keep_tiers.csv").set_index("category")
    cos = pd.read_csv(MT.Q / "results" / "main_set" / "similarity_categorywise.csv")
    gap = pd.read_csv(MT.Q / "results" / "crossdataset_renamed" / "depiction_gap_bv_vs_vedb.csv").set_index("category")

    def picks(panel, cat, ds):
        return P[(P.panel == panel) & (P.category == cat) & (P.dataset == ds)].file.tolist()

    def complete(panel):
        need = C[C.panel == panel].groupby(["category", "dataset"]).need.first()
        got = P[P.panel == panel].groupby(["category", "dataset"]).size().reindex(need.index).fillna(0)
        miss = need[got != need]
        if len(miss):
            print(f"skip {panel}: picks incomplete for", ", ".join(f"{c}/{d} {int(got[(c, d)])}/{n}" for (c, d), n in miss.items()))
        return not len(miss)

    def label(cat, extra=""):
        p = prec.loc[cat]
        return f"{cat}   precision {p.precision:.2f} [{p.ci_lo:.2f}, {p.ci_hi:.2f}]{extra}"

    out = {}
    for other, (sim, dis) in MT.STRATEGY.items():
        panel = f"similar_dissimilar_{other}"
        if not complete(panel):
            continue
        cw = cos[cos.other == other].set_index("category").cosine
        cols = []
        for title, cats in (("similar", sim), ("dissimilar", dis)):
            parts = [(f"{title}:  BabyView  |  {MT.OTHER_NAME[other]}", None)]
            for c in cats:
                row = Image.new("RGB", (2 * (3 * T + 2 * G) + 16, 2 * T + G), "white")      # 2 x 3 tiles per dataset
                row.paste(block(picks(panel, c, "bv"), 3), (0, 0)); row.paste(block(picks(panel, c, other), 3), (3 * T + 2 * G + 16, 0))
                parts.append((f"{c}  ({cw[c]:.2f})", row))       # cosine; crowd precision in the caption / SI
            cols.append(parts)
        out[panel] = cols
    for panel, items in out.items():
        W = 2 * (2 * (3 * T + 2 * G) + 16) + 60
        F9, F8 = pt(9, W, PRINT_IN["similar_dissimilar"]), pt(8, W, PRINT_IN["similar_dissimilar"])
        H = int(F9 * 1.8 + 5 * (2 * T + G + F8 * 1.5 + 14)) + 10
        img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
        for j, parts in enumerate(items):
            x = 10 + j * (W // 2); y = 6
            d.text((x, y), parts[0][0], fill=(30, 30, 30), font=f(F9)); y += int(F9 * 1.6)
            for lab, row in parts[1:]:
                d.text((x, y), lab, fill=(60, 60, 60), font=f(F8)); y += int(F8 * 1.35)
                img.paste(row, (x, y)); y += row.height + 14
        img.save(MT.OUT / f"{panel}_picked.jpg", quality=92); print("wrote", panel)

    panel = "fig3d_animals_by_format"
    if complete(panel):
        cats = MT.VAR_FORMAT_MAIN; bw = 3 * T + 2 * G
        W = 4 * (bw + 30) + 10; F8 = pt(8, W, PRINT_IN["fig3d"])
        img = Image.new("RGB", (W, int(2 * (bw + F8 * 1.6 + 20)) + 10), "white"); d = ImageDraw.Draw(img)
        for k, c in enumerate(cats):
            x, y = 10 + (k % 4) * (bw + 30), 10 + (k // 4) * int(bw + F8 * 1.6 + 20)
            fp = picks(panel, c, "bv")
            d.text((x, y), c, fill=(30, 30, 30), font=f(F8))
            img.paste(block(fp, 3, [fmt.get(p) for p in fp]), (x, y + int(F8 * 1.45)))
        img.save(MT.OUT / f"{panel}_picked.jpg", quality=92); print("wrote", panel)

    for a, b in MT.GRID_PAIRS_MAIN:
        panel = f"grid_{a}_{b}"
        if not complete(panel):
            continue
        bw = 3 * T + 2 * G
        W = 2 * bw + 60; F8 = pt(8, W, PRINT_IN["grid"]); hd = int(F8 * 2.8)
        img = Image.new("RGB", (W, 2 * (bw + hd + 16) + 10), "white"); d = ImageDraw.Draw(img)
        for k, c in enumerate((a, b)):
            y = 10 + k * (bw + hd + 16)
            d.text((10, y), c, fill=(30, 30, 30), font=f(F8))
            d.text((10, y + int(F8 * 1.35)), "child", fill=MT.DSC["bv"], font=f(F8)); d.text((bw + 50, y + int(F8 * 1.35)), "adult", fill=MT.DSC["vedb"], font=f(F8))
            img.paste(block(picks(panel, c, "bv"), 3), (10, y + hd)); img.paste(block(picks(panel, c, "vedb"), 3), (bw + 50, y + hd))
        img.save(MT.OUT / f"{panel}_picked.jpg", quality=92); print("wrote", panel)

    panel = "fig3b_most_depicted"
    if complete(panel):
        cats = C[C.panel == panel].category.drop_duplicates().tolist()
        nb, nv = 4, 2; lw_ = 3 * T; W = lw_ + (nb + nv) * (T + G) + 30
        F8 = pt(8, W, PRINT_IN["fig3b"]); top = int(F8 * 1.6)
        img = Image.new("RGB", (W, top + len(cats) * (T + 10) + 6), "white"); d = ImageDraw.Draw(img)
        d.text((lw_, 4), "child", fill=MT.DSC["bv"], font=f(F8)); d.text((lw_ + nb * (T + G) + 30, 4), "adult", fill=MT.DSC["vedb"], font=f(F8))
        for k, c in enumerate(cats):
            y = top + k * (T + 10); g = gap.loc[c]
            d.text((6, y + T / 2 - F8 * 1.1), c, fill=(30, 30, 30), font=f(F8))
            d.text((6, y + T / 2 + F8 * 0.1), f"{g.bv_depicted:.0%} vs {g.vedb_depicted:.0%}", fill=(90, 90, 90), font=f(F8 * 0.9))
            fp = picks(panel, c, "bv")[:nb]
            img.paste(block(fp, nb, [fmt.get(p) for p in fp]), (lw_, y))
            img.paste(block(picks(panel, c, "vedb")[:nv], nv), (lw_ + nb * (T + G) + 30, y))
        img.save(MT.OUT / f"{panel}_picked.jpg", quality=92); print("wrote", panel)


if __name__ == "__main__":
    main()
