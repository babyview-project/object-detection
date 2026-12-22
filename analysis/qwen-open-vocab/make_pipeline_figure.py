#!/usr/bin/env python3
"""Fig. 1B (2026-11-22): the pipeline, from the five datasets to the analyses. Vector schematic with example images
(BabyView / VEDB: Fig. 1A picks; crowd-valid BabyView crops) -> written to revision_private only.

Stages (columns): datasets -> objects (Qwen on egocentric video; human boxes in LVIS; whole images in THINGS and
ImageNet) -> a unified category set (WordNet mapping, validation, crowd verification) -> representations (DINOv3 crops,
category means, RDMs) -> analyses, Parts 1-3 in the order of the Results (frequency, content, structure). Numbers are read from the data where they are
pipeline-defined (category counts); dataset sizes match the dataset table.

  python make_pipeline_figure.py   ->  figures/manuscript[_things27]/fig1b_pipeline.{pdf,png} (+ manuscript draft copy)
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

import make_manuscript_figures as M

sys.path.insert(0, str(M.HERE.parent / "manuscript-2026" / "scripts"))
import make_dataset_overview_figure as OV                     # noqa: E402  (Fig. 1A picks and annotated frames)

FIG_W, UNIT_H = 7.0, 3.3        # inches per x unit / per y unit (the figure grows downward with its content)
DPI = 300
PICKS = json.loads((OV.OUT / "picks.json").read_text())
CROPS = M.HERE.parent / "talk-figures" / "unr-2026" / "figures" / "private" / "montages" / "picks"
CROP_SHOW = [("dog", "real"), ("cow", "picture"), ("rabbit", "toy"), ("teapot", "real")]   # crowd-valid BabyView crops
FD = M.HERE / "results" / ("figure_data_things27" if M.FS.DOMAIN_ORDER[0] == "animal" else "figure_data")
MASK = "--mask" in sys.argv     # gray out BabyView / VEDB pixels (layout check without showing family images)

FS, ts = M.FS, M.ts
DATA = M.HERE.parents[1] / "data"
N_MAIN = sum(1 for l in open(DATA / "included_categories_qwen_core.txt") if l.strip())
N_CORE = sum(1 for l in open(DATA / "included_categories_qwen_core182.txt") if l.strip())   # rated in the crowd study
_CROWD = pd.read_csv(M.HERE.parents[1] / "annotation" / "crowd_core182" / "out" / "private" / "crowd" / "categories.csv")
N_RATED = len(_CROWD)   # 181 analyzed core categories (the manuscript's core count since 2026-12-21; one withdrawn, not named)
N_PASS = int(_CROWD.keep.sum())   # met the crowd rule (152; 150 after the 2 outdoor)
N_CORE = sum(1 for l in open(DATA / "included_categories_qwen_core182.txt") if l.strip())
B_X0, B_X1 = 0.006, 0.994        # outer box edges (axes fraction; make_fig1 aligns Fig. 1A to them)
INK, MUTED, LINE = "#222222", "#666666", "#B8BEC6"
OUTC = LINE                     # analysis boxes like every other step: color is kept for the datasets only


LH, PAD = 0.052, 0.045          # line height, top padding (axes fraction; print size 7 x 3.3 in)
TPAD = 0.012                    # text inset from the box edge (x units), the same on the left and the right
FIT = []                        # (text, box right edge): check_fit() keeps every line inside its box


def bh(lines, title_size=8, img_h=0.0):
    return PAD + 0.058 * bool(lines) + LH * max(len(lines) - 1, 0) + 0.040 + (img_h / UNIT_H + 0.018 if img_h else 0)


def _img(p, gray):
    im = Image.open(p).convert("RGB")
    return Image.new("RGB", im.size, (150, 150, 150)) if gray else im


def strip(paths, w_in, h_in, gray=False):
    """Images filled to w_in x h_in (Fig. 1A's row filler: same height, one center-crop factor)."""
    W, H = round(w_in * DPI), round(h_in * DPI)
    tiles = OV.fill_row([p if isinstance(p, Image.Image) else (_img(p, gray) if gray else str(p)) for p in paths], H, W,
                        round(0.03 * DPI))
    c = Image.new("RGB", (W, H), "white"); x = 0
    for t in tiles:
        c.paste(t, (x, 0)); x += t.width + round(0.03 * DPI)
    return c


def box(ax, x, ytop, w, title, lines=(), color=LINE, fill="white", tsize=8, lsize=7, chip=None, img=None, img_h=0.0,
        draw=None, img_w=None, h_force=None):
    """Box with its top at ytop; height from its text (+ an image of img_h inches below it). Returns (ybottom, ymid).
    img: PIL image filled to the box's inner width; draw(ax, extent) adds vector marks on it."""
    h = h_force or bh(lines, img_h=img_h if img is not None else 0); y = ytop - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.010", lw=0.9, ec=color, fc=fill))  # noqa
    tx = x + TPAD
    if chip:
        ax.add_patch(FancyBboxPatch((x + 0.010, ytop - PAD - 0.018), 0.010, 0.036, boxstyle="round,pad=0,rounding_size=0.002",
                                    lw=0, fc=chip)); tx = x + 0.026
    FIT.append((ax.text(tx, ytop - PAD, title, fontsize=tsize, fontweight="bold", color=INK, va="center", ha="left"), x + w))
    for k, l in enumerate(lines):
        FIT.append((ax.text(x + TPAD, ytop - PAD - 0.058 - k * LH, l, fontsize=lsize, color=MUTED, va="center", ha="left"),
                    x + w))
    if img is not None:
        iw = (img_w / FIG_W) if img_w else w - 0.024                  # image width (x units), centered in the box
        ext = (x + (w - iw) / 2, x + (w + iw) / 2, y + 0.016, y + 0.016 + img_h / UNIT_H)
        ax.imshow(img, extent=ext, aspect="auto", interpolation="none", zorder=3)
        if draw:
            draw(ax, ext)
    return y, y + h / 2


def grid(paths, cols, tile_in, gap_in=0.04, gray=False):
    """Square tiles in a grid (cols per row), tile_in inches each."""
    T, g = round(tile_in * DPI), round(gap_in * DPI); rows = -(-len(paths) // cols)
    c = Image.new("RGB", (cols * T + (cols - 1) * g, rows * T + (rows - 1) * g), "white")
    for k, p in enumerate(paths):
        im = p if isinstance(p, Image.Image) else _img(p, gray); r = min(im.size); im = im.crop(((im.width - r) // 2, (im.height - r) // 2,
                                                           (im.width + r) // 2, (im.height + r) // 2))
        c.paste(im.resize((T, T), Image.LANCZOS), ((k % cols) * (T + g), (k // cols) * (T + g)))
    return c


def bv_zoom(spec, pad=0.08):
    """Fig. 1A's annotated BabyView frame cropped to its depicted objects (the book), 4:3 if possible; boxes shifted.
    The crop is written next to Fig. 1A's private outputs."""
    im = Image.open(spec["path"]).convert("RGB")
    dep = [b for b in spec["boxes"] if len(b) > 5 and b[5] != "real" and str(b[4]).lower() in OV.MAIN_SET]
    x0 = min(b[0] for b in dep); y0 = min(b[1] for b in dep); x1 = max(b[2] for b in dep); y1 = max(b[3] for b in dep)
    w, h = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
    w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
    w, h = min(w, im.width), min(h, im.height)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L = int(min(max(cx - w / 2, 0), im.width - w)); T = int(min(max(cy - h / 2, 0), im.height - h))
    crop = im.crop((L, T, L + int(w), T + int(h)))
    path = OV.OUT / "fig1b_bv_zoom.jpg"; crop.save(path, quality=95)
    boxes = []
    for b in spec["boxes"]:
        bx = [max(b[0] - L, 0), max(b[1] - T, 0), min(b[2] - L, w), min(b[3] - T, h)]
        if bx[2] - bx[0] > 4 and bx[3] - bx[1] > 4:
            boxes.append(bx + list(b[4:]))
    return dict(path=str(path), source=spec["source"] + " (zoomed to the book)", boxes=boxes)


def rdm_image(px=300):
    """BabyView RDM (categories sorted by domain) as an image, viridis, 2-98th percentile range."""
    import matplotlib as mpl
    d = pd.read_csv(FD / "fig5a_rdms.csv"); d = d[d.dataset == "bv"]
    dom = pd.concat([d[["category_a", "domain_a"]].set_axis(["c", "d"], axis=1),
                     d[["category_b", "domain_b"]].set_axis(["c", "d"], axis=1)]).drop_duplicates("c")
    rank = {k: i for i, k in enumerate(M.FS.DOMAIN_ORDER)}
    cats = dom.assign(r=dom.d.map(rank)).sort_values(["r", "c"]).c.tolist(); ix = {c: i for i, c in enumerate(cats)}
    R = np.zeros((len(cats), len(cats)))
    for r in d.itertuples():
        R[ix[r.category_a], ix[r.category_b]] = R[ix[r.category_b], ix[r.category_a]] = r.cosine_distance
    off = R[~np.eye(len(cats), dtype=bool)]
    lo, hi = np.percentile(off, 2), np.percentile(off, 98)
    rgb = (mpl.colormaps["viridis"](np.clip((R - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((px, px), Image.NEAREST)


def lvis_crops(n=4):
    """Square crops of the largest LVIS human boxes (one per name) in Fig. 1A's annotated LVIS image."""
    a = PICKS["annotated"]["LVIS"]; im = Image.open(a["path"]).convert("RGB"); out, seen = [], set()
    for b in sorted(a["boxes"], key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        nm = str(b[4]).replace("_", " ").split("(")[0].strip().lower()
        if nm not in seen and min(b[2] - b[0], b[3] - b[1]) > 25:
            cx, cy, r = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) / 2
            seen.add(nm); out.append(im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r))))
        if len(out) == n:
            break
    return out


def check_fit(fig):
    """Every box's text must end at least TPAD inside the box's right edge (as it starts TPAD inside its left edge)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); bad = []
    for t, xr in FIT:
        ax = t.axes; x1 = ax.transData.inverted().transform(t.get_window_extent(r))[1, 0]
        if x1 > xr - TPAD:
            bad.append(f"{t.get_text()!r} ends {x1 - (xr - TPAD):+.4f} past the inset")
    assert not bad, "text too wide for its box:\n  " + "\n  ".join(bad)
    print(f"check_fit: {len(FIT)} lines inside their boxes")


def inner_w(w):
    return (w - 0.024) * FIG_W


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.2, color="#7A838D",
                                 shrinkA=0, shrinkB=0.5))


def line(ax, xs, ys):
    ax.plot(xs, ys, color="#7A838D", lw=1.2, solid_capstyle="butt", solid_joinstyle="miter")


def box_h(lines, img_h=0.0, img=None):
    return bh(lines, img_h=img_h if img is not None else 0)


def place(ax, x, w, specs, top, bottom, tops=None, heights=None):
    """Boxes of one column, spread evenly between top and bottom (equal gaps), or at given tops / heights.
    specs: (title, lines, kwargs). Returns [(ytop, ybottom, ymid)]."""
    hs = heights or [box_h(l, kw.get("img_h", 0), kw.get("img")) for _, l, kw in specs]
    if tops is None:
        gap = (top - bottom - sum(hs)) / max(len(specs) - 1, 1)
        tops, y = [], top
        for h in hs:
            tops.append(y); y -= h + gap
    out = []
    for (ti, l, kw), t, h in zip(specs, tops, hs):
        yb, m = box(ax, x, t, w, ti, l, h_force=h if heights else None, **kw); out.append((t, yb, m))
    return out


def build(target=None):
    """Draw the pipeline into `target` (a figure or subfigure of build()'s returned height) or a new figure.
    Returns (figure, height in inches)."""
    C = FS.DS_COLOR; FIT.clear()
    fig = target if target is not None else plt.figure(figsize=(FIG_W, UNIT_H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.axis("off")
    CW, CG = (B_X1 - B_X0 - 4 * 0.030) / 5, 0.030                 # five equal columns, equal gaps (the buses sit mid-gap)
    X = [B_X0 + k * (CW + CG) for k in range(5)]; W = [CW] * 5; GAP = 0.030; TOP = 0.93
    for x, h in zip(X, ("1  Datasets", "2  Objects", "3  Unified category set", "4  Representations", "5  Analyses")):
        ax.text(x, 0.975, h, fontsize=8.5, fontweight="bold", color=INK, va="center")
    # images (examples of each dataset are in Fig. 1A; here only what each step produces)
    a = bv_zoom(PICKS["annotated"]["BabyView"]); fr = _img(a["path"], MASK)   # Fig. 1A's BabyView frame, zoomed
    QH = 0.58; QW = min(QH * fr.width / fr.height, inner_w(W[1]))

    def qboxes(ax, ext):                                        # Qwen's boxes (dashed) and two labels, vector
        sx = (ext[1] - ext[0]) / fr.width; sy = (ext[3] - ext[2]) / fr.height
        bx, lab = OV.annotations(a, round(QH * DPI), DPI)
        for x0, y0, x1, y1 in bx:
            ax.add_patch(Rectangle((ext[0] + x0 * sx, ext[3] - y1 * sy), (x1 - x0) * sx, (y1 - y0) * sy, fill=False,
                                   ec=OV.BOX_COLOR, lw=0.7, ls=(0, (2.5, 1.5)), zorder=4))
        for tx, ty, txt in lab[:3]:
            ax.text(ext[0] + tx * sx, ext[3] - ty * sy, txt, fontsize=5.5, color=OV.BOX_COLOR, va="top", ha="left", zorder=5,
                    bbox=dict(boxstyle="square,pad=0.12", fc="#141414", ec="none"))
    cand = pd.read_csv(CROPS / "candidates.csv"); cand = cand[(cand.dataset == "bv") & (cand.crowd_score == 1)]
    fm = {"photo": "picture", "drawing": "picture"}
    crops = []
    for cat, f in CROP_SHOW:
        c = cand[(cand.category == cat) & (cand.qwen_format.map(lambda v: fm.get(v, v)) == f)].drop_duplicates("file")
        if len(c):
            crops.append(CROPS / c.file.iloc[0])
    CT = (inner_w(W[3]) - 2 * 0.04) / 3                         # crop tile (inches): three in a row
    ST = (inner_w(W[1]) - 3 * 0.04) / 4                         # small tiles: four in a row
    cols = {
        0: [(n, ls, dict(color=C[k], chip=C[k])) for n, k, ls in
            [("BabyView", "bv", ["1.03M frames"]),
             ("VEDB", "vedb", ["208K frames"]),
             ("LVIS", "lvis", ["120K images"]),
             ("THINGS", "things", ["26K images"]),
             ("ImageNet", "imagenet", ["1.33M images"])]],
        1: [("Qwen annotations", ["Qwen3.8-27B: each", "object's box, name and", "format (real, toy,", "picture or screen)"],
             dict(img=fr, img_h=QH, img_w=QW, draw=qboxes)),
            ("Human boxes", ["objects outlined by", "people in scene photos"], dict(color=C["lvis"], chip=C["lvis"],
                                                       img=grid(lvis_crops(), 4, ST), img_h=ST)),
            ("Image labels", ["whole image, one", "object per image"], dict(color=C["things"], chip=C["things"],
                                                            img=grid(PICKS["THINGS"][:2] + PICKS["ImageNet"][:2], 4, ST),
                                                            img_h=ST))],
        2: [("WordNet mapping", ["names to shared", "categories, e.g.", "plush toy \u2192 teddy bear"], {}),
            ("Shared categories", [f"{N_RATED} categories found", "in all five datasets"], {}),
            ("Validation", ["checked by trained", "coders and crowd", f"raters; {N_PASS} passed,", f"{N_MAIN} used in all analyses"], {})],
        3: [("Object crops", ["each detected object,", "cut from its image"],
             dict(img=grid(crops[:3], 3, CT, gray=MASK), img_h=CT)),
            ("DINOv3 features", ["self-supervised", "embedding of each crop"], {}),
            ("Category means", ["average embedding per", "category and dataset"], {}),
            ("RDMs", ["distances between all", "pairs of categories"], {})],
        4: [(t, ls, dict(color=OUTC)) for t, ls in
            [("Frequency", ["which objects children", "see, and how often"]),
             ("Content", ["what children's views", "of objects look like"]),
             ("Structure", ["how categories group", "into domains"])]],
    }
    # every column spans TOP..BOTTOM (the tallest column sets it; the others spread their boxes evenly)
    need = {k: sum(box_h(l, kw.get("img_h", 0), kw.get("img")) for _, l, kw in v) + GAP * (len(v) - 1)
            for k, v in cols.items() if k != 4}
    BOTTOM = TOP - max(need.values())
    P = {k: place(ax, X[k], W[k], cols[k], TOP, BOTTOM) for k in range(4)}
    mid = dict(zip(("bv", "vedb", "lvis", "things", "imagenet"), [p[2] for p in P[0]]))
    # column 5: each part exactly level with the representation it comes from (crops / means / RDMs)
    src = [P[3][0], P[3][2], P[3][3]]                           # same tops; Part 1 keeps its own (text) height
    h5 = [box_h(l) for _, l, _ in cols[4]]
    P[4] = place(ax, X[4], W[4], cols[4], TOP, BOTTOM, tops=[t for t, _, _ in src],
                 heights=[h5[0], src[1][0] - src[1][1], src[2][0] - src[2][1]])
    (_, _, mq), (_, _, ml), (_, _, mt) = P[1]
    # 1 -> 2: straight where the target box spans the source's level, otherwise an elbow through a bus
    b1 = X[0] + W[0] + 0.015
    for srcs, (tt, tb, tm) in ((("bv", "vedb"), P[1][0]), (("lvis",), P[1][1]), (("things", "imagenet"), P[1][2])):
        bent = [k for k in srcs if not tb + 0.03 < mid[k] < tt - 0.03]
        for k in srcs:
            if k not in bent:
                arrow(ax, X[0] + W[0], mid[k], X[1], mid[k])
        if bent:
            for k in bent:
                line(ax, [X[0] + W[0], b1], [mid[k], mid[k]])
            ys = [mid[k] for k in bent] + [tm]
            line(ax, [b1, b1], [min(ys), max(ys)])
            arrow(ax, b1, tm, X[1], tm)
    # 2 -> 3
    (_, y1, m1), (t2, y2, _), (t3, y3, m3) = P[2]
    bus = X[1] + W[1] + 0.015
    for m in (mq, ml, mt):
        line(ax, [X[1] + W[1], bus], [m, m])
    line(ax, [bus, bus], [mt, max(mq, m1)])
    arrow(ax, bus, m1, X[2], m1)
    arrow(ax, X[2] + W[2] / 2, y1, X[2] + W[2] / 2, t2); arrow(ax, X[2] + W[2] / 2, y2, X[2] + W[2] / 2, t3)
    # 3 -> 4 and down column 4
    tops = P[3]
    for (_, yba, _), (ytb, _, _) in zip(tops[:-1], tops[1:]):
        arrow(ax, X[3] + W[3] / 2, yba, X[3] + W[3] / 2, ytb)
    bus2 = X[2] + W[2] + 0.015
    line(ax, [X[2] + W[2], bus2], [m3, m3])
    line(ax, [bus2, bus2], [m3, tops[0][2]])
    arrow(ax, bus2, tops[0][2], X[3], tops[0][2])
    # 4 -> 5: horizontal
    for (_, _, m) in P[4]:
        arrow(ax, X[3] + W[3], m, X[4], m)
    ylo = min(p[1] for v in P.values() for p in v) - 0.02
    ax.set_ylim(ylo, 1)
    if target is None:
        fig.set_size_inches(FIG_W, UNIT_H * (1 - ylo))                       # same inches per unit
    return fig, UNIT_H * (1 - ylo)


def main():
    FS.apply(); plt.rcParams["font.size"] = 7
    fig, _ = build(); check_fit(fig)
    if MASK:
        fig.savefig(OV.OUT / "masked" / "fig1b_pipeline_masked.png", dpi=150); print("wrote masked check"); return
    out = M.DRAFT / "fig1b_pipeline"          # private only: it shows BabyView / VEDB images (never under figures/)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix("." + ext), dpi=300)
    print("wrote", out)

if __name__ == "__main__":
    main()
