#!/usr/bin/env python3
"""Exemplar grid for Fig. 4: one exemplar per category per dataset, under the dataset RDMs (2026-12-08 mock).

Categories (main set, mapped in every dataset): one per THINGS-27 domain (run with QOV_DOMAINS=things27) --
fish, potato, sock, chair, pillow (home decor), cup (container), spoon (tool), oven (electronic device), bus
(animal: fish, 96% depicted in BabyView vs 23% elsewhere; picks favor well-lit tiles, 2026-12-09)
(BabyView choices limited to categories with screened crowd-confirmed crops).
Sources (same as the talk montages, make_talk_montages.py):
  BabyView  crowd-confirmed crops (>= 3 of 4 raters), square window passed the automated privacy screens (no YuNet face)
  VEDB      Qwen boxes (adults store, frames with a person skipped, short side >= 48 px), spread over sessions
  LVIS      box crops of the mapped LVIS categories (map_lvis.csv); THINGS / ImageNet: images of the mapped concepts
Steps:
  python fig4_exemplars.py candidates     numbered contact sheets per category -> out/private/fig4_exemplars/sheets/
  (pick by eye: picks.csv = category, dataset, cand)
  python fig4_exemplars.py figure         both layout mocks -> out/private/fig4_exemplars/ (private: BabyView frames)
  python fig4_exemplars.py grid           manuscript Fig. 3 (2026-12-11): main_fig_exemplars (private)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
TALK = HERE.parent / "talk-figures" / "unr-2026"
sys.path.insert(0, str(TALK))
OUT = HERE / "out" / "private" / "fig4_exemplars"
CATS = ["fish", "potato", "sock", "chair", "pillow", "cup", "spoon", "oven", "bus"]   # one per THINGS-27 domain, RDM order
# (CDI version 2026-12-09: fish, sock, potato, chair, cup, basketball, bus)
# (2026-12-08 set: dog, bear, bus, truck, chair, couch, cup, spoon -- picks kept in picks.csv)
DSETS = ["bv", "vedb", "lvis", "things", "imagenet"]
N_CAND = 20


def _square(im, box=None, pad=0.08):
    W_, H_ = im.size
    if box is None or any(pd.isna(v) for v in box):
        x0, y0, x1, y1 = 0, 0, W_, H_; s_ = min(W_, H_)
    else:
        x0, y0, x1, y1 = box; s_ = min(max(x1 - x0, y1 - y0) * (1 + 2 * pad), W_, H_)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L = int(min(max(cx - s_ / 2, 0), W_ - s_)); T = int(min(max(cy - s_ / 2, 0), H_ - s_))
    return im.crop((L, T, L + int(s_), T + int(s_)))


def tile_image(r, t):
    """Square tile of one candidate row (path [+ box])."""
    im = Image.open(r.path).convert("RGB")
    if r.dataset == "bv":                                    # already the screened square window
        return im.resize((t, t), Image.LANCZOS)
    box = (r.xmin, r.ymin, r.xmax, r.ymax)
    return _square(im, box).resize((t, t), Image.LANCZOS)


def candidates(cats=None):
    """cats given (python fig4_exemplars.py candidates sock potato ...): draw only those and merge them into candidates.csv,
    leaving the other categories' candidate numbers (and so picks.csv) unchanged."""
    cats = cats or sys.argv[2:] or CATS
    sys.argv = sys.argv[:1]
    import make_talk_montages as T
    rng = np.random.default_rng(0)
    rows = []
    # BabyView: every screened crowd-confirmed crop
    scr = pd.read_csv(T.CROWD_TILES / "screen.csv"); ok = set(scr.loc[(scr.tier == "low") & ~scr.face.astype(bool), "item_id"])
    c = T.crowd_candidates(); c = c[c.category.isin(cats) & c.item_id.isin(ok)].sort_values(["category", "score"], ascending=[True, False])
    for r in c.itertuples():
        rows.append(dict(dataset="bv", category=r.category, path=str(T.CROWD_TILES / r.category / f"{r.item_id}.jpg"),
                         fmt=r.fmt, item=r.item_id))
    # VEDB: spread over sessions
    v = T.load("vedb"); v = v[v.category.isin(cats) & (v.side >= T.MIN_SIDE)]
    for cat in cats:
        for r in T.pick(v[v.category == cat], N_CAND, rng).itertuples():
            rows.append(dict(dataset="vedb", category=cat, path=str(T.FRAMES["vedb"](r.video_id, r.frame_number)), fmt=r.fmt,
                             item=f"{r.video_id}/{r.frame_number}", xmin=r.xmin, ymin=r.ymin, xmax=r.xmax, ymax=r.ymax))
    # LVIS / THINGS / ImageNet
    T._other_images("lvis", cats[0], 0, rng, 8)               # loads the LVIS crop table
    L_ = T._LVIS["c"]; L_ = L_[(L_.xmax - L_.xmin) >= 48]
    import os
    for f in os.listdir(T.IMAGENET_IMG):
        T._IMNET.setdefault(f.split("_", 1)[0], []).append(T.IMAGENET_IMG / f)
    for cat in cats:
        ids = set(pd.read_csv(T.Q / "mapping/map_lvis.csv").query("category == @cat").id)
        s = L_[L_.category_id.isin(ids)].sample(frac=1, random_state=int(rng.integers(1 << 30))).drop_duplicates("path").head(N_CAND)
        rows += [dict(dataset="lvis", category=cat, path=r.path, xmin=r.xmin, ymin=r.ymin, xmax=r.xmax, ymax=r.ymax, item=Path(r.path).name)
                 for r in s.itertuples()]
        tids = pd.read_csv(T.Q / "mapping/map_things.csv").query("category == @cat").id
        ps = sorted(p for c_ in tids for p in (T.THINGS_IMG / c_).glob("*.jpg"))
        rows += [dict(dataset="things", category=cat, path=str(p), item=Path(p).name) for p in rng.choice(ps, min(N_CAND, len(ps)), replace=False)]
        wn = pd.read_csv(T.Q / "mapping/map_imagenet.csv").query("category == @cat").id
        ps = [p for w in wn for p in T._IMNET.get(w, [])[:400]]
        rows += [dict(dataset="imagenet", category=cat, path=str(p), item=Path(p).name) for p in rng.choice(ps, min(N_CAND, len(ps)), replace=False)]
    C = pd.DataFrame(rows)
    C["cand"] = C.groupby(["category", "dataset"]).cumcount()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "candidates.csv").exists():
        old = pd.read_csv(OUT / "candidates.csv"); C = pd.concat([old[~old.category.isin(cats)], C], ignore_index=True)
    C.to_csv(OUT / "candidates.csv", index=False)
    # contact sheets: one per category, a row per dataset, numbered tiles
    (OUT / "sheets").mkdir(exist_ok=True)
    t, g, left = 150, 4, 110
    fnt = ImageFont.truetype(str(Path(__import__("matplotlib").font_manager.findfont("DejaVu Sans"))), 18)
    for cat in cats:
        n = int(C[C.category == cat].groupby("dataset").size().max()); ncol = min(n, 10)
        nrow_d = {d: int(np.ceil((C[(C.category == cat) & (C.dataset == d)].shape[0]) / ncol)) for d in DSETS}
        H = sum(max(1, k) for k in nrow_d.values()) * (t + g) + g
        img = Image.new("RGB", (left + ncol * (t + g), H), "white"); dr = ImageDraw.Draw(img); y = g
        for d in DSETS:
            s = C[(C.category == cat) & (C.dataset == d)]
            dr.text((6, y + 6), d, fill="black", font=fnt)
            for i, r in enumerate(s.itertuples()):
                x = left + (i % ncol) * (t + g); yy = y + (i // ncol) * (t + g)
                img.paste(tile_image(r, t), (x, yy))
                lab = str(r.cand) + ("" if d not in ("bv", "vedb") or r.fmt == "real" else f" {r.fmt[:3]}")
                dr.rectangle((x, yy, x + 11 * len(lab) + 6, yy + 22), fill="black"); dr.text((x + 3, yy + 1), lab, fill="yellow", font=fnt)
            y += max(1, nrow_d[d]) * (t + g)
        img.save(OUT / "sheets" / f"{cat}.jpg", quality=88)
    print(C.groupby(["category", "dataset"]).size().unstack())


# ---------------------------------------------------------------- figure
DS_NAME = {"bv": "BabyView", "vedb": "VEDB", "lvis": "LVIS", "things": "THINGS", "imagenet": "ImageNet"}


def picked(px=400):
    """{(category, dataset): RGB array} of the picks (picks.csv: one candidate number per category and dataset)."""
    C = pd.read_csv(OUT / "candidates.csv"); P = pd.read_csv(OUT / "picks.csv").set_index("category")
    out = {}
    for cat in CATS:
        for d in DSETS:
            r = C[(C.category == cat) & (C.dataset == d) & (C.cand == int(P.loc[cat, d]))].iloc[0]
            out[cat, d] = np.asarray(tile_image(r, px))
    return out


def _img(fig, fx, fy, x, y, s, a):
    ax = fig.add_axes([fx(x), fy(y + s), fx(s), fx(s) * fig.get_figwidth() / fig.get_figheight()])
    ax.imshow(a, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


ROW_GAP, COL_GAP, HEAD = 0.05, 0.05, 0.20
SIM_NOTE = "number: similarity to BabyView (cosine of the category means, DINOv3)"


def similarity():
    """{(category, dataset): cosine} between BabyView's and the dataset's category mean (main_set.py)."""
    import make_main_figures as F
    s = pd.read_csv(F.M.HERE / "results" / f"main_set{F._T}" / "similarity_categorywise.csv")
    return {(r.category, r.other): r.cosine for r in s.itertuples()}


def _sim(ax, v, fs=6.5):
    """The similarity value in the tile's lower right corner, on a white box."""
    ax.text(0.96, 0.05, f"{v:.2f}".replace("0.", ".", 1), transform=ax.transAxes, ha="right", va="bottom", fontsize=fs,
            color="#222222", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))


def rows_height(W, LAB):
    """Layout 1 (datasets as rows, categories as columns): height in inches."""
    ts = (W - LAB - 0.05 - (len(CATS) - 1) * COL_GAP) / len(CATS)
    return 0.12 + HEAD + len(DSETS) * (ts + ROW_GAP) + 0.10


def draw_rows(fig, fx, fy, y0, LAB, W, letter="B"):
    """Layout 1: one row per dataset (name in its color), one column per category (name in its domain's color);
    columns span the RDMs' width (LAB to the right edge)."""
    import make_main_figures as F
    tiles = picked(); sim = similarity()
    ts = (W - LAB - 0.05 - (len(CATS) - 1) * COL_GAP) / len(CATS)
    if letter:
        fig.text(fx(0.02), fy(y0 + 0.06), letter, fontsize=12, fontweight="bold", va="top")
    fig.text(fx(W - 0.05), fy(y0 + 0.06), SIM_NOTE, ha="right", va="top", fontsize=6.5, color=F.MUTED)
    yh = y0 + 0.12 + HEAD - 0.04
    for j, cat in enumerate(CATS):
        x = LAB + j * (ts + COL_GAP)
        fig.text(fx(x + ts / 2), fy(yh), cat, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=F.DC[F.dom(cat)])
    for i, d in enumerate(DSETS):
        y = y0 + 0.12 + HEAD + i * (ts + ROW_GAP)
        fig.text(fx(LAB - 0.08), fy(y + ts / 2), DS_NAME[d], ha="right", va="center", fontsize=7.8, fontweight="bold", color=F.C[d])
        for j, cat in enumerate(CATS):
            ax = _img(fig, fx, fy, LAB + j * (ts + COL_GAP), y, ts, tiles[cat, d])
            if d != "bv":
                _sim(ax, sim[cat, d])


def layout_columns():
    """Layout 2 (new figure): the five dataset RDMs in one row (Fig. 4's order and style), and under each RDM that
    dataset's exemplars, one per category (rows; names on the left in the domain's color)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import make_main_figures as F
    import fig4_structure as S
    Q, M = F.Q, F.M
    F.style()
    T = Q.tables()
    z = np.load(M.HERE / f"out/crossdataset_renamed{F._T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    order = Q._rdm_order(T); n = len(order)
    R = {k: Q.rdm(T[k], order) for k in DSETS}
    doms = [Q.DDOM[c] for c in order]
    starts = [0] + [i for i in range(1, n) if doms[i] != doms[i - 1]]; ends = starts[1:] + [n]; uds = [doms[a] for a in starts]
    strip = ListedColormap([F.DC.get(d, "#BBBBBB") for d in uds]); sid = np.repeat(np.arange(len(uds)), np.diff(starts + [n]))
    tiles = picked(); sim = similarity()
    W, LAB, ST, g = 7.0, 0.74, 0.07, 0.12
    sz = (W - LAB - 0.05 - 4 * g) / 5
    y1 = 0.44; ts = 0.64; yt = y1 + sz + 0.30
    H = yt + len(CATS) * (ts + ROW_GAP) + 0.05
    fig = plt.figure(figsize=(W, H)); fx = lambda x: x / W; fy = lambda y: 1 - y / H  # noqa: E731
    sub = {"bv": "children", "vedb": "adults", "lvis": "objects in scenes", "things": "object photographs", "imagenet": "web images"}
    for i, k in enumerate(DSETS):
        x0 = LAB + i * (sz + g)
        ax = fig.add_axes([fx(x0), fy(y1 + sz), fx(sz), sz / H])
        ax.imshow(np.ma.masked_invalid(S.pctn(R[k])), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        for a in starts[1:]:
            ax.axhline(a - .5, color="white", lw=0.25); ax.axvline(a - .5, color="white", lw=0.25)
        for a, b, d in zip(starts, ends, uds):
            if d != "other":
                ax.add_patch(plt.Rectangle((a - .5, a - .5), b - a, b - a, fill=False, ec=F.DC.get(d, F.MUTED), lw=1.0))
        ax.axis("off")
        for rect, img in (([x0 - ST - 0.02, y1, ST, sz], sid[:, None]), ([x0, y1 - 0.02 - ST, sz, ST], sid[None, :])):
            s_ = fig.add_axes([fx(rect[0]), fy(rect[1] + rect[3]), fx(rect[2]), rect[3] / H])
            s_.imshow(img, cmap=strip, aspect="auto", vmin=-.5, vmax=len(uds) - .5, interpolation="nearest"); s_.axis("off")
        if i == 0:
            for a, b, d in zip(starts, ends, uds):
                fig.text(fx(x0 - ST - 0.06), fy(y1 + sz * ((a + b) / 2) / n), F.DL.get(d, d).replace("electronic device", "electronics"),
                         ha="right", va="center", fontsize=5.0, color=F.DC.get(d, F.MUTED), fontweight="bold")
        fig.text(fx(x0), fy(y1 - 0.23), DS_NAME[k], fontsize=8.5, fontweight="bold", color=F.C[k], va="bottom")
        fig.text(fx(x0), fy(y1 - 0.11), sub[k], fontsize=6.3, color=F.MUTED, va="bottom")
        for j, cat in enumerate(CATS):
            ax = _img(fig, fx, fy, x0 + (sz - ts) / 2, yt + j * (ts + ROW_GAP), ts, tiles[cat, k])
            if k != "bv":
                _sim(ax, sim[cat, k], fs=6.3)
    for j, cat in enumerate(CATS):
        fig.text(fx(LAB - 0.08), fy(yt + j * (ts + ROW_GAP) + ts / 2), cat, ha="right", va="center", fontsize=7.5,
                 fontweight="bold", color=F.DC[F.dom(cat)])
    fig.text(fx(0.02), fy(0.06), "A", fontsize=12, fontweight="bold", va="top")
    fig.text(fx(0.02), fy(yt - 0.10), "B", fontsize=12, fontweight="bold", va="top")
    fig.text(fx(W - 0.05), fy(yt - 0.10), SIM_NOTE, ha="right", va="top", fontsize=6.5, color=F.MUTED)
    F.save(fig, "mock_rdms_exemplar_columns", private=True)


def grid_figure():
    """The grid on its own (2026-12-11: manuscript Fig. 3, the variability section; was panel B of the structure
    figure): main_fig_exemplars, private (BabyView frames)."""
    import matplotlib.pyplot as plt
    import make_main_figures as F
    F.style()
    W, LAB = 7.0, 0.74
    H = rows_height(W, LAB) + 0.04
    fig = plt.figure(figsize=(W, H)); fx = lambda x: x / W; fy = lambda y: 1 - y / H  # noqa: E731
    draw_rows(fig, fx, fy, 0.04, LAB, W, letter=None)
    F.save(fig, "main_fig_exemplars", private=True)


if __name__ == "__main__":
    {"candidates": candidates, "columns": layout_columns, "grid": grid_figure}[sys.argv[1]]()
