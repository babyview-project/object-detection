#!/usr/bin/env python3
"""How good is SAM 3's background removal? (the masks behind the background-removed RDMs; analyze_background_crossdataset.py)

  lvis    SAM 3 mask vs LVIS's own ground-truth polygon mask, per box, on the crop grid SAM 3 saw (box + 25% padding):
          IoU, precision (share of SAM 3 mask on the object) and recall (share of the object kept). No image I/O.
  stats   BabyView / VEDB, every box used in the analysis (main-set categories): mask fill (mask px / SAM 3 box px),
          number of connected pieces, share of the mask in the largest piece, whether the mask runs into the edge of
          the padded crop (object may continue beyond what SAM 3 saw).
  sheets  random contact sheets for a visual scan, BabyView and VEDB separately: per object the SAM 3 box with the
          mask outlined (yellow) and Qwen's box (cyan dashed), next to the background-removed crop actually embedded.
          Stratified by THINGS-27 domain; N per dataset; seeded. Each tile numbered; key in sheets/key.csv.
          sheets/codes.csv: one coder's visual codes (good / partial / wrong) for these 240 tiles.
  inspect more sheets for the user's own check: random, by SAM 3 score band, per category; inspect/index.html.

Outputs (private: BabyView / VEDB frames): out/private/mask_validation/
    python validate_background_masks.py lvis stats sheets
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "private" / "mask_validation"
SAM_BV = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/sam3_crop_sample_bv_vedb_adults")
SAM_LV = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/sam3_crop_sample_lvis")
SAMPLE = HERE / "out" / "private" / "bv_vedb_renamed" / "sample_dinov3.npz"
CORE = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()]
DOM = {c: ("other" if str(d).startswith("other") else d) for c, d in
       pd.read_csv(HERE / "out/private/open_renamed_things27/categories.csv", index_col=0).domain.items()}
GREY, T = 128, 200


def unpack(mask, shape):
    h, w = (int(v) for v in shape)
    return np.unpackbits(mask)[: h * w].reshape(h, w).astype(bool)


def on_crop(m, crop):
    L, Tp, R, B = (int(v) for v in crop)
    return np.asarray(Image.fromarray(m).resize((max(1, R - L), max(1, B - Tp)), Image.NEAREST))


# ---------------------------------------------------------------- LVIS: SAM 3 vs ground truth
def lvis():
    S = pd.read_csv(SAM_LV / "sample.csv")
    Z = np.load(SAM_LV / "sam3.npz", allow_pickle=True)
    rows = []
    for k in range(len(Z["idx"])):
        r = S.iloc[int(Z["idx"][k])]
        if r.category not in CORE:
            continue
        base = dict(row=int(r.row), category=r.category, domain=DOM.get(r.category), box_side=float(np.sqrt((r.x1 - r.x0) * (r.y1 - r.y0))),
                    score=float(Z["score"][k]))
        if Z["score"][k] <= 0:
            rows.append(base); continue
        L, Tp, R, B = (int(v) for v in Z["crop"][k])
        sm = on_crop(unpack(Z["mask"][k], Z["mask_shape"][k]), Z["crop"][k])
        g = Image.new("1", (R - L, B - Tp), 0); dr = ImageDraw.Draw(g)
        seg = json.loads(r.segmentation)
        for poly in (seg if isinstance(seg, list) else []):
            if len(poly) >= 6:
                dr.polygon([(x - L, y - Tp) for x, y in zip(poly[0::2], poly[1::2])], fill=1)
        gm = np.asarray(g, bool)[: sm.shape[0], : sm.shape[1]]; sm = sm[: gm.shape[0], : gm.shape[1]]
        i, u = (sm & gm).sum(), (sm | gm).sum()
        # the comparison that matters for the embeddings: inside SAM 3's own box (what was cropped)
        rows.append(dict(base, iou=i / max(u, 1), precision=i / max(sm.sum(), 1), recall=i / max(gm.sum(), 1),
                         gt_px=int(gm.sum()), sam_px=int(sm.sum())))
    D = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / "lvis_mask_vs_gt.csv", index=False)
    f = D[D.score > 0]
    print(f"LVIS main-set boxes {len(D):,}; SAM 3 found an object for {len(f) / len(D):.1%}")
    print(f"  IoU median {f.iou.median():.2f}, mean {f.iou.mean():.2f}; share IoU >= .5 {(f.iou >= .5).mean():.1%}, >= .75 {(f.iou >= .75).mean():.1%}")
    print(f"  precision median {f.precision.median():.2f}, recall median {f.recall.median():.2f}")
    print(f"  wrong object or near-miss (IoU < .25): {(f.iou < .25).mean():.1%}")
    f = f.assign(size=pd.qcut(f.box_side, 4, labels=["small", "mid-small", "mid-large", "large"]),
                 band=pd.cut(f.score, [0, .5, .8, 1.01], labels=["<.5", ".5-.8", ">=.8"]))
    print(f.groupby("size", observed=True).iou.agg(["median", "mean", "size"]).round(2).to_string())
    print(f.groupby("band", observed=True).iou.agg(["median", "mean", "size"]).round(2).to_string())
    print(f.groupby("domain").iou.agg(["median", "mean", "size"]).round(2).sort_values("median").to_string())
    c = f.groupby("category").iou.agg(["median", "size"]).sort_values("median")
    print("worst categories:\n" + c.head(15).round(2).to_string())


# ---------------------------------------------------------------- BabyView / VEDB
def load_sam():
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(SAM_BV / "w*_*.npz")))]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    S = {k: cat(k) for k in ("idx", "score", "box", "crop", "mask_shape")}
    S["mask"] = np.concatenate([p["mask"] for p in parts])
    e = np.load(SAM_BV / "embeddings_dinov3.npz")
    used = set(e["idx"][np.isfinite(e["masked"][:, 0].astype(float))])
    S["used"] = np.array([i in used for i in S["idx"]])
    return S


def stats():
    S = load_sam(); z = np.load(SAMPLE, allow_pickle=True)
    cat = z["category"][S["idx"]]; ds = z["dataset"][S["idx"]]
    keep = np.flatnonzero(np.isin(cat, CORE) & np.isin(ds, ["bv", "vedb"]))
    rows = []
    for r in keep:
        base = dict(r=int(r), dataset=ds[r], category=cat[r], score=float(S["score"][r]), used=bool(S["used"][r]))
        if S["score"][r] <= 0:
            rows.append(base); continue
        m = unpack(S["mask"][r], S["mask_shape"][r]); h, w = m.shape
        L, Tp, R, B = (float(v) for v in S["crop"][r]); sx, sy = w / max(R - L, 1), h / max(B - Tp, 1)
        x0, y0, x1, y1 = S["box"][r]
        bx = m[max(0, int((y0 - Tp) * sy)): int(np.ceil((y1 - Tp) * sy)), max(0, int((x0 - L) * sx)): int(np.ceil((x1 - L) * sx))]
        lab, n = ndimage.label(m); sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
        big = sizes[sizes >= max(4, 0.01 * m.sum())]
        qb = z["bbox"][S["idx"][r]]
        rows.append(dict(base, fill=bx.mean() if bx.size else np.nan, pieces=len(big), largest=sizes.max() / max(m.sum(), 1),
                         edge=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()),
                         sam_vs_qwen_area=((x1 - x0) * (y1 - y0)) / max((qb[2] - qb[0]) * (qb[3] - qb[1]), 1)))
    D = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / "bv_vedb_mask_stats.csv", index=False)
    for d, g in D.groupby("dataset"):
        u = g[g.used]
        print(f"{d}: {len(g):,} sampled main-set boxes, object found {(g.score > 0).mean():.1%}, used {len(u):,}")
        print(f"  fill median {u.fill.median():.2f} (share < .2: {(u.fill < .2).mean():.1%}, > .95: {(u.fill > .95).mean():.1%}); "
              f"> 1 piece {(u.pieces > 1).mean():.1%}; largest piece < 80% {(u.largest < .8).mean():.1%}; "
              f"mask at crop edge {u.edge.mean():.1%}; SAM box > 2x Qwen box {(u.sam_vs_qwen_area > 2).mean():.1%}, "
              f"< 0.5x {(u.sam_vs_qwen_area < .5).mean():.1%}")
        print(f"  score median {u.score.median():.2f}; < .5 {(u.score < .5).mean():.1%}")


def frame(v, f):
    p = (f"/ccn2a/dataset/babyview/related_data/vedb_1612/extracted_frames_1fps/{v}/{f:08d}.jpg" if v.startswith("session_")
         else f"/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps/{v}/{f:05d}.jpg")
    return Image.open(p).convert("RGB")


def font(s):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        try:
            return ImageFont.truetype(p, s)
        except OSError:
            pass
    return ImageFont.load_default()


def tiles(S, z, r):
    """(context tile: SAM 3 box + 15% with mask outline and Qwen box, masked tile: exactly what was embedded)"""
    i = S["idx"][r]; im = frame(str(z["video_id"][i]), int(z["frame_number"][i])); W, H = im.size; a = np.asarray(im)
    L, Tp, R, B = (int(v) for v in S["crop"][r])
    m = on_crop(unpack(S["mask"][r], S["mask_shape"][r]), S["crop"][r])
    full = np.zeros((H, W), bool); full[Tp:Tp + m.shape[0], L:L + m.shape[1]] = m[: H - Tp, : W - L]
    x0, y0, x1, y1 = S["box"][r]
    X0, Y0, X1, Y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
    emb = Image.fromarray(np.where(full[Y0:Y1, X0:X1, None], a[Y0:Y1, X0:X1], GREY).astype(np.uint8))
    # context: square window around the padded crop
    ctx = im.copy(); ov = np.asarray(ctx).copy()
    edge = full & ~ndimage.binary_erosion(full, iterations=max(1, int(max(R - L, B - Tp) / 120)))
    ov[edge] = (255, 220, 0); ov[~full] = (ov[~full] * 0.75).astype(np.uint8)
    ctx = Image.fromarray(ov); d = ImageDraw.Draw(ctx); q = z["bbox"][i]
    lw = max(1, int(max(R - L, B - Tp) / 100))
    d.rectangle([float(v) for v in q], outline=(0, 230, 255), width=lw)
    ctx = ctx.crop((L, Tp, R, B))

    def fit(t):
        s = T / max(t.size); t = t.resize((max(1, round(t.width * s)), max(1, round(t.height * s))), Image.LANCZOS)
        c = Image.new("RGB", (T, T), (255, 255, 255)); c.paste(t, ((T - t.width) // 2, (T - t.height) // 2)); return c
    return fit(ctx), fit(emb)


def sheets(n=120, per_sheet=24, seed=3):
    S = load_sam(); z = np.load(SAMPLE, allow_pickle=True)
    cat = z["category"][S["idx"]]; ds = z["dataset"][S["idx"]]
    rng = np.random.default_rng(seed); od = OUT / "sheets"; od.mkdir(parents=True, exist_ok=True); key = []
    doms = sorted({DOM.get(c) for c in CORE} - {None})
    for d in ("bv", "vedb"):
        pool = np.flatnonzero(S["used"] & (ds == d) & np.isin(cat, CORE))
        dom = np.array([DOM.get(c) for c in cat[pool]])
        # equal share per domain (so rare domains are seen), random within
        pick = np.concatenate([rng.permutation(pool[dom == x])[: int(np.ceil(n / len(doms)))] for x in doms])
        pick = rng.permutation(pick)[:n]
        cols = 4; cw = 2 * T + 30
        for s0 in range(0, len(pick), per_sheet):
            chunk = pick[s0:s0 + per_sheet]; nr = -(-len(chunk) // cols)
            img = Image.new("RGB", (cols * cw + 20, nr * (T + 40) + 20), "white"); dr = ImageDraw.Draw(img)
            for k, r in enumerate(chunk):
                j = s0 + k; x = 10 + (k % cols) * cw; y = 10 + (k // cols) * (T + 40)
                dr.text((x, y), f"{d}{j:03d} {cat[r]} · {S['score'][r]:.2f}", fill=(30, 30, 30), font=font(17))
                a, b = tiles(S, z, r); img.paste(a, (x, y + 26)); img.paste(b, (x + T + 4, y + 26))
                key.append(dict(tile=f"{d}{j:03d}", dataset=d, category=cat[r], domain=DOM.get(cat[r]), score=float(S["score"][r]), r=int(r)))
            img.save(od / f"{d}_{s0 // per_sheet:02d}.jpg", quality=88)
        print(d, len(pick), "tiles")
    pd.DataFrame(key).to_csv(od / "key.csv", index=False)


def draw_sheet(S, z, picks, path, cols=4, title=None):
    """picks: list of (tile id, row r) or a section header string."""
    cat = z["category"][S["idx"]]; cw = 2 * T + 30; rowh = T + 40
    lines, cur = [], []
    for p in picks:
        if isinstance(p, str):
            if cur: lines.append(cur); cur = []
            lines.append(p)
        else:
            cur.append(p)
            if len(cur) == cols: lines.append(cur); cur = []
    if cur: lines.append(cur)
    hh = sum(44 if isinstance(l, str) else rowh for l in lines) + (50 if title else 0) + 20
    img = Image.new("RGB", (cols * cw + 20, hh), "white"); dr = ImageDraw.Draw(img); y = 10
    if title:
        dr.text((10, y), title, fill=(20, 20, 20), font=font(26)); y += 50
    for l in lines:
        if isinstance(l, str):
            dr.text((10, y + 8), l, fill=(13, 71, 161), font=font(22)); y += 44; continue
        for k, (tid, r) in enumerate(l):
            x = 10 + k * cw
            dr.text((x, y), f"{tid} {cat[r]} · {S['score'][r]:.2f}", fill=(30, 30, 30), font=font(17))
            a, b = tiles(S, z, r); img.paste(a, (x, y + 26)); img.paste(b, (x + T + 4, y + 26))
        y += rowh
    img.save(path, quality=85)


def inspect(seed=11):
    """More sheets for a visual check (seed differs from the coded scan in sheets/):
       random/    96 random objects per dataset (all main-set boxes used, not domain-stratified: as the analysis sees them)
       band/      24 per SAM 3 score band (< .3, .3-.5, .5-.8, >= .8) per dataset
       category/  4 per category per dataset, BabyView and VEDB side by side, 8 categories per sheet, alphabetical
    Key: inspect/key.csv. index.html links all sheets."""
    S = load_sam(); z = np.load(SAMPLE, allow_pickle=True)
    cat = z["category"][S["idx"]]; ds = z["dataset"][S["idx"]]; sc = S["score"]
    rng = np.random.default_rng(seed); base = OUT / "inspect"; key = []
    used = S["used"] & np.isin(cat, CORE)

    def take(cond, n, prefix):
        rr = rng.permutation(np.flatnonzero(cond))[:n]
        out = [(f"{prefix}{j:03d}", int(r)) for j, r in enumerate(rr)]
        key.extend(dict(tile=t, dataset=ds[r], category=cat[r], score=float(sc[r]), r=r) for t, r in out)
        return out

    (base / "random").mkdir(parents=True, exist_ok=True)
    for d in ("bv", "vedb"):
        p = take(used & (ds == d), 96, f"r{d}")
        for s in range(0, len(p), 24):
            draw_sheet(S, z, p[s:s + 24], base / "random" / f"{d}_{s // 24:02d}.jpg", title=f"{d}: random objects ({s + 1}-{s + len(p[s:s + 24])})")
    print("random done", flush=True)
    (base / "band").mkdir(parents=True, exist_ok=True)
    bands = [("lt0.3", (sc > 0) & (sc < .3)), ("0.3-0.5", (sc >= .3) & (sc < .5)), ("0.5-0.8", (sc >= .5) & (sc < .8)), ("ge0.8", sc >= .8)]
    for d in ("bv", "vedb"):
        for bn, c in bands:
            draw_sheet(S, z, take(used & (ds == d) & c, 24, f"b{d}{bn}_"), base / "band" / f"{d}_score_{bn}.jpg",
                       title=f"{d}: SAM 3 score {bn} ({(used & (ds == d) & c).sum() / (used & (ds == d)).sum():.0%} of used boxes)")
    print("band done", flush=True)
    (base / "category").mkdir(parents=True, exist_ok=True)
    cs = sorted(CORE)
    for s in range(0, len(cs), 8):
        picks = []
        for c in cs[s:s + 8]:
            nb, nv = ((used & (ds == d) & (cat == c)).sum() for d in ("bv", "vedb"))
            picks.append(f"{c}  ({DOM.get(c)}; used boxes: BabyView {nb}, VEDB {nv})   left two objects = BabyView, right two = VEDB")
            picks += take(used & (ds == "bv") & (cat == c), 2, f"c{c[:10].replace(' ', '_')}_bv")
            picks += take(used & (ds == "vedb") & (cat == c), 2, f"c{c[:10].replace(' ', '_')}_vedb")
        draw_sheet(S, z, picks, base / "category" / f"cat_{s // 8:02d}_{cs[s].replace(' ', '_')}-{cs[min(s + 7, len(cs) - 1)].replace(' ', '_')}.jpg")
        print("category sheet", s // 8, flush=True)
    pd.DataFrame(key).to_csv(base / "key.csv", index=False)
    html = ["<html><head><meta charset='utf-8'><title>SAM 3 background removal: visual check</title>",
            "<style>body{font-family:sans-serif;margin:20px}img{max-width:100%;border:1px solid #ccc;margin-bottom:24px}</style></head><body>",
            "<h1>SAM 3 background removal: visual check</h1><p>Left of each pair: SAM 3's padded crop, mask outlined in yellow, "
            "outside the mask darkened, Qwen's box in cyan. Right: exactly what was embedded (SAM 3 box, gray outside the mask). "
            "Label: tile id, category, SAM 3 score.</p>"]
    for sub in ("random", "band", "category"):
        fs = sorted((base / sub).glob("*.jpg"))
        html.append(f"<h2>{sub}</h2><ul>" + "".join(f"<li><a href='#{sub}{i}'>{f.name}</a></li>" for i, f in enumerate(fs)) + "</ul>")
        html += [f"<h3 id='{sub}{i}'>{f.name}</h3><img src='{sub}/{f.name}' loading='lazy'>" for i, f in enumerate(fs)]
    (base / "index.html").write_text("\n".join(html + ["</body></html>"]))
    print("->", base / "index.html")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        {"lvis": lvis, "stats": stats, "sheets": sheets, "inspect": inspect}[a]()
