#!/usr/bin/env python3
"""Dataset overview figure: one row of example images per dataset (companion to the datasets table).

Rows run from naturalistic egocentric video to curated, object-centric photographs, matching tab:datasets:
BabyView (taller row: larger, fewer frames), VEDB, LVIS, THINGS, ImageNet. Images are whole images (not crops) at their native aspect ratio, all
scaled to one row height, so the formats differ visibly (square THINGS crops, 4:3 LVIS/VEDB, portrait BabyView).
Each row is filled to the same width by adding images and trimming every image by the same horizontal center crop.

Picks live in a JSON file ({dataset: [image paths]}); the first run samples them at random (one image per
class / concept / session / video, dark or flat frames skipped) and writes the file so you can edit it.
BabyView and VEDB frames show people, so outputs go to revision_private/ (git-ignored). Before publishing,
replace picks with frames from sessions whose consent allows publication.

  python make_dataset_overview_figure.py                      # figure from picks (samples picks on first run)
  python make_dataset_overview_figure.py --resample --seed 3  # new random picks
  python make_dataset_overview_figure.py --candidates 40      # numbered contact sheets to hand-pick from

Outputs: revision_private/figures/dataset_overview/{dataset_overview.pdf,.png,picks.json,candidates_<dataset>.jpg}
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "revision_private" / "figures" / "dataset_overview"

ROOTS = {
    "ImageNet": Path("/data2/j7yang/imagenet-1k/extracted/train"),
    "THINGS": Path("/data2/dataset/babyview/related_data/things/object_images"),
    "LVIS": Path("/data2/j7yang/lvis/extracted/train2017"),
    "VEDB": Path("/ccn2a/dataset/babyview/related_data/vedb_1612/extracted_frames_1fps_adults"),
    "BabyView": Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps"),
}
ORDER = ["BabyView", "VEDB", "LVIS", "THINGS", "ImageNet"]   # naturalistic (top) to curated, as in the SI table
ROW_SCALE = {"BabyView": 1.7}                            # BabyView frames larger (fewer of them fit)
LABELS = {  # name, then the datasets table in short (the full table is in the SI); box styles are in the caption
    "ImageNet": ("ImageNet", ["Web photos, crowd-labeled"]),
    "THINGS": ("THINGS", ["Web photos,", "one concept per image"]),
    "LVIS": ("LVIS", ["Photos of everyday scenes"]),
    "VEDB": ("VEDB", ["Adults' egocentric video"]),
    "BabyView": ("BabyView", ["Children's egocentric video", "35 young children,", "6\u201337 months"]),
}
LABEL_IN = 1.50                                         # left label column (in)
ANNOTATE = {"LVIS": "human", "BabyView": "qwen", "VEDB": "qwen"}   # first image of these rows carries boxes


def ok_frame(p: Path) -> bool:
    """Skip black, washed-out or flat frames (lens covered, camera in a bag)."""
    try:
        a = np.asarray(Image.open(p).convert("L").reduce(8), dtype=np.float32)
    except Exception:
        return False
    return 35 < a.mean() < 215 and a.std() > 30


REPO = HERE.parents[2]
IMAGENET_CDI = REPO / "analysis" / "comparison-datasets" / "outputs" / "mapping" / "imagenet_class_to_cdi.csv"
THINGS_MAP = REPO / "analysis" / "qwen-open-vocab" / "mapping" / "map_things.csv"
LVIS_ANN = Path("/data2/j7yang/lvis/annotations/lvis_v1_train.json")
VEDB_DET = Path("/ccn2a/dataset/babyview/related_data/vedb_1612/outputs/object_detections/cdi_adults")
BV_DET = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/qwen3.8-27b_setupB_t1/boxes_index.csv.gz")
PERSON = {"person", "people", "man", "woman", "men", "women", "child", "children", "kid", "girl", "boy", "baby", "infant",
          "toddler", "adult", "lady", "mother", "father", "mom", "dad", "face", "head", "hair", "human", "teenager"}


def video_frames(ds: str, min_objects: int) -> dict[str, list[tuple[str, int]]]:
    """{video: [(frame path, n distinct objects)]} for frames with >= min_objects distinct detected classes and no
    person-like detection (any confidence for VEDB/YOLOE; any box for BabyView/Qwen). Faces still need a visual check."""
    import pandas as pd
    if ds == "VEDB":
        dfs = []
        for f in sorted(VEDB_DET.glob("*/bounding_box_predictions.csv")):
            dfs.append(pd.read_csv(f, usecols=["confidence", "class_name", "original_frame_path"]))
        df = pd.concat(dfs)
        df["path"], df["label"] = df.original_frame_path, df.class_name.astype(str).str.lower()
        df = df[(df.confidence > 0.3) | df.label.isin(PERSON)]
    else:
        df = pd.read_csv(BV_DET, usecols=["video_id", "frame_number", "label"])
        df["label"] = df.label.astype(str).str.lower()
        df["path"] = [str(ROOTS["BabyView"] / v / f"{int(k):05d}.jpg") for v, k in zip(df.video_id, df.frame_number)]
    bad = set(df.path[df.label.isin(PERSON) | df.label.str.split().str[-1].isin(PERSON)])
    g = df[~df.path.isin(bad)].groupby("path").label.nunique()
    g = g[g >= min_objects]
    out: dict[str, list[tuple[str, int]]] = {}
    for p, k in g.items():
        out.setdefault(Path(p).parent.name, []).append((p, int(k)))
    return out


def sample(ds: str, n: int, rng: random.Random) -> list[str]:
    """Candidate images: object-centric for ImageNet/THINGS (everyday CDI-mapped classes), busy multi-object scenes
    for LVIS, object-rich frames without detected people for VEDB/BabyView."""
    import pandas as pd
    root = ROOTS[ds]
    picks: list[str] = []
    if ds == "ImageNet":                              # flat dir: <wnid>_<n>_<wnid>.JPEG; one image per CDI-mapped class
        keep = set(pd.read_csv(IMAGENET_CDI).dropna(subset=["cdi_most_specific"]).wnid)
        by = {}
        for f in os.listdir(root):
            w = f.split("_", 1)[0]
            if f.endswith(".JPEG") and w in keep:
                by.setdefault(w, []).append(f)
        for w in rng.sample(sorted(by), min(n, len(by))):
            picks.append(str(root / rng.choice(by[w])))
    elif ds == "THINGS":                              # one image per CDI-mapped concept
        ids = sorted(set(pd.read_csv(THINGS_MAP).dropna(subset=["category"]).id) & set(os.listdir(root)))
        for c in rng.sample(ids, min(n, len(ids))):
            picks.append(str(root / c / rng.choice(sorted(f for f in os.listdir(root / c) if f.endswith(".jpg")))))
    elif ds == "LVIS":                                # cluttered scenes: >= 8 categories, >= 20 instances, no person
        ann = json.load(open(LVIS_ANN))
        person = {c["id"] for c in ann["categories"] if c["name"] == "person"}
        cats, inst = {}, {}
        for a in ann["annotations"]:
            cats.setdefault(a["image_id"], set()).add(a["category_id"])
            inst[a["image_id"]] = inst.get(a["image_id"], 0) + 1
        ok = sorted(i for i, c in cats.items() if len(c) >= 8 and inst[i] >= 20 and not c & person)
        name = {im["id"]: im["coco_url"].rsplit("/", 1)[1] for im in ann["images"]}
        picks = [str(root / name[i]) for i in rng.sample(ok, min(n, len(ok))) if (root / name[i]).exists()]
    else:                                             # video: one frame per session / child
        frames = video_frames(ds, min_objects=5 if ds == "VEDB" else 6)
        vids = sorted(frames)
        rng.shuffle(vids)
        subj = set()
        for v in vids:
            s = v.split("_", 1)[0] if ds == "BabyView" else v
            if s in subj:
                continue
            cand = sorted(frames[v], key=lambda t: -t[1])[:20]   # among the 20 most object-rich frames
            rng.shuffle(cand)
            for p, _ in cand[:5]:
                if ds == "BabyView" and Image.open(p).width > Image.open(p).height:
                    break                             # older landscape sessions; keep the current portrait format
                if ok_frame(Path(p)):
                    picks.append(p)
                    subj.add(s)
                    break
            if len(picks) == n:
                break
    return picks


GOLD = REPO / "annotation" / "gold_set" / "out" / "private"
VEDB_Q = Path("/data2/dataset/babyview/related_data/vedb_1612/qwen3.8-27b_setupB_t1_pixbv_adults/boxes_index_renamed.csv.gz")
VEDB_1FPS = Path("/ccn2a/dataset/babyview/related_data/vedb_1612/extracted_frames_1fps")
MAIN_SET = {l.strip() for l in open(REPO / "data" / "included_categories_qwen_core.txt") if l.strip()}
BOX_COLOR = "#FFD23F"
N_LABEL = 4                                            # boxes with a name: the largest main-set ones, no overlaps


def _body_parts() -> set[str]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("ra", REPO / "annotation" / "gold_set" / "score_ra_qwen_t1.py")
    src = open(spec.origin).read()
    blk = src[src.index("BODY_PARTS = set("):]
    blk = blk[:blk.index(".split(\"|\"))") + len(".split(\"|\"))")]
    env: dict = {}
    exec(blk, env)
    return env["BODY_PARTS"]


def _unsafe(names, bp) -> bool:
    n = [str(x).lower().replace("'", " ").replace("_", " ") for x in names]
    return any(x in PERSON or x in bp or x.split()[-1] in PERSON or x.split()[-1] in bp for x in n if x.strip())


def pick_annotated(rng: random.Random) -> dict:
    """One frame / image per annotated row: {ds: {path, source, boxes: [[x0, y0, x1, y1, name], ...]}}.
    BabyView and VEDB: Qwen's boxes, names and formats (BabyView: a gold-set frame, so research assistants also saw
    it; VEDB: a 5-s grid frame), with no person or body part named by Qwen (or the RA), >= 5 main-set objects and at
    least one depicted one (BabyView: >= 3 main-set objects, 5-25 boxes). LVIS: a picked scene, its human boxes (no format). Body-part boxes are never drawn."""
    import pandas as pd
    bp = _body_parts()
    out = {}
    FMT = {"photo": "picture", "drawing": "picture"}

    def good(names, fmts, k=5) -> bool:                   # >= k main-set objects, at least one depicted (format shown)
        ms = [f for n, f in zip(names, fmts) if str(n).lower() in MAIN_SET]
        return len(ms) >= k and any(FMT.get(f, f) != "real" for f in ms)

    b = pd.read_csv(GOLD / "ra_scores" / "boxes.csv")
    fr = pd.read_csv(GOLD / "frames_qwen_t1.csv").drop_duplicates("frame_uid").set_index("frame_uid")
    q = b[b.q_x0.notna()].drop_duplicates(["frame_uid", "q_x0", "q_y0", "q_x1", "q_y1", "q_name"])
    cand = []
    for uid, g in q.groupby("frame_uid"):                # gold-set frames: research assistants also checked them
        allnames = list(b[b.frame_uid == uid].q_name.dropna()) + list(b[b.frame_uid == uid].ra_name.dropna())
        if _unsafe(allnames, bp) or not 5 <= len(g) <= 25 or uid not in fr.index:
            continue
        if good(g.q_name, g.q_format, k=3):               # 16 of 997 gold frames qualify
            cand.append(uid)
    rng.shuffle(cand)
    for uid in cand:
        path = fr.frame_path[uid]
        if Path(path).exists() and ok_frame(Path(path)):
            g = q[q.frame_uid == uid]
            out["BabyView"] = dict(path=path, source=f"Qwen boxes on gold-set frame {uid}",
                                   boxes=[[*r[:5], FMT.get(r[5], r[5])] for r in
                                          g[["q_x0", "q_y0", "q_x1", "q_y1", "q_name", "q_format"]].values.tolist()])
            break
    v = pd.read_csv(VEDB_Q, usecols=["video_id", "frame_number", "label_renamed", "format", "xmin", "ymin", "xmax", "ymax"])
    n = v.groupby(["video_id", "frame_number"]).agg(names=("label_renamed", list), fmts=("format", list))
    keys = [k for k, r in n.iterrows() if 7 <= len(r.names) <= 16 and not _unsafe(r.names, bp) and good(r.names, r.fmts)]
    rng.shuffle(keys)
    for vid, f in keys:
        path = VEDB_1FPS / vid / f"{int(f):08d}.jpg"
        if path.exists() and ok_frame(path):
            g = v[(v.video_id == vid) & (v.frame_number == f)]
            out["VEDB"] = dict(path=str(path), source=f"Qwen, {vid} frame {int(f)}",
                               boxes=[[*r[:5], FMT.get(r[5], r[5])] for r in
                                      g[["xmin", "ymin", "xmax", "ymax", "label_renamed", "format"]].values.tolist()])
            break
    ann = json.load(open(LVIS_ANN))
    name = {c["id"]: c["name"] for c in ann["categories"]}
    lv = json.loads((OUT / "picks.json").read_text())["LVIS"][0]
    iid = int(Path(lv).stem)
    bx = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3], name[a["category_id"]]]
          for a in ann["annotations"] if a["image_id"] == iid]
    out["LVIS"] = dict(path=lv, source=f"LVIS v1 train, image {iid}", boxes=bx)
    return out


def gold_frame(uid: str) -> dict:
    """Annotated-BabyView entry for one gold-set frame (chosen by hand): Qwen's boxes, names and formats."""
    import pandas as pd
    b = pd.read_csv(GOLD / "ra_scores" / "boxes.csv")
    fr = pd.read_csv(GOLD / "frames_qwen_t1.csv").drop_duplicates("frame_uid").set_index("frame_uid")
    g = b[(b.frame_uid == uid) & b.q_x0.notna()].drop_duplicates(["q_x0", "q_y0", "q_x1", "q_y1", "q_name"])
    fm = {"photo": "picture", "drawing": "picture"}
    return dict(path=fr.frame_path[uid], source=f"Qwen boxes on gold-set frame {uid} (picked by hand)",
                boxes=[[*r[:5], fm.get(r[5], r[5])] for r in g[["q_x0", "q_y0", "q_x1", "q_y1", "q_name", "q_format"]].values.tolist()])


def annotations(spec: dict, row_px: int, dpi: int) -> tuple[list, list]:
    """Boxes and name labels for one annotated image, in native pixels: boxes [(x0, y0, x1, y1)], labels
    [(x, y, text)] (top-left of the label). Label choice: the largest main-set boxes, no overlaps, no repeats; sizes
    are set for print (row height row_px at dpi; labels 6 pt)."""
    w, h = Image.open(spec["path"]).size
    s = row_px / h
    lw = 1.1 * dpi / 72 / s
    font = ImageFont.truetype(__import__("matplotlib.font_manager").font_manager.findfont("DejaVu Sans"),
                              round(6.0 * dpi / 72 / s))
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    bp = _body_parts()
    boxes = [b for b in spec["boxes"] if not _unsafe([b[4]], bp) and (b[2] - b[0]) * (b[3] - b[1]) >= 0.004 * w * h]
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    placed, names, labels = [], set(), []
    clean = lambda x: str(x).replace("_", " ").split("(")[0].strip()
    named = [b for b in boxes if clean(b[4]).lower() in MAIN_SET] or boxes
    named.sort(key=lambda b: len(b) > 5 and b[5] == "real")          # depicted objects labeled first (stable)
    for b in named:
        if len(labels) == N_LABEL:
            break
        txt = clean(b[4]) + (f" \u00b7 {b[5]}" if len(b) > 5 else "")      # Qwen: name \u00b7 format
        tw, th = d.textbbox((0, 0), txt, font=font)[2:]
        tx = min(max(0, float(b[0]) + lw), w - tw - 4); ty = min(max(0, float(b[1]) + lw), h - th - 4)
        r = (tx, ty, tx + tw + 4, ty + th + 4)
        if txt.split(" \u00b7")[0] in names or any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in placed):
            continue
        placed.append(r); names.add(txt.split(" \u00b7")[0]); labels.append((tx, ty, txt))
    return [tuple(float(v) for v in b[:4]) for b in boxes], labels


def fill_row(paths: list[str], H: int, W: int, gap: int) -> list[Image.Image]:
    """Scale to height H; take images until the row reaches W; center-crop all widths by one factor to fit W."""
    ims, total = [], 0
    for p in paths:
        im = p.copy() if isinstance(p, Image.Image) else Image.open(p).convert("RGB")
        im = im.resize((round(im.width * H / im.height), H), Image.LANCZOS)
        ims.append(im)
        total += im.width
        if total + gap * (len(ims) - 1) >= W:
            break
    short = W - gap * (len(ims) - 1) - total
    if short > 0 and not isinstance(paths[0], Image.Image):  # ran out of images: zoom all a little, crop top/bottom
        s = (W - gap * (len(ims) - 1)) / total * 1.002   # a hair over, so the crop below trims to W exactly
        zoomed = [im.resize((round(im.width * s), round(H * s)), Image.LANCZOS) for im in ims]
        ims = [z.crop((0, (z.height - H) // 2, z.width, (z.height - H) // 2 + H)) for z in zoomed]
        total = sum(im.width for im in ims)
    keep0 = isinstance(paths[0], Image.Image)           # annotated image: never cropped (its labels stay whole)
    rest = total - (ims[0].width if keep0 else 0)
    f = min(1.0, (W - gap * (len(ims) - 1) - (ims[0].width if keep0 else 0)) / rest) if rest else 1.0
    out = []
    for k, im in enumerate(ims):
        w = im.width if (keep0 and k == 0) else round(im.width * f)
        x = (im.width - w) // 2
        out.append(im.crop((x, 0, x + w, H)))
    slack = W - gap * (len(out) - 1) - sum(i.width for i in out)   # rounding; absorb in the last image
    if slack and f < 1 and len(out) > 1:
        last = ims[len(out) - 1]                        # already scaled (and zoomed) to height H
        w = out[-1].width + slack
        x = (last.width - w) // 2
        out[-1] = last.crop((x, 0, x + w, H))
    return out


VGAP_IN = 0.06


def overview_height(picks: dict, row_in: float, row_scale: dict | None = None) -> float:
    rows = [d for d in ORDER if picks.get(d)]
    rs = ROW_SCALE if row_scale is None else row_scale
    return sum(row_in * rs.get(d, 1.0) for d in rows) + (len(rows) - 1) * VGAP_IN


def draw(fig, picks: dict, width_in: float, row_in: float, dpi: int, mask: bool = False, row_scale: dict | None = None):
    """Draw the overview into a figure or subfigure that is width_in x overview_height() inches."""
    import matplotlib
    label_in, gap_in, vgap_in = LABEL_IN, 0.03, VGAP_IN
    img_w_in = width_in - label_in
    W, gap = round(img_w_in * dpi), round(gap_in * dpi)
    rows = [d for d in ORDER if picks.get(d)]
    rs = ROW_SCALE if row_scale is None else row_scale
    rin = {d: row_in * rs.get(d, 1.0) for d in rows}                 # row heights, inches
    fig_h = overview_height(picks, row_in, row_scale)
    ytop_in = 0.0
    for ds in rows:
        H = round(rin[ds] * dpi)
        row = list(picks[ds])
        a = picks.get("annotated", {}).get(ds)
        if a:                                            # annotated image first, uncropped, in place of its plain copy
            first = Image.open(a["path"]).convert("RGB")
            if mask and ds != "LVIS":
                first = Image.new("RGB", first.size, (150, 150, 150))
            row = [first] + [p for p in row if p != a["path"]]
        if mask and ds in ("BabyView", "VEDB"):         # layout check without showing family frames
            row = [p if isinstance(p, Image.Image) else Image.new("RGB", Image.open(p).size, (150, 150, 150)) for p in row]
        strip = fill_row(row, H, W, gap)
        y0 = 1 - (ytop_in + rin[ds]) / fig_h
        x = 0
        for k, im in enumerate(strip):                   # one image object per tile (movable in an editor)
            ax = fig.add_axes([(label_in + x / dpi) / width_in, y0, im.width / dpi / width_in, rin[ds] / fig_h])
            ax.imshow(im, interpolation="none", extent=(0, im.width, im.height, 0))
            ax.set_xlim(0, im.width); ax.set_ylim(im.height, 0); ax.axis("off")
            if k == 0 and a:                             # vector boxes and labels (editable text)
                sc = H / Image.open(a["path"]).height
                bx, lab = annotations(a, H, dpi)
                for x0, y0b, x1, y1 in bx:
                    ax.add_patch(matplotlib.patches.Rectangle((x0 * sc, y0b * sc), (x1 - x0) * sc, (y1 - y0b) * sc,
                                 fill=False, ec=BOX_COLOR, lw=1.1, ls=(0, (3, 2)) if ANNOTATE[ds] == "qwen" else "-",
                                 clip_on=True))
                for tx, ty, txt in lab:
                    ax.text(tx * sc, ty * sc, txt, fontsize=6, color=BOX_COLOR, va="top", ha="left", clip_on=True,
                            bbox=dict(boxstyle="square,pad=0.15", fc="#141414", ec="none"))
            x += im.width + gap
        name, lines = LABELS[ds]
        ytop = 1 - ytop_in / fig_h                       # top of the row, figure fraction
        fig.text(0.0, ytop - 0.02 / fig_h, name, fontsize=9, fontweight="bold", va="top")
        for j, l in enumerate(lines):
            fig.text(0.0, ytop - (0.20 + 0.135 * j) / fig_h, l, fontsize=7, color="#52514e", va="top")
        ytop_in += rin[ds] + vgap_in
    # naturalistic -> curated arrow along the left edge
    xa = label_in / width_in - 0.02
    fig.add_artist(matplotlib.patches.FancyArrowPatch((xa, 0.995), (xa, 0.005), transform=fig.transSubfigure,
                   arrowstyle="-|>", mutation_scale=8, color="#8a8984", lw=0.8))
    for y, txt, va in ((0.995, "naturalistic", "top"), (0.02, "curated", "bottom")):   # end labels, set on the arrow
        fig.text(xa, y, txt, rotation=90, fontsize=6.5, color="#52514e", ha="center", va=va,
                 style="italic", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))


def figure(picks: dict, width_in: float, row_in: float, dpi: int, out: Path, mask: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(width_in, overview_height(picks, row_in)))
    draw(fig, picks, width_in, row_in, dpi, mask)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"dataset_overview.{ext}", dpi=dpi)
    Image.open(out / "dataset_overview.png").convert("RGB").save(out / "fig1a_dataset_overview.jpg", quality=92)
    import shutil
    shutil.copy(out / "dataset_overview.pdf", out / "fig1a_dataset_overview.pdf")   # editable: text, boxes and labels
                                                                                     # are vector; one image per tile
    plt.close(fig)


def candidates(n: int, seed: int, out: Path):
    """Numbered contact sheet per dataset; copy the paths you want from candidates.json into picks.json."""
    rng = random.Random(seed)
    font = ImageFont.truetype(__import__("matplotlib.font_manager").font_manager.findfont("DejaVu Sans"), 18)
    allc = {}
    for ds in ORDER:
        ps = sample(ds, n, rng)
        allc[ds] = ps
        T, cols = 220, 10
        sheet = Image.new("RGB", (cols * T, -(-len(ps) // cols) * T), "white")
        for i, p in enumerate(ps):
            im = Image.open(p).convert("RGB")
            im.thumbnail((T - 6, T - 6))
            sheet.paste(im, ((i % cols) * T + 3, (i // cols) * T + 3))
            ImageDraw.Draw(sheet).text(((i % cols) * T + 6, (i // cols) * T + 4), str(i), fill="yellow", font=font,
                                       stroke_width=2, stroke_fill="black")
        sheet.save(out / f"candidates_{ds}.jpg", quality=85)
        print("wrote", out / f"candidates_{ds}.jpg")
    (out / "candidates.json").write_text(json.dumps(allc, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", type=Path, default=OUT / "picks.json")
    ap.add_argument("--resample", action="store_true", help="overwrite picks with a new random sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=14, help="picks per dataset (rows use as many as fit)")
    ap.add_argument("--candidates", type=int, default=0, help="write N-image contact sheets instead of the figure")
    ap.add_argument("--width", type=float, default=7.0, help="figure width, inches (table* textwidth)")
    ap.add_argument("--row", type=float, default=0.95, help="row height, inches")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--reannotate", action="store_true", help="pick new frames for the annotated images")
    ap.add_argument("--bv-gold", default="", help="gold-set frame_uid for the annotated BabyView frame")
    ap.add_argument("--mask", action="store_true", help="gray out BabyView/VEDB frames (layout check; not for use)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.candidates:
        candidates(a.candidates, a.seed, OUT)
        return
    if a.resample or not a.picks.exists():
        rng = random.Random(a.seed)
        a.picks.write_text(json.dumps({d: sample(d, a.n, rng) for d in ORDER}, indent=1))
        print("sampled picks ->", a.picks)
    picks = json.loads(a.picks.read_text())
    if a.reannotate or "annotated" not in picks:
        picks["annotated"] = pick_annotated(random.Random(a.seed))
        a.picks.write_text(json.dumps(picks, indent=1))
        print("annotated picks ->", a.picks, {k: v["source"] for k, v in picks["annotated"].items()})
    if a.bv_gold:                                        # book reading, 2026-11-23: 8f81c50dde8c (farm-animal pictures)
        picks["annotated"]["BabyView"] = gold_frame(a.bv_gold)
        a.picks.write_text(json.dumps(picks, indent=1))
        print("BabyView annotated frame ->", picks["annotated"]["BabyView"]["source"])
    figure(picks, a.width, a.row, a.dpi, OUT / "masked" if a.mask else OUT, mask=a.mask)
    print("wrote", OUT / "dataset_overview.pdf")


if __name__ == "__main__":
    main()
