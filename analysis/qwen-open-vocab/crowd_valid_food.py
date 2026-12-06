#!/usr/bin/env python3
"""Is children's tight food grouping a labelling artifact? (2026-11-23)

Qwen's food labels have low crowd precision (.51-.74), and confused labels would make food categories share
exemplars. Here every BabyView category mean is rebuilt from the detections the crowd study rated (30 per category,
annotation/crowd_core182): (A) all 30 rated detections, (B) only those the crowd judged correct (score > .5, ties .5).
Detections are re-cut from their frames with Qwen's original box (no padding; as embed_full_run.py) and embedded with
DINOv3 ViT-B/16 (pooler output, L2-normalized, as the category means). Curated datasets keep their full means. With
~30 exemplars per category, BabyView is also close to THINGS's number of images (median 22).
Steps:  --embed  (GPU; writes out/private/crowd_valid/embeddings.npz)   then  --analyze
Outputs: results/structure_150/food_crowd_valid.csv
  CUDA_VISIBLE_DEVICES=6 QOV_LABELS=renamed QOV_DOMAINS=things27 python crowd_valid_food.py --embed --analyze
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CR = HERE.parents[1] / "annotation" / "crowd_core182" / "out" / "private"
FRAMES = Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps")
PRIV = HERE / "out" / "private" / "crowd_valid"
DINO = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def rated():
    r = pd.read_csv(CR / "crowd" / "ratings.csv"); r = r[r.status == "complete"]
    r["item_id"] = r.filename.str.extract(r"([0-9a-f]{12})\.jpg", expand=False)
    s = r.groupby(["item_id", "category"]).invalid.mean().rsub(1).rename("score").reset_index()
    c = pd.read_csv(CR / "candidates.csv")
    return s.merge(c, on=["item_id", "category"], how="left")


def embed():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    d = rated(); PRIV.mkdir(parents=True, exist_ok=True)
    proc = AutoImageProcessor.from_pretrained(DINO)
    model = AutoModel.from_pretrained(DINO, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    crops, keep = [], []
    for i, r in enumerate(d.itertuples()):
        p = FRAMES / r.video_id / f"{int(r.frame_number):05d}.jpg"
        if not p.exists():
            continue
        im = np.asarray(Image.open(p).convert("RGB"))
        x0, y0, x1, y1 = int(r.xmin), int(r.ymin), int(np.ceil(r.xmax)), int(np.ceil(r.ymax))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        crops.append(im[y0:y1, x0:x1]); keep.append(i)
    E = []
    with torch.no_grad():
        for s in range(0, len(crops), 128):
            x = {k: v.to("cuda") for k, v in proc(images=crops[s:s + 128], return_tensors="pt").items()}
            E.append(model(**x).pooler_output.float().cpu().numpy())
    E = np.concatenate(E); E /= np.linalg.norm(E, axis=1, keepdims=True)
    d = d.iloc[keep].reset_index(drop=True)
    np.savez(PRIV / "embeddings.npz", emb=E.astype(np.float32), item_id=d.item_id.values, category=d.category.values,
             score=d.score.values)
    print(f"embedded {len(E)} rated detections -> {PRIV / 'embeddings.npz'}")


def analyze():
    import data_driven_clusters as DD
    import domainwise_versions as DV
    import structure_150 as S
    z = np.load(PRIV / "embeddings.npz", allow_pickle=True)
    E, cat, score = z["emb"], z["category"], z["score"]
    cats, D = S.data()
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats).fillna("none").values
    groups = [d for d in pd.Series(th).value_counts().index if (th == d).sum() >= 3 and not d.startswith("other:") and d != "none"]
    MA = np.stack([E[cat == c].mean(0) for c in cats])
    MV = np.stack([E[(cat == c) & (score > .5)].mean(0) if ((cat == c) & (score > .5)).any() else E[cat == c].mean(0) for c in cats])
    nvalid = pd.Series({c: int(((cat == c) & (score > .5)).sum()) for c in cats})
    Dn = {"bv_rated_all": DD.rdm(MA), "bv_rated_valid": DD.rdm(MV), "bv_full": D["bv_all"]}
    Dn.update({k: D[k] for k in ("vedb", "things", "lvis", "imagenet")})
    rng = np.random.default_rng(0)
    B = [np.concatenate([rng.choice(np.flatnonzero(th == s), (th == s).sum()) for s in np.unique(th)]) for _ in range(2000)]
    bs = {k: np.array([DV.gdelta(v, th, groups, ix) for ix in B]) for k, v in Dn.items()}
    pt = {k: DV.gdelta(v, th, groups) for k, v in Dn.items()}
    rows = []
    for j, gr in enumerate(groups):
        r = dict(domain=gr, n=int((th == gr).sum()), food_valid_detections=int(nvalid[np.array(cats)[th == gr]].sum()))
        for k in Dn:
            r[k] = pt[k][j]
        for v in ("bv_rated_all", "bv_rated_valid"):
            for o in ("vedb", "things", "lvis", "imagenet"):
                x = bs[v][:, j] - bs[o][:, j]; x = x[~np.isnan(x)]
                r[f"{v}_minus_{o}"] = pt[v][j] - pt[o][j]
                r[f"{v}_minus_{o}_p"] = max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(S.OUT / "food_crowd_valid.csv", index=False)
    pd.set_option("display.width", 220)
    print("valid detections per food category:", nvalid[np.array(cats)[th == "food"]].to_dict())
    print(T[["domain", "n", "bv_full", "bv_rated_all", "bv_rated_valid", "vedb", "things", "lvis", "imagenet"]].round(2).to_string(index=False))
    f = T[T.domain == "food"].iloc[0]
    for v in ("bv_rated_all", "bv_rated_valid"):
        print(v, {o: f"{f[f'{v}_minus_{o}']:+.2f} (p={f[f'{v}_minus_{o}_p']:.3f})" for o in ("vedb", "things", "lvis", "imagenet")})


if __name__ == "__main__":
    if "--embed" in sys.argv:
        embed()
    if "--analyze" in sys.argv:
        analyze()
