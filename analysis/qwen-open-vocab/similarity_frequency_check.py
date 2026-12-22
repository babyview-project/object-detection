#!/usr/bin/env python3
"""Does frequency or skew drive the category-level similarity between BabyView and each dataset? (2026-12-08 check)

Similarity = main_set.py's category-wise cosine (DINOv3 category means of every exemplar, each dataset z-scored per
dimension over the 150 main-set categories). No frequency matching there. This script asks:

1. Correlates (Spearman over the 150 categories) the similarity with
     n_bv, n_other        exemplars behind each category mean (log; fewer exemplars = noisier mean)
     depicted_bv          BabyView share of toys / pictures / screens
     eff_children         BabyView spread over children: 1 / sum(p_child^2) of the category's boxes (35 children)
     top_item_share       curated datasets: share of the category's exemplars from its largest mapped item
                          (e.g. one ImageNet class), i.e. how skewed toward one subtype the curated category is
2. Recomputes the similarity with
     child_balanced       BabyView mean = average of per-child means (children with >= 10 boxes of the category)
     real_only            BabyView real objects only (main-set categories with >= 30 real boxes)
     count_matched (K)    K exemplars per category in BabyView and in the other dataset, mean over draws (LVIS and
                          ImageNet from per-exemplar .npy files on /ccn2a: a random pool of up to 600 per category)
   and reports Spearman with the original similarity and the median change.
Output: results/main_set{_things27}/similarity_frequency_{correlations,recomputed}.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python similarity_frequency_check.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import variant as V

HERE = Path(__file__).resolve().parent
T = "_things27" if os.environ.get("QOV_DOMAINS", "cdi") == "things27" else ""
RES = HERE / "results" / f"main_set{T}"
MAIN = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()]
OTHERS = ("vedb", "lvis", "things", "imagenet")
K, N_DRAW, MIN_CHILD = 12, 200, 10


def zrows(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-10)


def cos_rows(A, B):
    A, B = zrows(A), zrows(B)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))


POOL = 600       # LVIS / ImageNet: exemplars read per category (random over all mapped exemplars), then K per draw
CD = HERE.parents[1] / "analysis" / "comparison-datasets" / "outputs" / "mapping"
EMB = {"lvis": Path("/ccn2a/dataset/babyview/related_data/lvis/outputs/crop_embeddings/facebook_dinov3-vitb16-pretrain-lvd1689m"),
       "imagenet": Path("/ccn2a/dataset/babyview/related_data/imagenet_1k/outputs/image_embeddings/facebook_dinov3-vitb16-pretrain-lvd1689m")}


def exemplar_pool(o, rng):
    """(categories, L2-normalized vectors) of up to POOL random exemplars per main-set category, drawn uniformly over
    every exemplar mapped to it (as the category means pool them). LVIS: box crops (lvis_crop_metadata) plus the
    categories embedded later (lvis_extra_crops_sample.npz); ImageNet: train images (per-image .npy files)."""
    from concurrent.futures import ThreadPoolExecutor
    mp = pd.read_csv(HERE / "mapping" / f"map_{o}.csv"); mp = mp[mp.category.isin(MAIN)]
    cats, vecs = [], []
    if o == "lvis":
        meta = pd.read_csv(CD / "lvis_crop_metadata.csv.gz", usecols=["crop_id", "category_id"])
        e = np.load(HERE / "out" / "crossdataset" / "lvis_extra_crops_sample.npz", allow_pickle=True)
        for c, g in mp.groupby("category"):
            ids = set(g.id.astype(int))
            files = meta.crop_id[meta.category_id.isin(ids)].values
            if len(files):
                pick = rng.choice(files, min(POOL, len(files)), replace=False)
                with ThreadPoolExecutor(16) as t:
                    V_ = [v for v in t.map(lambda f: np.load(EMB[o] / f"{f}.npy") if (EMB[o] / f"{f}.npy").exists() else None, pick) if v is not None]
            else:
                m = np.isin(e["category_id"], list(ids)); X = e["dinov3"][m]
                V_ = list(X[rng.choice(len(X), min(POOL, len(X)), replace=False)])
            cats += [c] * len(V_); vecs += V_
    else:
        root = Path("/data2/j7yang/imagenet-1k/extracted/train")
        by = {}
        for f in os.listdir(root):
            by.setdefault(f.split("_", 1)[0], []).append(f.rsplit(".", 1)[0])
        for c, g in mp.groupby("category"):
            files = [x for w in g.id for x in by.get(w, [])]
            pick = rng.choice(files, min(POOL, len(files)), replace=False)
            path = lambda x: EMB[o] / f"train_{x}.npy"   # image n0..._123_n0... -> train_n0..._123_n0....npy  # noqa: E731
            with ThreadPoolExecutor(16) as t:
                V_ = [v for v in t.map(lambda x: np.load(path(x)) if path(x).exists() else None, pick) if v is not None]
            cats += [c] * len(V_); vecs += V_
    assert vecs, f"{o}: no exemplar embeddings found"
    X = np.stack(vecs).astype(np.float64)
    print(f"{o}: {len(X)} exemplars over {len(set(cats))} categories", flush=True)
    return np.array(cats), X / np.linalg.norm(X, axis=1, keepdims=True)


def main():
    z = np.load(V.out_dir(HERE / "out" / "crossdataset") / "tables_dinov3.npz", allow_pickle=True)
    TB = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in ("bv", "bv_real") + OTHERS}
    NB = {k: pd.Series(z[f"{k}__counts"], index=list(z[f"{k}__categories"])) for k in ("bv", "bv_real") + OTHERS}
    sim = pd.read_csv(RES / "similarity_categorywise.csv").pivot(index="category", columns="other", values="cosine").loc[MAIN]
    # sanity: reproduce main_set's similarity from the tables
    for o in OTHERS:
        assert np.allclose(cos_rows(TB["bv"].loc[MAIN].values, TB[o].loc[MAIN].values), sim[o].values, atol=1e-6)

    # ---- predictors
    s = np.load(V.out_dir(HERE / "out" / "private" / "open") / "sums_dinov3.npz", allow_pickle=True)
    ci = {c: i for i, c in enumerate(s["categories"])}; ix = [ci[c] for c in MAIN]
    n_all, n_real = s["n_all"][:, ix], s["n_real"][:, ix]                  # children x categories
    p = n_all / n_all.sum(0)
    P = pd.DataFrame({"log_n_bv": np.log10(NB["bv"].loc[MAIN].values),
                      "depicted_bv": 1 - n_real.sum(0) / n_all.sum(0),
                      "eff_children": 1 / (p ** 2).sum(0)}, index=MAIN)
    for o in OTHERS:
        P[f"log_n_{o}"] = np.log10(NB[o].loc[MAIN].values)
    for o in ("lvis", "things", "imagenet"):
        mp = pd.read_csv(HERE / "mapping" / f"map_{o}.csv")
        g = mp[mp.category.isin(MAIN)].groupby("category").n_exemplars
        P[f"top_item_share_{o}"] = (g.max() / g.sum()).reindex(MAIN)
    rows = []
    for o in OTHERS:
        for pr in ["log_n_bv", f"log_n_{o}", "depicted_bv", "eff_children"] + ([f"top_item_share_{o}"] if o != "vedb" else []):
            r = spearmanr(P[pr], sim[o], nan_policy="omit")
            rows.append(dict(other=o, predictor=pr.replace(f"_{o}", "_other"), rho=r.statistic, p=r.pvalue, n=int(P[pr].notna().sum())))
    C = pd.DataFrame(rows); C.to_csv(RES / "similarity_frequency_correlations.csv", index=False)

    # ---- recomputed similarities
    out = []

    def report(name, o, new, cats):
        r = spearmanr(new, sim.loc[cats, o]).statistic
        out.append(dict(version=name, other=o, n_categories=len(cats), spearman_with_original=r,
                        median_original=float(np.median(sim.loc[cats, o])), median_new=float(np.median(new)),
                        median_change=float(np.median(np.asarray(new) - sim.loc[cats, o].values)),
                        rho_with_log_n_other=spearmanr(new, P.loc[cats, f"log_n_{o}"]).statistic,
                        rho_with_depicted=spearmanr(new, P.loc[cats, "depicted_bv"]).statistic))

    # child-balanced BabyView means
    S = s["sum_all"][:, ix, :]
    ok = n_all >= MIN_CHILD
    Mb = np.stack([(S[ok[:, j], j] / n_all[ok[:, j], j][:, None]).mean(0) for j in range(len(MAIN))])
    for o in OTHERS:
        report("child_balanced", o, cos_rows(Mb, TB[o].loc[MAIN].values), MAIN)
    # real only (categories with a real-only BabyView mean; z-scored over those)
    rc = [c for c in MAIN if c in TB["bv_real"].index]
    for o in OTHERS:
        report("real_only", o, cos_rows(TB["bv_real"].loc[rc].values, TB[o].loc[rc].values), rc)
    # count matched: K exemplars per category in BabyView and THINGS / VEDB
    smp = np.load(V.out_dir(HERE / "out" / "private" / "bv_vedb") / "sample_dinov3.npz", allow_pickle=True)
    ex = {}
    for ds in ("bv", "vedb"):
        m = (smp["dataset"] == ds) & np.isin(smp["category"], MAIN)
        X = smp["emb"][m].astype(np.float64); ex[ds] = (smp["category"][m], X / np.linalg.norm(X, axis=1, keepdims=True))
    th = np.load(Path("/data2/dataset/babyview/related_data/things/embeddings/things_images_dinov3.npz"), allow_pickle=True)
    mp = pd.read_csv(HERE / "mapping" / "map_things.csv").set_index("id").category.to_dict()
    tc = np.array([mp.get(str(c), "") for c in th["concept"]]); m = np.isin(tc, MAIN)
    X = th["emb"][m].astype(np.float64); ex["things"] = (tc[m], X / np.linalg.norm(X, axis=1, keepdims=True))
    rng = np.random.default_rng(0)
    for o in ("lvis", "imagenet"):
        ex[o] = exemplar_pool(o, rng)
    for o in ("things", "vedb", "lvis", "imagenet"):
        cats = [c for c in MAIN if (ex[o][0] == c).sum() >= K and (ex["bv"][0] == c).sum() >= K]
        idx = {d: {c: np.flatnonzero(ex[d][0] == c) for c in cats} for d in ("bv", o)}
        acc = np.zeros(len(cats))
        for _ in range(N_DRAW):
            A = np.stack([ex["bv"][1][rng.choice(idx["bv"][c], K, replace=False)].mean(0) for c in cats])
            B = np.stack([ex[o][1][rng.choice(idx[o][c], K, replace=False)].mean(0) for c in cats])
            acc += cos_rows(A, B)
        report(f"count_matched_K{K}", o, acc / N_DRAW, cats)
    R = pd.DataFrame(out); R.to_csv(RES / "similarity_frequency_recomputed.csv", index=False)
    pd.set_option("display.width", 200)
    print(C.round(3).to_string(index=False)); print(); print(R.round(3).to_string(index=False))
    print(); print(P.describe().round(2).to_string())


if __name__ == "__main__":
    main()
