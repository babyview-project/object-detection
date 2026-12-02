#!/usr/bin/env python3
"""Exploratory (2026-12-01): how much of a crop's embedding is background? Per-box shift when the background is removed.

Same boxes and versions as analyze_background_crossdataset.py (SAM 3 sample of BabyView, VEDB (adults), LVIS; main-set
categories with >= MIN_N boxes in all three; at most CAP per dataset x category, round-robin over units):
  original  the detector's / ground-truth box (the manuscript's crop)
  box       SAM 3's corrected box, background kept
  masked    SAM 3's corrected box, pixels outside SAM 3's object mask gray
Per box (L2-normalized vectors, cosine):
  shift_bg      1 - cos(box, masked)        background removal alone (same box geometry)
  shift_total   1 - cos(original, masked)   manuscript crop vs object alone
To put a shift on a scale, it is compared with how far apart two different boxes of the same category are:
  same_cat      1 - cos(box_i, box_j), j a random other box of the same category in the same dataset
  bg_ratio      shift_bg / mean same_cat of that dataset x category  (1 = removing the background moves the embedding as
                far as swapping in another instance of the category)
  closer_own    masked_i is closer to box_i than to box_j (share of boxes)
Summaries are means over categories (each category = the mean of its boxes), ±1 SE over categories; BabyView - VEDB
and BabyView - LVIS differences with a category bootstrap (10,000 draws), BH over the comparisons within each model.
THINGS and ImageNet have no masks, so they are not included.

  QOV_LABELS=renamed /data/j7yang/anaconda3/bin/python background_shift.py
Outputs: results/crossdataset_renamed_core/background_shift_{summary,differences,adjusted}.csv,
         out/private/patch_similarity/background_shift_boxes.csv.gz (per box; private), sam3_geometry.csv.gz (cache),
         out/private/patch_similarity/background_shift.png (exploratory, not a manuscript figure)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analyze_background_crossdataset as ABC
import fig_style as FS

N_BOOT, SEED = 10000, 0
DS = ABC.DSETS
OUTFIG = ABC.HERE / "out" / "private" / "patch_similarity"


def sam_index(model: str) -> np.ndarray:
    """SAM 3 sample idx of every row of ABC.load(model)'s table (BV/VEDB rows first, then LVIS; same filters)."""
    e = np.load(ABC.SAM_BV / f"embeddings_{model}.npz")
    ok = np.isfinite(e["masked"][:, 0].astype(float)) & np.isfinite(e["box"][:, 0].astype(float))
    f = np.load(ABC.SAM_LV / f"embeddings_{model}.npz")
    okl = (np.isfinite(f["masked"][:, 0].astype(float)) & np.isfinite(f["box"][:, 0].astype(float))
           & np.isfinite(f["original"][:, 0].astype(float)))
    return np.concatenate([e["idx"][ok], f["idx"][okl]]), np.r_[np.zeros(ok.sum(), bool), np.ones(okl.sum(), bool)]


def geometry() -> pd.DataFrame:
    """Per SAM 3 result: fill = share of SAM 3's box covered by its object mask; side = sqrt(box area) in frame pixels."""
    import glob
    cache = ABC.HERE / "out" / "private" / "patch_similarity" / "sam3_geometry.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for lvis, files in ((False, sorted(glob.glob(str(ABC.SAM_BV / "w*_*.npz")))), (True, [str(ABC.SAM_LV / "sam3.npz")])):
        for fn in files:
            z = np.load(fn, allow_pickle=True)
            for i, bx, cr, mk, ms in zip(z["idx"], z["box"], z["crop"], z["mask"], z["mask_shape"]):
                if not np.isfinite(bx[0]) or ms[0] == 0:
                    continue
                h, w = int(ms[0]), int(ms[1]); L, T, R, B = (int(v) for v in cr)
                m = np.unpackbits(mk)[: h * w].reshape(h, w)
                sx, sy = w / max(1, R - L), h / max(1, B - T)
                x0, x1 = int(np.floor((bx[0] - L) * sx)), int(np.ceil((bx[2] - L) * sx))
                y0, y1 = int(np.floor((bx[1] - T) * sy)), int(np.ceil((bx[3] - T) * sy))
                sub = m[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
                rows.append((lvis, int(i), sub.mean() if sub.size else np.nan,
                             np.sqrt(max(0, bx[2] - bx[0]) * max(0, bx[3] - bx[1]))))
    G = pd.DataFrame(rows, columns=["lvis", "sam_idx", "fill", "side_px"])
    G.to_csv(cache, index=False)
    return G


def per_box(model: str, rng) -> pd.DataFrame:
    T, E = ABC.load(model)
    sidx, slv = sam_index(model)
    assert len(sidx) == len(T)
    T["sam_idx"], T["lvis_src"] = sidx, slv
    T = T.loc[ABC.cap(T, np.random.default_rng(ABC.SEED))]
    T = T[T.category.isin(ABC.CORE)]
    cnt = T.groupby(["category", "dataset"]).size().unstack().reindex(columns=DS).fillna(0)
    cats = cnt.index[(cnt >= ABC.MIN_N).all(axis=1)]
    T = T[T.category.isin(cats)]
    ix = T.index.to_numpy()
    O, B, M = (E[v][ix] for v in ("original", "box", "masked"))
    out = T[["dataset", "unit", "category", "real", "sam_idx", "lvis_src"]].copy()
    out["shift_bg"] = 1 - (B * M).sum(1)
    out["shift_total"] = 1 - (O * M).sum(1)
    out["shift_box"] = 1 - (O * B).sum(1)
    # a random other box of the same dataset x category
    pos = np.arange(len(out)); partner = np.empty(len(out), int)
    for _, g in out.reset_index(drop=True).groupby(["dataset", "category"]).indices.items():
        p = rng.permutation(g); partner[p] = np.roll(p, 1)
    out["same_cat"] = 1 - (B * B[partner]).sum(1)
    out["closer_own"] = (M * B).sum(1) > (M * B[partner]).sum(1)
    out["model"] = model
    return out


def adjusted(P: pd.DataFrame, plt):
    """Dataset differences in the background shift with box geometry held constant.

    OLS per model and outcome (shift_bg, bg_ratio): outcome ~ dataset + category fixed effects [+ spline(fill, 5 df)
    + spline(log side_px, 4 df)], SEs clustered by category. Dataset coefficients are differences from BabyView.
    """
    import statsmodels.formula.api as smf
    G = geometry()
    P = P.merge(G, left_on=["lvis_src", "sam_idx"], right_on=["lvis", "sam_idx"], how="left")
    P["log_side"] = np.log(P.side_px.clip(lower=1))
    geo = P[P.model == "dinov3"].groupby("dataset")[["fill", "side_px"]].describe(percentiles=[.25, .5, .75])
    print("\nbox geometry (SAM 3 box): fill = mask share of the box; side = sqrt(area), frame px")
    print(geo.loc[:, (slice(None), ["25%", "50%", "75%"])].round(2).to_string())
    rows = []
    for model in ("dinov3", "clip"):
        d = P[(P.model == model)].dropna(subset=["fill", "log_side"]).copy()
        d["dataset"] = pd.Categorical(d.dataset, ["bv", "vedb", "lvis"])
        for y in ("shift_bg", "bg_ratio"):
            for label, rhs in (("category only", "C(category)"),
                               ("+ fill + size", "C(category) + bs(fill, df=5) + bs(log_side, df=4)")):
                f = smf.ols(f"{y} ~ C(dataset) + {rhs}", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.category)[0]})
                for other in ("vedb", "lvis"):
                    k = f"C(dataset)[T.{other}]"
                    rows.append(dict(model=model, outcome=y, adjust=label, contrast=f"bv - {other}",
                                     diff=-f.params[k], se=f.bse[k], p=f.pvalues[k], n=int(f.nobs), r2=f.rsquared))
    A = pd.DataFrame(rows)
    A["p_bh"] = A.groupby("model").p.transform(lambda p: FS.bh(p.to_numpy()))
    A.round(5).to_csv(ABC.RES / "background_shift_adjusted.csv", index=False)
    print(A.round(4).to_string(index=False))

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6))
    for i, model in enumerate(("dinov3", "clip")):
        d = P[P.model == model]
        for j, (x, bins, xl) in enumerate((("fill", np.linspace(0, 1, 11), "Mask fill of the box"),
                                           ("side_px", np.geomspace(8, 2048, 13), "Box size, √area (frame px)"))):
            ax = axs[i, j]
            for ds in DS:
                g = d[d.dataset == ds]
                b = pd.cut(g[x], bins)
                s = g.groupby(b, observed=True).shift_bg.agg(["mean", "sem", "count"])
                s = s[s["count"] >= 30]
                xc = [iv.mid for iv in s.index]
                ax.errorbar(xc, s["mean"], yerr=s["sem"], color=FS.DS_COLOR[ds], marker="o", ms=3, lw=1.2, capsize=2,
                            label=FS.DS_LABEL[ds])
            if x == "side_px":
                ax.set_xscale("log")
            ax.set_xlabel(xl if i == 1 else "")
            if j == 0:
                ax.set_ylabel(f"{'DINOv3' if model == 'dinov3' else 'CLIP'}\nbackground shift")
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Background removal shift, 1 − cos(SAM 3 box, masked), by box geometry (mean ± 1 SE, bins ≥ 30 boxes)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTFIG / "background_shift_geometry.png", dpi=200); plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    P = pd.concat([per_box(m, rng) for m in ("dinov3", "clip")], ignore_index=True)
    P["bg_ratio"] = P.shift_bg / P.groupby(["model", "dataset", "category"]).same_cat.transform("mean")
    ABC.RES.mkdir(parents=True, exist_ok=True)
    P.to_csv(OUTFIG / "background_shift_boxes.csv.gz", index=False)          # per box: unit ids name children, private
    cols = ["shift_bg", "shift_total", "shift_box", "same_cat", "bg_ratio", "closer_own"]
    C = P.groupby(["model", "dataset", "category"])[cols].mean().reset_index()
    S = C.groupby(["model", "dataset"])[cols].agg(["mean", "sem"])
    S["n_categories"] = C.groupby(["model", "dataset"]).size()
    S["n_boxes"] = P.groupby(["model", "dataset"]).size()
    S.round(4).to_csv(ABC.RES / "background_shift_summary.csv")
    print(S.round(3).to_string())

    rows = []
    for model in ("dinov3", "clip"):
        W = C[C.model == model].pivot(index="category", columns="dataset")
        cats = W.index.to_numpy(); bi = rng.integers(0, len(cats), (N_BOOT, len(cats)))
        for m in ("shift_bg", "bg_ratio", "shift_total"):
            for other in ("vedb", "lvis"):
                d = (W[m]["bv"] - W[m][other]).to_numpy()
                bs = d[bi].mean(1)
                rows.append(dict(model=model, measure=m, contrast=f"bv - {other}", diff=d.mean(), se=bs.std(ddof=1),
                                 p=ABC.pboot(bs)))
    D = pd.DataFrame(rows)
    D["p_bh"] = D.groupby("model").p.transform(lambda p: FS.bh(p.to_numpy()))
    D.round(5).to_csv(ABC.RES / "background_shift_differences.csv", index=False)
    print(D.round(4).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FS.apply(base=8)
    adjusted(P, plt)
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2))
    panels = [("shift_bg", "Background removal shift\n1 − cos(SAM 3 box, masked)"),
              ("same_cat", "Same-category distance\n1 − cos(box, other box)"),
              ("bg_ratio", "Background shift ÷\nsame-category distance")]
    for i, model in enumerate(("dinov3", "clip")):
        for j, (m, ttl) in enumerate(panels):
            ax = axs[i, j]
            for x, d in enumerate(DS):
                y = C[(C.model == model) & (C.dataset == d)][m].to_numpy()
                FS.units(ax, x, y, FS.DS_COLOR[d], s=5, alpha=.45, seed=x)
                FS.mean_se(ax, x, y.mean(), y.std(ddof=1) / np.sqrt(len(y)))
            ax.set_xticks(range(len(DS))); ax.set_xticklabels([FS.DS_LABEL[d] for d in DS], fontsize=7)
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(ttl, fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{'DINOv3' if model == 'dinov3' else 'CLIP'}\n(per category)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTFIG / "background_shift.png", dpi=200); plt.close(fig)
    print("wrote", ABC.RES / "background_shift_summary.csv", "and", OUTFIG / "background_shift.png")


if __name__ == "__main__":
    main()
