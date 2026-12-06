#!/usr/bin/env python3
"""Cross-dataset RDMs with the background removed: BabyView, VEDB and LVIS on the core categories, the same boxes in
three versions (annotation/qwen_pilot/sam3_crop_sample.py + embed_masked_sample.py for BabyView / VEDB,
annotation/qwen_pilot/sam3_lvis_sample.py for LVIS):
  original  the detector's (BabyView, VEDB: Qwen) or ground-truth (LVIS) box
  box       SAM 3's corrected box, background kept
  masked    SAM 3's corrected box, everything outside SAM 3's object mask grey
  (LVIS only, check: gt_masked = ground-truth box with LVIS's own mask)

Boxes: those where SAM 3 found the object (every version on the same boxes). At most CAP (150) per category and dataset
(BabyView drawn round-robin over children; VEDB's sample is already capped at 150; LVIS sampled at 150); categories with
>= MIN_N (20) boxes in all three datasets. Category mean = mean of L2-normalized vectors; z-scored per dimension across
the categories compared; cosine RDMs.
Measures (as Fig. 6): Δ/SD = (mean between-domain - mean within-domain distance) / SD of all distances, ±1 SE from a
within-domain category bootstrap (10,000 draws shared by every dataset and version); two-sided bootstrap tests on the
differences, BH within each family; Spearman ρ between RDMs.
Subsets: all formats; real objects (BabyView / VEDB real boxes only, core real-object categories; LVIS unchanged).

Outputs: results/crossdataset_renamed[_things27]_core/background_removed_{clustering,differences,rho}.csv,
         figures/manuscript[_things27]/figS_background_removed_{clustering,rdms}.{png,pdf}
  QOV_LABELS=renamed [QOV_DOMAINS=things27] [QOV_MIN_N=5] /data/j7yang/anaconda3/bin/python analyze_background_crossdataset.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

import fig_style as FS
import variant as V

HERE = Path(__file__).resolve().parent
import os
_T = "_things27" if os.environ.get("QOV_DOMAINS", "cdi") == "things27" else ""
SAMPLE = HERE / "out" / "private" / "bv_vedb_renamed"
SAM_BV = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/sam3_crop_sample_bv_vedb_adults")
SAM_LV = Path("/data2/dataset/babyview/2025.2/outputs/object_detections/sam3_crop_sample_lvis")
DATA = HERE.parents[1] / "data"
CORE = [l.strip() for l in open(DATA / "included_categories_qwen_core.txt") if l.strip()]
CORE_REAL = {l.strip() for l in open(DATA / "included_categories_qwen_core_real.txt") if l.strip()}
RES = HERE / "results" / f"crossdataset_renamed{_T}_core"
FIG = HERE / "figures" / f"manuscript{_T}"
CAP, N_BOOT, SEED = 150, 10000, 0
MIN_N = int(os.environ.get("QOV_MIN_N", 20))                 # QOV_MIN_N=5 keeps all 182 core categories
_M = "" if MIN_N == 20 else f"_min{MIN_N}"
DSETS, VERSIONS = ["bv", "vedb", "lvis"], ["original", "box", "masked"]
VLAB = {"original": "original box", "box": "SAM 3 box", "masked": "SAM 3 box,\nbackground removed", "gt_masked": "LVIS mask"}


def l2(X):
    X = X.astype(np.float32); return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def load(model):
    """Long table of boxes: dataset, unit, category, real (bool), and one L2-normalized matrix per version."""
    z = np.load(SAMPLE / f"sample_{model}.npz", allow_pickle=True)
    e = np.load(SAM_BV / f"embeddings_{model}.npz")
    ok = np.isfinite(e["masked"][:, 0].astype(float)) & np.isfinite(e["box"][:, 0].astype(float))
    idx = e["idx"][ok]
    a = pd.DataFrame(dict(dataset=z["dataset"][idx].astype(str), unit=z["unit"][idx].astype(str),
                          category=z["category"][idx].astype(str), real=z["format"][idx].astype(str) == "real"))
    E = {"original": l2(z["emb"][idx]), "box": l2(e["box"][ok]), "masked": l2(e["masked"][ok]),
         "gt_masked": np.full((len(idx), z["emb"].shape[1]), np.nan, np.float32)}
    s = pd.read_csv(SAM_LV / "sample.csv", usecols=["row", "image_id", "category"])
    f = np.load(SAM_LV / f"embeddings_{model}.npz")
    okl = np.isfinite(f["masked"][:, 0].astype(float)) & np.isfinite(f["box"][:, 0].astype(float)) & np.isfinite(f["original"][:, 0].astype(float))
    s = s.set_index("row").loc[f["idx"][okl]]
    b = pd.DataFrame(dict(dataset="lvis", unit=s.image_id.astype(str).values, category=s.category.values, real=True))
    gm = f["gt_masked"][okl].astype(np.float32)
    El = {"original": l2(f["original"][okl]), "box": l2(f["box"][okl]), "masked": l2(f["masked"][okl]),
          "gt_masked": np.where(np.isfinite(gm[:, :1]), l2(np.nan_to_num(gm)), np.nan)}
    T = pd.concat([a, b], ignore_index=True)
    return T, {v: np.vstack([E[v], El[v]]) for v in E}


def cap(T, rng):
    """At most CAP boxes per dataset x category, round-robin over units (children / sessions / images)."""
    keep = []
    for (_, _), g in T.groupby(["dataset", "category"]):
        g = g.sample(frac=1, random_state=int(rng.integers(1 << 30)))
        r = g.groupby("unit").cumcount()
        keep.append(g.iloc[np.argsort(r.to_numpy(), kind="stable")[:CAP]].index.to_numpy())
    return np.sort(np.concatenate(keep))


def rdm(M):
    M = (M - M.mean(0)) / (M.std(0) + 1e-10); return squareform(pdist(M, "cosine"))


def cluster(D, sem, ix):
    i, j = np.triu_indices(len(ix), 1); ok = ix[i] != ix[j]
    same = sem[ix][i][ok] == sem[ix][j][ok]; x = D[ix[i][ok], ix[j][ok]]
    return (x[~same].mean() - x[same].mean()) / x.std()


def pboot(x):
    return max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))


def main():
    RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    DOM = pd.read_csv(HERE / "out" / "private" / f"open_renamed{_T}" / "categories.csv", index_col=0).domain.to_dict()
    rows, diffs, rhos, keepR = [], [], [], {}
    for model in ("dinov3", "clip"):
        T, E = load(model)
        for subset in ("all formats", "real objects"):
            sel = T.index[T.category.isin(CORE)] if subset == "all formats" else \
                T.index[T.category.isin(CORE_REAL) & (T.real | (T.dataset == "lvis"))]
            S = T.loc[sel]; S = S.loc[cap(S, np.random.default_rng(SEED))]
            cnt = pd.crosstab(S.category, S.dataset).reindex(columns=DSETS, fill_value=0)
            cs = sorted(cnt.index[(cnt >= MIN_N).all(axis=1)])
            S = S[S.category.isin(cs)]
            sem = np.array([DOM.get(c, "other") for c in cs])
            rng = np.random.default_rng(SEED); by = {s: np.flatnonzero(sem == s) for s in sorted(set(sem))}
            B = [np.concatenate([rng.choice(v, len(v)) for v in by.values()]) for _ in range(N_BOOT)]
            R, obs, boot = {}, {}, {}
            for ver in VERSIONS + ["gt_masked"]:
                for d in DSETS:
                    if ver == "gt_masked" and d != "lvis":
                        continue
                    g = S[S.dataset == d]; X = E[ver][g.index]
                    okr = np.isfinite(X[:, 0]); g, X = g[okr], X[okr]
                    M = pd.DataFrame(X).groupby(g.category.to_numpy()).mean().reindex(cs).to_numpy()
                    if np.isnan(M).any():
                        continue
                    R[ver, d] = rdm(M); ix0 = np.arange(len(cs))
                    obs[ver, d] = cluster(R[ver, d], sem, ix0)
                    boot[ver, d] = np.array([cluster(R[ver, d], sem, ix) for ix in B])
                    rows.append(dict(model=model, subset=subset, version=ver, dataset=d, categories=len(cs), boxes=len(g),
                                     delta_sd=obs[ver, d], delta_sd_se=boot[ver, d].std(ddof=1)))
            iu = np.triu_indices(len(cs), 1)
            for ver in VERSIONS:
                for a_, b_ in (("bv", "vedb"), ("bv", "lvis"), ("vedb", "lvis")):
                    rhos.append(dict(model=model, subset=subset, version=ver, pair=f"{a_} - {b_}", categories=len(cs),
                                     rho=stats.spearmanr(R[ver, a_][iu], R[ver, b_][iu]).statistic))
                    x = boot[ver, a_] - boot[ver, b_]
                    diffs.append(dict(model=model, subset=subset, family="between datasets", comparison=f"{a_} - {b_}, {ver}",
                                      diff=obs[ver, a_] - obs[ver, b_], se=x.std(ddof=1), ci_low=np.percentile(x, 2.5),
                                      ci_high=np.percentile(x, 97.5), p_boot=pboot(x)))
            for d in DSETS:
                for ver in ("box", "masked"):
                    x = boot[ver, d] - boot["original", d]
                    diffs.append(dict(model=model, subset=subset, family="version change", comparison=f"{d}: {ver} - original",
                                      diff=obs[ver, d] - obs["original", d], se=x.std(ddof=1), ci_low=np.percentile(x, 2.5),
                                      ci_high=np.percentile(x, 97.5), p_boot=pboot(x)))
            if ("gt_masked", "lvis") in boot:
                x = boot["masked", "lvis"] - boot["gt_masked", "lvis"]
                diffs.append(dict(model=model, subset=subset, family="mask check", comparison="lvis: SAM 3 mask - LVIS mask",
                                  diff=obs["masked", "lvis"] - obs["gt_masked", "lvis"], se=x.std(ddof=1),
                                  ci_low=np.percentile(x, 2.5), ci_high=np.percentile(x, 97.5), p_boot=pboot(x)))
            keepR[model, subset] = (cs, sem, R)
            print(f"{model}, {subset}: {len(cs)} categories, boxes {S.groupby('dataset').size().to_dict()}", flush=True)
    C = pd.DataFrame(rows); D_ = pd.DataFrame(diffs); P = pd.DataFrame(rhos)
    D_["q_bh"] = D_.groupby(["model", "subset", "family"]).p_boot.transform(FS.bh)
    C.to_csv(RES / f"background_removed_clustering{_M}.csv", index=False)
    D_.to_csv(RES / f"background_removed_differences{_M}.csv", index=False)
    P.to_csv(RES / f"background_removed_rho{_M}.csv", index=False)
    pd.set_option("display.width", 220)
    print(C[C.model == "dinov3"].pivot_table(index=["subset", "dataset"], columns="version", values="delta_sd").round(3).to_string())
    print(D_[D_.model == "dinov3"].round(3).to_string(index=False))
    print(P[P.model == "dinov3"].pivot_table(index=["subset", "pair"], columns="version", values="rho").round(3).to_string())
    plot_clustering(C, D_)
    plot_rdms(*keepR["dinov3", "all formats"])


def plot_clustering(C, D_):
    import matplotlib.pyplot as plt
    FS.apply()
    C = C[C.model == "dinov3"]; D_ = D_[D_.model == "dinov3"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for ax, sub in zip(axs, ("all formats", "real objects")):
        c = C[C.subset == sub]
        for j, d in enumerate(DSETS):
            s = c[(c.dataset == d) & c.version.isin(VERSIONS)].set_index("version").reindex(VERSIONS)
            x = np.arange(3) + (j - 1) * 0.12
            ax.plot(x, s.delta_sd, color=FS.DS_COLOR[d], lw=1.4, zorder=2)
            ax.errorbar(x, s.delta_sd, yerr=s.delta_sd_se, fmt="o", ms=7, color=FS.DS_COLOR[d], mec="white", capsize=3,
                        label=FS.label(d), zorder=3)
        g = c[(c.dataset == "lvis") & (c.version == "gt_masked")]
        if len(g):
            ax.errorbar([2 + 0.12 + 0.14], g.delta_sd, yerr=g.delta_sd_se, fmt="D", ms=5, mfc="white", color=FS.DS_COLOR["lvis"],
                        capsize=2, label="LVIS, own mask", zorder=3)
        d = D_[(D_.subset == sub) & (D_.family == "between datasets")].set_index("comparison")
        txt = []
        for ver in VERSIONS:
            parts = [f"{FS.label(a)}−{FS.label(b)} {d.loc[f'{a} - {b}, {ver}', 'diff']:+.2f}{FS.stars(d.loc[f'{a} - {b}, {ver}', 'q_bh'], '')}"
                     for a, b in (("bv", "vedb"), ("bv", "lvis"))]
            txt.append(", ".join(parts))
        ax.set_xticks(range(3), [VLAB[v] for v in VERSIONS], fontsize=9)
        n = int(c.categories.iloc[0])
        ax.set_title(f"{sub} ({n} categories)", fontsize=11)
        for k, t in enumerate(txt):
            ax.text(k, -0.2, t.replace(", ", "\n"), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5,
                    color="0.35")
    axs[0].set_ylabel("domain clustering (Δ / SD)  ±1 SE")
    axs[1].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Background removed: BabyView, VEDB and LVIS on the same boxes (DINOv3). Text: differences, BH stars",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    FS.text_overlaps(fig, "figS_background_removed_clustering")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"figS_background_removed_clustering{_M}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rdms(cs, sem, R):
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import leaves_list, linkage
    FS.apply()
    disp = np.array(["other" if str(s).startswith("other") else s for s in sem])
    order = []
    for d in FS.DOMAIN_ORDER + sorted(set(disp) - set(FS.DOMAIN_ORDER)):
        ii = np.flatnonzero(disp == d)
        if len(ii) > 2:
            Dm = R["masked", "bv"][np.ix_(ii, ii)]
            ii = ii[leaves_list(linkage(squareform(Dm, checks=False), "average"))]
        order += list(ii)
    order = np.array(order); n = len(order); iu = np.triu_indices(n, 1)
    dd = disp[order]; starts = [0] + [i for i in range(1, n) if dd[i] != dd[i - 1]]
    pct = lambda D: stats.rankdata(D[np.ix_(order, order)].ravel()).reshape(n, n) / (n * n)
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 9.2))
    for r_, ver in enumerate(("original", "masked")):
        for c_, d in enumerate(DSETS):
            ax = axs[r_, c_]; D = R[ver, d]
            ax.imshow(pct(D), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            for s in starts[1:]:
                ax.axhline(s - .5, color="white", lw=.5); ax.axvline(s - .5, color="white", lw=.5)
            ax.set_xticks([]); ax.set_yticks([])
            if c_ == 0:                                   # domain labels, in the domain colors (as Fig. 5A)
                ends = starts[1:] + [n]
                ax.set_yticks([(a + b - 1) / 2 for a, b in zip(starts, ends)],
                              [FS.DOMAIN_LABEL.get(dd[a], dd[a]) for a in starts], fontsize=8)
                ax.tick_params(axis="y", length=0)
                FS.color_domain_ticks(ax.get_yticklabels(), [dd[a] for a in starts])
            t = FS.label(d)
            if d != "bv":
                t += f"\nρ with BabyView = {stats.spearmanr(D[np.ix_(order, order)][iu], R[ver, 'bv'][np.ix_(order, order)][iu]).statistic:.2f}"
            ax.set_title(t, fontsize=10, color=FS.DS_COLOR[d])
        axs[r_, 0].set_ylabel(VLAB[ver].replace("\n", " "), fontsize=11, labelpad=10)
    fig.suptitle(f"{n} core categories, DINOv3; order: domain, then clustering on BabyView (background removed)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3.0)
    FS.text_overlaps(fig, "figS_background_removed_rdms")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"figS_background_removed_rdms{_M}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
