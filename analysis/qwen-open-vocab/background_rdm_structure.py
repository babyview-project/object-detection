#!/usr/bin/env python3
"""Does category structure outside the superordinate domains survive background removal? (2026-11-22)

Same boxes, categories and preprocessing as analyze_background_control.py (DINOv3; SAM 3 sample of BabyView and VEDB;
three versions per box: original = Qwen's box, box = SAM 3's corrected box, masked = corrected box with the background
outside the object mask set to gray; main-set categories with >= MIN_N boxes in both datasets, domains with >= 3 of them;
category means of L2-normalized vectors, z-scored within the categories compared, cosine RDMs).

1. Residual structure. Each RDM minus its domain-block means (every pair's distance minus the mean distance of all pairs
   in the same (domain_i, domain_j) block): what is left once the superordinate grouping is taken out. Agreement of the
   residuals between versions (original vs box, original vs masked) and between BabyView and VEDB (Spearman over pairs;
   95% CI from 2,000 bootstrap draws of categories within domains, self-pairs left out).
2. Scene context. Co-occurrence distance of each pair (1 - cosine of the two categories' PPMI co-occurrence profiles over
   all categories, the pair's own columns left out; controls_analysis.covariates) vs the residual RDM, per version. If
   off-domain structure came from shared backgrounds, it should track co-occurrence less after masking.
3. Clusters across domains. Average-linkage clusters of the original BabyView RDM (K clusters). For every cluster with
   >= 3 categories: its domain mix, and its cohesion in each version and dataset = (mean distance to categories outside
   the cluster - mean distance within) / SD of all distances, with a null from 2,000 random category groups of the same
   size (p = share of random groups at least as cohesive). Mixed clusters (no domain >= 75% of members) are the
   structure outside the superordinate domains.
4. Figure: RDMs of each dataset and version, ordered by domain and, within domain, by the original BabyView clustering;
   residual agreement and co-occurrence correlation by version; cohesion of the mixed clusters by version.

  QOV_LABELS=renamed QOV_CATS=core [QOV_DOMAINS=things27] python background_rdm_structure.py
Outputs: results/bv_vedb_renamed[_things27]_core/background_rdm_{residual,cooc,clusters,cluster_members}.csv,
         background_rdms.npz (category-level RDMs); figures/manuscript[_things27]/figS_background_rdm_structure.{png,pdf}
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

import analyze_background_control as A
import fig_style as FS
import variant as V

HERE = Path(__file__).resolve().parent
MODEL, MIN_N, K, N_BOOT, N_NULL = "dinov3", 20, 20, 2000, 2000
T = "_things27" if os.environ.get("QOV_DOMAINS", "cdi") == "things27" else ""
OUT = HERE / "figures" / f"manuscript{T}"
CTRL = HERE / "out" / "private" / "controls_renamed"


def block_residual(D, sem):
    R = D.copy(); u = sorted(set(sem))
    for a in u:
        for b in u:
            ia, ib = np.flatnonzero(sem == a), np.flatnonzero(sem == b)
            blk = D[np.ix_(ia, ib)]
            m = blk[np.triu_indices(len(ia), 1)].mean() if a == b else blk.mean()
            R[np.ix_(ia, ib)] = blk - m
    return R


def cooc_distance(cs):
    z = np.load(CTRL / "cooc_bv.npz", allow_pickle=True)
    cat = list(z["categories"]); C = z["C"].astype(float); N = float(z["n_frames"]); nf = np.diag(C).copy()
    idx = np.array([cat.index(c) for c in cs])
    with np.errstate(divide="ignore"):
        ppmi = np.maximum(np.log((C * N + 1e-12) / (np.outer(nf, nf) + 1e-12)), 0)
    np.fill_diagonal(ppmi, 0)
    P = ppmi[idx]; own = P[np.arange(len(idx)), idx]; Pab = P[:, idx]; sq = (P ** 2).sum(1)
    dot = P @ P.T - own[:, None] * Pab.T - Pab * own[None, :]
    na = sq[:, None] - own[:, None] ** 2 - Pab ** 2; nb = sq[None, :] - own[None, :] ** 2 - Pab.T ** 2
    return 1 - dot / np.sqrt(np.maximum(na, 1e-24) * np.maximum(nb, 1e-24))


def rho_draws(X, Y, sem, rng):
    """Spearman of two matrices' upper triangles, and its within-domain category bootstrap."""
    iu = np.triu_indices(len(X), 1); r0 = stats.spearmanr(X[iu], Y[iu]).statistic
    by = [np.flatnonzero(sem == s) for s in sorted(set(sem))]; bs = []
    for _ in range(N_BOOT):
        ix = np.concatenate([rng.choice(v, len(v)) for v in by]); i, j = np.triu_indices(len(ix), 1); ok = ix[i] != ix[j]
        bs.append(stats.spearmanr(X[ix[i][ok], ix[j][ok]], Y[ix[i][ok], ix[j][ok]]).statistic)
    return r0, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def cohesion(D, members):
    a = np.zeros(len(D), bool); a[members] = True
    w = D[np.ix_(a, a)][np.triu_indices(a.sum(), 1)]; b = D[np.ix_(a, ~a)].ravel()
    return (b.mean() - w.mean()) / D[np.triu_indices(len(D), 1)].std()


def main():
    DOM = pd.read_csv(V.out_dir(HERE / "out" / "private" / "open") / "categories.csv", index_col=0).domain.to_dict()
    DDOM = {c: ("other" if str(d).startswith("other") else d) for c, d in DOM.items()}
    z = np.load(A.SAMPLE / f"sample_{MODEL}.npz", allow_pickle=True); e = np.load(A.SAM / f"embeddings_{MODEL}.npz")
    ok = np.isfinite(e["masked"][:, 0].astype(float)) & np.isfinite(e["box"][:, 0].astype(float)); idx = e["idx"][ok]
    E = {"original": A.l2(z["emb"][idx]), "box": A.l2(e["box"][ok]), "masked": A.l2(e["masked"][ok])}
    ds, cat = z["dataset"][idx], z["category"][idx]
    cnt = pd.crosstab(cat, ds)
    cats = sorted(c for c in cnt.index[(cnt.get("bv", 0) >= MIN_N) & (cnt.get("vedb", 0) >= MIN_N)] if c in DOM and A.in_core(c))
    vc = pd.Series([DOM[c] for c in cats]).value_counts(); cs = [c for c in cats if vc[DOM[c]] >= 3]
    sem = np.array([DOM[c] for c in cs]); print(f"{len(cs)} categories")
    R = {}
    for ver in A.VERSIONS:
        for d in ("bv", "vedb"):
            s = ds == d
            M = pd.DataFrame(E[ver][s]).groupby(cat[s]).mean().loc[cs].values
            R[ver, d] = squareform(pdist((M - M.mean(0)) / (M.std(0) + 1e-10), "cosine"))
    res = A.RES; res.mkdir(parents=True, exist_ok=True)
    np.savez(res / "background_rdms.npz", categories=np.array(cs), domains=sem, **{f"{v}__{d}": R[v, d] for v, d in R})
    Rr = {k: block_residual(D, sem) for k, D in R.items()}
    rng = np.random.default_rng(0); rows = []
    for d in ("bv", "vedb"):
        for v in ("box", "masked"):
            r, lo, hi = rho_draws(Rr["original", d], Rr[v, d], sem, rng)
            rows.append(dict(comparison=f"{d}: original vs {v}", what="residual", rho=r, ci_low=lo, ci_high=hi, categories=len(cs)))
            r, lo, hi = rho_draws(R["original", d], R[v, d], sem, rng)
            rows.append(dict(comparison=f"{d}: original vs {v}", what="full RDM", rho=r, ci_low=lo, ci_high=hi, categories=len(cs)))
    for v in A.VERSIONS:
        r, lo, hi = rho_draws(Rr[v, "bv"], Rr[v, "vedb"], sem, rng)
        rows.append(dict(comparison=f"BabyView vs VEDB, {v}", what="residual", rho=r, ci_low=lo, ci_high=hi, categories=len(cs)))
    RES1 = pd.DataFrame(rows); RES1.to_csv(res / "background_rdm_residual.csv", index=False)
    Cd = cooc_distance(cs); rows = []
    for d in ("bv", "vedb"):
        for v in A.VERSIONS:
            for what, X in (("residual", Rr[v, d]), ("full RDM", R[v, d])):
                r, lo, hi = rho_draws(X, Cd, sem, rng)
                rows.append(dict(dataset=d, version=v, what=what, rho_cooc=r, ci_low=lo, ci_high=hi, categories=len(cs)))
    RES2 = pd.DataFrame(rows); RES2.to_csv(res / "background_rdm_cooc.csv", index=False)
    # clusters of the original BabyView RDM
    Z = linkage(squareform(R["original", "bv"], checks=False), "average"); lab = fcluster(Z, K, "maxclust")
    rows, mem = [], []
    for k in sorted(set(lab)):
        m = np.flatnonzero(lab == k)
        if len(m) < 3:
            continue
        mix = pd.Series(sem[m]).value_counts(normalize=True)
        r = dict(cluster=int(k), size=len(m), top_domain=mix.index[0], top_share=mix.iloc[0], mixed=mix.iloc[0] < .75,
                 domains="; ".join(f"{a} {b:.0%}" for a, b in mix.items()), members=", ".join(cs[i] for i in m))
        for d in ("bv", "vedb"):
            for v in A.VERSIONS:
                c0 = cohesion(R[v, d], m)
                null = np.array([cohesion(R[v, d], rng.choice(len(cs), len(m), replace=False)) for _ in range(N_NULL)])
                r[f"{d}_{v}"] = c0; r[f"{d}_{v}_p"] = max((null >= c0).mean(), 1 / N_NULL)
        rows.append(r); mem += [dict(cluster=int(k), category=cs[i], domain=sem[i]) for i in m]
    CL = pd.DataFrame(rows).sort_values(["mixed", "size"], ascending=[False, False])
    CL.to_csv(res / "background_rdm_clusters.csv", index=False); pd.DataFrame(mem).to_csv(res / "background_rdm_cluster_members.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(RES1.round(3).to_string(index=False)); print(RES2.round(3).to_string(index=False))
    print(CL.drop(columns=["members"]).round(3).to_string(index=False))
    for r in CL[CL.mixed].itertuples():
        print(f"mixed cluster {r.cluster} ({r.size}): {r.members}")
    plot(R, Rr, cs, sem, lab, CL, RES1, RES2, DDOM)


def plot(R, Rr, cs, sem, lab, CL, RES1, RES2, DDOM):
    """SI figure, drawn at print size (7.0 in): the six RDMs only (BabyView / VEDB x original / box / masked). The
    agreement, co-occurrence and mixed-cluster results are reported in the text (tables written by main())."""
    FS.apply(base=8)
    order = sorted(range(len(cs)), key=lambda i: (FS.DOMAIN_ORDER.index(DDOM.get(cs[i], "other")) if DDOM.get(cs[i], "other") in FS.DOMAIN_ORDER else 99,
                                                 list(leaves_list(linkage(squareform(R["original", "bv"], checks=False), "average"))).index(i)))
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.85)); fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01, wspace=0.06, hspace=0.12)
    starts = [0] + [q for q in range(1, len(order)) if DDOM.get(cs[order[q]]) != DDOM.get(cs[order[q - 1]])]
    name = {"original": "Qwen box", "box": "SAM 3 box", "masked": "background masked"}
    for r_, d in enumerate(("bv", "vedb")):
        for c_, v in enumerate(A.VERSIONS):
            ax = axs[r_, c_]; D = R[v, d][np.ix_(order, order)]
            iu = np.triu_indices(len(D), 1); vv = np.sort(D[iu]); P = np.searchsorted(vv, D) / len(vv); np.fill_diagonal(P, 0)
            ax.imshow(P, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            for s in starts[1:]:
                ax.axhline(s - .5, color="white", lw=.5); ax.axvline(s - .5, color="white", lw=.5)
            ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
            ax.set_title(f"{'BabyView' if d == 'bv' else 'VEDB'}, {name.get(v, v)}", fontsize=8.5, loc="left", pad=3)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figS_background_rdm_structure.{ext}", dpi=300)
    print("wrote", OUT / "figS_background_rdm_structure.png")


def replot():
    """Redraw the figure from the saved results (no recomputation)."""
    DOM = pd.read_csv(V.out_dir(HERE / "out" / "private" / "open") / "categories.csv", index_col=0).domain.to_dict()
    DDOM = {c: ("other" if str(d).startswith("other") else d) for c, d in DOM.items()}
    z = np.load(A.RES / "background_rdms.npz", allow_pickle=True); cs = list(z["categories"])
    R = {(v, d): z[f"{v}__{d}"] for v in A.VERSIONS for d in ("bv", "vedb")}
    CL = pd.read_csv(A.RES / "background_rdm_clusters.csv")
    CL["mixed"] = CL["mixed"].astype(str).str.lower().eq("true")
    plot(R, None, cs, z["domains"], None, CL, pd.read_csv(A.RES / "background_rdm_residual.csv"),
         pd.read_csv(A.RES / "background_rdm_cooc.csv"), DDOM)


if __name__ == "__main__":
    import sys
    replot() if "--replot" in sys.argv else main()
