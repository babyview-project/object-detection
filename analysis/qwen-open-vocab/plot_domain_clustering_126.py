#!/usr/bin/env python3
"""Domain clustering across datasets on the 126 categories with >= 30 real and >= 30 depicted BabyView detections
(2026-11-23), THINGS-27 domains.

A  RDMs sorted by domain (boxes), percentile color per RDM: BabyView all formats / real only / depicted only, VEDB,
   THINGS, LVIS, ImageNet (full-data category means, as in domainwise_versions.py)
B  overall domain clustering (Delta/SD, Fig. 5B measure) per dataset, +-1 SE (2,000 within-domain category bootstraps)
C  each domain's clustering (Delta_g/SD, Fig. 6B measure) per dataset, +-1 SE
Outputs: results/domainwise_versions/domain_clustering_126.{pdf,png}, domain_clustering_126.csv
  QOV_LABELS=renamed python plot_domain_clustering_126.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data_driven_clusters as DD  # noqa: E402
import domainwise_versions as DV  # noqa: E402
import fig_style as FS  # noqa: E402
from plot_bv_cluster_rdms import pct  # noqa: E402

SETS = ["bv_all", "bv_real", "bv_depicted", "vedb", "things", "lvis", "imagenet"]
NAME = {"bv_all": "BabyView\nall formats", "bv_real": "BabyView\nreal only", "bv_depicted": "BabyView\ndepicted only",
        "vedb": "VEDB", "things": "THINGS", "lvis": "LVIS", "imagenet": "ImageNet"}
COL = {"bv_all": FS.DS_COLOR["bv"], "bv_real": "#6F9BD1", "bv_depicted": "#A9C4E8", "vedb": FS.DS_COLOR["vedb"],
       "things": FS.DS_COLOR["things"], "lvis": FS.DS_COLOR["lvis"], "imagenet": FS.DS_COLOR["imagenet"]}
N_BOOT = 2000


def main():
    Sa, Sr, na, nr, _ = DV.pooled("open_renamed", DD.CATS)
    cats = [c for c, k in zip(DD.CATS, ((na - nr) >= 30) & (nr >= 30)) if k]
    M = DV.versions(*DV.pooled("open_renamed", cats)[:4])
    va, vr, vna, vnr, _ = DV.pooled("open_vedb_renamed", cats); M["vedb"] = va / np.maximum(vna, 1)[:, None]
    z = np.load(DD.HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    for k in ("things", "lvis", "imagenet"):
        M[k] = pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])).loc[cats].values.astype(float)
    D = {k: DD.rdm(M[k]) for k in SETS}
    th = pd.read_csv(DD.HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats).fillna("none")
    g = th.values
    order_dom = [d for d in FS.DOMAIN_ORDER if d in set(g)]
    doms = [d for d in order_dom if (g == d).sum() >= 3]
    # category order: domains in FS order, singletons last
    key = {d: i for i, d in enumerate(order_dom)}
    order = sorted(range(len(cats)), key=lambda i: (key.get(g[i], 99), cats[i]))
    rng = np.random.default_rng(0)
    B = [np.concatenate([rng.choice(np.flatnonzero(g == s), (g == s).sum()) for s in np.unique(g)]) for _ in range(N_BOOT)]
    rows = []
    for k in SETS:
        ov = DD.dsd(D[k], g); ovb = np.array([DD.dsd(D[k], g, ix) for ix in B])
        gd = DV.gdelta(D[k], g, doms); gb = np.array([DV.gdelta(D[k], g, doms, ix) for ix in B])
        rows.append(dict(dataset=k, domain="ALL", n=len(cats), delta_sd=ov, se=ovb.std(ddof=1)))
        for j, d in enumerate(doms):
            rows.append(dict(dataset=k, domain=d, n=int((g == d).sum()), delta_sd=gd[j], se=np.nanstd(gb[:, j], ddof=1)))
    T = pd.DataFrame(rows); T.to_csv(DV.OUT / "domain_clustering_126.csv", index=False)

    FS.apply(); plt.rcParams.update({"font.size": 7})
    fig = plt.figure(figsize=(7.0, 6.3))
    w = 0.128
    for i, k in enumerate(SETS):
        ax = fig.add_axes([0.01 + i * (w + 0.013), 0.715, w, w * 7.0 / 6.3])
        ax.imshow(pct(D[k])[np.ix_(order, order)], cmap="viridis", interpolation="none")
        go = g[order]
        for d in doms:
            ix = np.flatnonzero(go == d); s_, e_ = ix.min(), ix.max() + 1
            ax.add_patch(plt.Rectangle((s_ - 0.5, s_ - 0.5), e_ - s_, e_ - s_, fill=False, ec=FS.DOMAIN_COLOR[d], lw=0.9))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(NAME[k], fontsize=7, loc="left", pad=2)
    fig.text(0.01, 0.985, "A   RDMs sorted by THINGS-27 domain", fontsize=8, fontweight="bold", va="top")
    fig.text(0.01, 0.955, f"{len(cats)} categories with >= 30 real and >= 30 depicted BabyView detections; boxes: domains; "
             "color: percentile of each RDM's distances (dark = similar)", fontsize=6.5, color="0.35", va="top")
    hs = [plt.Line2D([], [], color=FS.DOMAIN_COLOR[d], lw=2) for d in doms]
    fig.legend(hs, [f"{d}" for d in doms], loc="upper left", bbox_to_anchor=(0.01, 0.69), ncol=9,
               frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1.0)
    # B overall
    axb = fig.add_axes([0.17, 0.13, 0.18, 0.47])
    o = T[T.domain == "ALL"].set_index("dataset").loc[SETS]
    axb.barh(range(len(SETS)), o.delta_sd, xerr=o.se, color=[COL[k] for k in SETS], height=0.65, error_kw=dict(lw=0.8))
    axb.set_yticks(range(len(SETS)), [NAME[k].replace("\n", " ") for k in SETS], fontsize=6.5); axb.invert_yaxis()
    axb.set_xlabel("domain clustering (Δ/SD)", fontsize=7); axb.tick_params(axis="x", labelsize=6.5)
    axb.set_title("B   All domains", loc="left", fontsize=8, fontweight="bold")
    # C per domain
    axc = fig.add_axes([0.44, 0.13, 0.55, 0.47])
    off = np.linspace(-0.36, 0.36, len(SETS))
    for i, k in enumerate(SETS):
        e = T[(T.dataset == k) & (T.domain != "ALL")].set_index("domain").loc[doms]
        axc.errorbar(np.arange(len(doms)) + off[i], e.delta_sd, yerr=e.se, fmt="o", ms=3.2, lw=0.7, color=COL[k],
                     label=NAME[k].replace("\n", " "))
    axc.set_xticks(range(len(doms)), [f"{d} ({(g == d).sum()})" for d in doms], fontsize=6.3, rotation=30, ha="right",
                   rotation_mode="anchor")
    axc.set_ylabel("domain clustering (Δ/SD)", fontsize=7); axc.tick_params(axis="y", labelsize=6.5)
    axc.axhline(0, color="0.6", lw=0.6, ls="--")
    axc.set_title("C   Each domain (number of categories)", loc="left", fontsize=8, fontweight="bold")
    axc.legend(loc="upper center", fontsize=6, frameon=False, ncol=4, handletextpad=0.2, columnspacing=0.8)
    axc.set_ylim(top=4.6)
    fig.text(0.01, 0.015, "Error bars: ±1 SE (2,000 within-domain bootstrap resamples of categories). Categories without a "
             "domain of >= 5 categories count only as between-domain pairs.", fontsize=6.3, color="0.35")
    for ext in ("pdf", "png"):
        fig.savefig(DV.OUT / f"domain_clustering_126.{ext}", dpi=300)
    pd.set_option("display.width", 200)
    print(T.pivot(index="domain", columns="dataset", values="delta_sd")[SETS].round(2))


if __name__ == "__main__":
    main()
