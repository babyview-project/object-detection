#!/usr/bin/env python3
"""RDMs in the order of BabyView's own hierarchical clustering (2026-11-23).

The pooled BabyView RDM (z-scored DINOv3 category means, all formats, all children; cosine distance) is clustered with
average linkage; the tree's leaf order sorts the categories and the cut into K clusters draws the boxes. The other
datasets' RDMs are shown in the same order, so BabyView's groups can be compared by eye. Color: percentile of each
RDM's own distances (as Fig. 5A). Two category sets: the 150 main-set categories, and the 126 with >= 30 real and >= 30
depicted BabyView detections (used by domainwise_versions.py).
Outputs: results/domainwise_versions/bv_cluster_rdms_{150,126}.{pdf,png}, bv_clusters_{150,126}.csv
  QOV_LABELS=renamed python plot_bv_cluster_rdms.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import data_driven_clusters as DD  # noqa: E402
import domainwise_versions as DV  # noqa: E402
import fig_style as FS  # noqa: E402

K = 9
DS = ["bv", "vedb", "things", "lvis", "imagenet"]
NAME = {"bv": "BabyView", "vedb": "VEDB", "things": "THINGS", "lvis": "LVIS", "imagenet": "ImageNet"}


def pct(D):
    i = np.triu_indices(len(D), 1); P = np.zeros_like(D); r = rankdata(D[i]) / len(D[i]); P[i] = r; P[(i[1], i[0])] = r
    np.fill_diagonal(P, np.nan); return P


def main():
    z = np.load(DD.HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    Sa, Sr, na, nr, _ = DV.pooled("open_renamed", DD.CATS)
    c126 = [c for c, k in zip(DD.CATS, ((na - nr) >= 30) & (nr >= 30)) if k]
    th = pd.read_csv(DD.HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis
    th = th.where(~th.str.startswith("other:"), "other")
    for cats, tag in ((DD.CATS, "150"), (c126, "126")):
        D = {k: DD.rdm(pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])).loc[cats].values.astype(float)) for k in DS}
        L = linkage(squareform(D["bv"], checks=False), "average")
        order = dendrogram(L, no_plot=True)["leaves"]; cl = fcluster(L, K, "maxclust")
        # renumber clusters in leaf order
        seen = list(dict.fromkeys(cl[order])); ren = {c: i + 1 for i, c in enumerate(seen)}; cl = np.array([ren[c] for c in cl])
        tab = pd.DataFrame({"category": np.array(cats)[order], "cluster": cl[order], "things27": th.reindex(np.array(cats)[order]).values})
        tab.to_csv(DV.OUT / f"bv_clusters_{tag}.csv", index=False)
        FS.apply(); plt.rcParams.update({"font.size": 7})
        n = len(cats); fig = plt.figure(figsize=(7.0, 9.4))
        # big BabyView RDM with labels and dendrogram on top
        axd = fig.add_axes([0.10, 0.905, 0.62, 0.07]); dendrogram(L, ax=axd, no_labels=True, color_threshold=L[-(K - 1), 2],
                                                                   above_threshold_color="0.6", link_color_func=None)
        axd.axis("off"); axd.set_title(f"BabyView (pooled over children): {n} categories, average-linkage tree, cut into {K} clusters",
                                       loc="left", fontsize=8, pad=2)
        ax = fig.add_axes([0.10, 0.40, 0.62, 0.50])
        ax.imshow(pct(D["bv"])[np.ix_(order, order)], cmap="viridis", interpolation="none")
        cs = tab.cluster.values; b = np.flatnonzero(np.diff(cs)) + 0.5
        starts = np.r_[0, b + 0.5].astype(int); ends = np.r_[b + 0.5, n].astype(int)
        for s_, e_ in zip(starts, ends):
            ax.add_patch(plt.Rectangle((s_ - 0.5, s_ - 0.5), e_ - s_, e_ - s_, fill=False, ec="white", lw=1.0))
        ax.set_yticks(range(n), tab.category, fontsize=3.6 if n > 130 else 4); ax.set_xticks([])
        ax.tick_params(length=0, pad=1)
        # cluster key at right
        axk = fig.add_axes([0.74, 0.40, 0.25, 0.50]); axk.set_ylim(n - 0.5, -0.5); axk.axis("off")
        for k_, (s_, e_) in enumerate(zip(starts, ends), 1):
            sub = tab.iloc[s_:e_]; top = sub.things27.value_counts()
            axk.text(0, (s_ + e_ - 1) / 2, f"c{k_}  n = {e_ - s_}\n{top.index[0]} {top.iloc[0]}/{e_ - s_}"
                     + (f", {top.index[1]} {top.iloc[1]}" if len(top) > 1 else ""), va="center", fontsize=6.5)
        # other datasets in BabyView's order
        for i, k in enumerate(DS[1:]):
            a = fig.add_axes([0.03 + i * 0.245, 0.10, 0.22, 0.22 * 7.0 / 9.4])
            a.imshow(pct(D[k])[np.ix_(order, order)], cmap="viridis", interpolation="none")
            for s_, e_ in zip(starts, ends):
                a.add_patch(plt.Rectangle((s_ - 0.5, s_ - 0.5), e_ - s_, e_ - s_, fill=False, ec="white", lw=0.6))
            a.set_xticks([]); a.set_yticks([]); a.set_title(f"{NAME[k]} (BabyView order)", fontsize=7.5, loc="left", pad=2)
        fig.text(0.01, 0.045, "Color: percentile of each RDM's own distances (dark = similar). Boxes: BabyView's clusters. "
                 f"Category set: {'all 150 main-set categories' if tag == '150' else '126 categories with >= 30 real and >= 30 depicted BabyView detections'}.",
                 fontsize=6.5, color="0.35")
        for ext in ("pdf", "png"):
            fig.savefig(DV.OUT / f"bv_cluster_rdms_{tag}.{ext}", dpi=300)
        plt.close(fig)
        print(tag, tab.groupby("cluster").size().to_dict(), "total", len(tab))


if __name__ == "__main__":
    main()
