#!/usr/bin/env python3
"""SI figure (2026-11-30): BabyView RDM over every open-vocabulary category (Tier 1 list without body parts, 808 of
its 828 categories (body_parts.py, 2026-12-18); all formats, pooled over children), not only the 150-category main set. Same measure as Fig. 4: cosine distance between z-scored
DINOv3 category means (z-scored across the 828), shown as percentiles of the matrix's own distances. Categories
ordered by THINGS-27 domain (data/category_domains_things27.csv via fig_qwen_talk.DDOM; people and other last), and
by average linkage within each domain. "other" is split for display only by Qwen's hierarchy domain (toys, household
items, parts of buildings, outdoors and plants, body parts, misc.); the most frequent categories of each block are named
at the right edge.
Also: each domain's clustering (Delta/SD) with a label-permutation test (2,000 shuffles, BH).
--depicted: the same over the categories with >= 30 depicted exemplars (toys, pictures, screens; no real objects),
from depicted exemplars only.
Outputs: manuscript_revision/figures_things27/figS_rdm_{all,depicted}_bv.{pdf,png},
  results/structure_150/rdm_{all,depicted}_bv_clustering.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python si_rdm_all_categories.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

import make_main_figures as F
import data_driven_clusters as DD
import domainwise_versions as DV
import body_parts as BP

Q, FS, M, DC, DL, MUTED = F.Q, F.FS, F.M, F.DC, F.DL, F.MUTED
SI_OUT = M.DRAFT
N_PERM = 2000
OTHER_COL = "#D9C9A3"
OTHER_SUB = {"toys": "toys", "household": "household items", "furniture_rooms": "parts of buildings",
             "outside": "outdoors and plants", "body_parts": "body parts"}
OTHER_ORDER = ["toys", "household items", "parts of buildings", "outdoors and plants", "body parts", "misc."]


def main(depicted=False):
    F.style()
    s = np.load(M.HERE / "out/private/open_renamed/sums_dinov3.npz", allow_pickle=True)
    cats = list(s["categories"])
    nobody = np.array(BP.drop_body_parts(cats))                    # 2026-12-18: no body parts (808 of the 828)
    if depicted:
        Sx = (s["sum_all"].astype(float) - s["sum_real"].astype(float)).sum(0); nbox = (s["n_all"] - s["n_real"]).sum(0)
        keep = (nbox >= 30) & nobody
    else:
        Sx = s["sum_all"].astype(float).sum(0); nbox = s["n_all"].sum(0); keep = nobody
    cats = [c for c, k in zip(cats, keep) if k]; Sx, nbox = Sx[keep], nbox[keep]
    X = Sx / np.maximum(nbox, 1)[:, None]
    tag = "depicted" if depicted else "all"
    T = pd.DataFrame(X, index=cats)
    D0 = Q.rdm(T, cats)
    dom = {c: Q.DDOM.get(c, "other") for c in cats}
    # display only: "other" split by Qwen's hierarchy domain (categories.csv); statistics use the THINGS-27 domains
    qd = pd.read_csv(M.HERE / "out/private/open_renamed/categories.csv", index_col=0).domain
    disp = {c: (dom[c] if dom[c] != "other" else "other:" + OTHER_SUB.get(qd.get(c, ""), "misc.")) for c in cats}
    main_doms = [d for d in FS.DOMAIN_ORDER if d in set(dom.values()) and d not in ("other", "people")] + \
                [d for d in ("people",) if d in set(dom.values())]
    main_doms += [d for d in sorted(set(dom.values())) if d not in main_doms and d != "other"]
    dorder = main_doms + ["other:" + s_ for s_ in OTHER_ORDER if "other:" + s_ in set(disp.values())]
    order = []
    for d in dorder:
        ix = [i for i, c in enumerate(cats) if disp[c] == d]
        if len(ix) > 2:
            ix = [ix[j] for j in leaves_list(linkage(squareform(D0[np.ix_(ix, ix)], checks=False), "average"))]
        order += ix
    D = D0[np.ix_(order, order)]; oc = [cats[i] for i in order]; n = len(oc); nb = nbox[order]
    doms = np.array([dom[c] for c in oc]); dsp = np.array([disp[c] for c in oc]); main = np.array([c in set(DD.CATS) for c in oc])
    starts = [0] + [i for i in range(1, n) if dsp[i] != dsp[i - 1]]; ends = starts[1:] + [n]; uds = [dsp[a] for a in starts]

    # clustering per THINGS-27 domain, permutation test ("other" not scored)
    groups = [d for d in main_doms if (doms == d).sum() >= 3]
    obs = DV.gdelta(D, doms, groups); rng = np.random.default_rng(0)
    null = np.array([DV.gdelta(D, rng.permutation(doms), groups) for _ in range(N_PERM)])
    p = np.array([(1 + (null[:, j] >= obs[j]).sum()) / (N_PERM + 1) for j in range(len(groups))])
    out = pd.DataFrame({"domain": groups, "n": [int((doms == g).sum()) for g in groups],
                        "n_main_set": [int(((doms == g) & main).sum()) for g in groups], "delta_sd": obs,
                        "null_97.5": np.percentile(null, 97.5, axis=0), "p": p, "q": DV.bh(p)})
    out.to_csv(M.HERE / f"results/structure_150/rdm_{tag}_bv_clustering.csv", index=False)
    FS.dump(f"figS_rdm_{tag}_bv", out)

    # figure
    W, H = 7.0, 5.65; S0, X0, Y0 = 4.55, 1.45, 0.50
    fig = plt.figure(figsize=(W, H)); fx = lambda x: x / W; fy = lambda y: 1 - y / H  # noqa: E731
    col = lambda d: DC.get(d, OTHER_COL) if not d.startswith("other:") else OTHER_COL  # noqa: E731
    ax = fig.add_axes([fx(X0), fy(Y0 + S0), fx(S0), S0 / H])
    ax.imshow(Q._pct(D), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    for a in starts[1:]:
        ax.axhline(a - .5, color="white", lw=0.4); ax.axvline(a - .5, color="white", lw=0.4)
    for a, b, d in zip(starts, ends, uds):
        ax.add_patch(plt.Rectangle((a - .5, a - .5), b - a, b - a, fill=False, ec=col(d), lw=1.2 if not d.startswith("other:") else 0.8))
    ax.axis("off")
    strip = ListedColormap([col(d) for d in uds]); sid = np.repeat(np.arange(len(uds)), np.diff(starts + [n]))
    ST = 0.08
    for rect, img in (([X0 - ST - 0.02, Y0, ST, S0], sid[:, None]), ([X0, Y0 - 0.02 - ST, S0, ST], sid[None, :])):
        a_ = fig.add_axes([fx(rect[0]), fy(rect[1] + rect[3]), fx(rect[2]), rect[3] / H])
        a_.imshow(img, cmap=strip, aspect="auto", vmin=-.5, vmax=len(uds) - .5, interpolation="nearest"); a_.axis("off")
    for a, b, d in zip(starts, ends, uds):
        nm_ = (d.split(":", 1)[1] if d.startswith("other:") else DL.get(d, d))
        fig.text(fx(X0 - ST - 0.07), fy(Y0 + S0 * ((a + b) / 2) / n), f"{nm_} ({b - a})", ha="right", va="center",
                 fontsize=6.5 if d.startswith("other:") else 7, color=col(d) if not d.startswith("other:") else "#9C8B66",
                 fontweight="bold", style="italic" if d.startswith("other:") else "normal")
    no = int(sum(d.startswith("other") for d in dsp)); y_a = Y0 + S0 * (n - no) / n; y_b = Y0 + S0
    fig.add_artist(plt.Line2D([fx(0.20), fx(0.15), fx(0.15), fx(0.20)], [fy(y_a + 0.02), fy(y_a + 0.02), fy(y_b - 0.02), fy(y_b - 0.02)],
                              color="#9C8B66", lw=0.7))
    fig.text(fx(0.10), fy((y_a + y_b) / 2), f"other ({no})", rotation=90, ha="center", va="center", fontsize=7,
             color="#9C8B66", fontweight="bold")
    # example categories at the right edge: the most frequent of each block, about one per 16 categories
    lab = []
    for a, b, d in zip(starts, ends, uds):
        k = max(1, int(round((b - a) / 16)))
        for i in sorted(range(a, b), key=lambda i: -nb[i])[:k]:
            lab.append((i, oc[i], col(d) if not d.startswith("other:") else "#9C8B66"))
    lab.sort()
    ys = np.array([Y0 + S0 * (i + .5) / n for i, _, _ in lab]); gap = 0.088
    for _ in range(200):                                                        # spread labels to at least `gap` apart
        moved = False
        for j in range(1, len(ys)):
            if ys[j] - ys[j - 1] < gap:
                d_ = (gap - (ys[j] - ys[j - 1])) / 2; ys[j - 1] -= d_; ys[j] += d_; moved = True
        ys = np.clip(ys, Y0, Y0 + S0)
        if not moved:
            break
    for (i, c, cc), yl in zip(lab, ys):
        y_ = Y0 + S0 * (i + .5) / n
        fig.add_artist(plt.Line2D([fx(X0 + S0 + 0.02), fx(X0 + S0 + 0.10), fx(X0 + S0 + 0.16)], [fy(y_), fy(y_), fy(yl)],
                                  color="0.6", lw=0.4))
        fig.text(fx(X0 + S0 + 0.18), fy(yl), c, fontsize=5.6, color=cc, va="center")
    fig.text(fx(X0), fy(Y0 - 0.17), (f"BabyView, depicted only: {n} categories" if depicted
                                     else f"BabyView, all formats: all {n} categories"), fontsize=9.5, fontweight="bold",
             color="#7B4FA0" if depicted else F.C["bv"], va="bottom")
    cb_ax = fig.add_axes([fx(X0 + S0 / 2 - 0.9), fy(Y0 + S0 + 0.32), fx(1.8), 0.07 / H])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 100), "viridis"), cax=cb_ax, orientation="horizontal")
    cb.set_ticks([0, 50, 100]); cb.ax.tick_params(labelsize=6.3, length=2, pad=1); cb.outline.set_visible(False)
    cb.ax.text(-0.03, 0.5, "most similar", transform=cb.ax.transAxes, ha="right", va="center", fontsize=6.3)
    cb.ax.text(1.03, 0.5, "least similar", transform=cb.ax.transAxes, ha="left", va="center", fontsize=6.3)
    cb.set_label("distance (percentile)", fontsize=6.3, color=MUTED, labelpad=2)
    for ext in ("pdf", "png"):
        fig.savefig(SI_OUT / f"figS_rdm_{tag}_bv.{ext}", dpi=400)
    print(n, "categories; boxes", int(nbox.sum())); print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    main(depicted="--depicted" in sys.argv)
