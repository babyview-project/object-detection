#!/usr/bin/env python3
"""Part 2 "Figure XX": each main-set category's similarity to BabyView in each other dataset, faceted by domain.

x = category (sorted within domain by its mean similarity over the four datasets), y = cosine similarity between
BabyView's category mean and the other dataset's category mean (DINOv3; main_set.py), color/marker = dataset
compared with BabyView (VEDB, THINGS, ImageNet, LVIS). Facets = THINGS-27 domains, width proportional to the number of
categories; facet titles and category names in the domain's color (as in Fig. 5), names slanted 60 degrees; text colors darkened 30% for legibility. A thin gray line spans each category's lowest to highest value. No error bars: one value per
category and dataset (the category means are not resampled here).

  QOV_DOMAINS=things27 python make_similarity_by_category.py
Writes fig_similarity_by_category.{pdf,png} (make_main_figures.save) and
results/figure_data_things27/fig_similarity_by_category.csv.
"""
import os
from pathlib import Path
os.environ.setdefault("QOV_DOMAINS", "things27")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import make_main_figures as MF

FS, M = MF.FS, MF.M
T = "_things27" if os.environ["QOV_DOMAINS"] == "things27" else ""
SRC = Path(__file__).resolve().parent / "results" / f"main_set{T}" / "similarity_categorywise.csv"

DATASETS = ["vedb", "lvis", "imagenet", "things"]             # roughly most to least similar to BabyView
MARKER = {"vedb": "o", "lvis": "s", "imagenet": "^", "things": "D"}
ROT = 60                                                       # category labels slanted (2026-12-09)
# Rows of facets, each ~50 categories wide; domains in the manuscript's THINGS-27 order.
ROWS = [["animal", "food", "clothing", "furniture"],
        ["home decor", "container", "tool"],
        ["electronic device", "vehicle", "other"]]


def ink(c, k=0.30):
    """The domain color darkened by k toward black, so pale hues (food, other) stay legible as text."""
    from matplotlib.colors import to_rgb
    return tuple((1 - k) * v for v in to_rgb(c))


def main():
    MF.style()
    d = pd.read_csv(SRC)
    assert d.category.nunique() == 150 and set(d.other) == set(DATASETS), "expected 150 categories x 4 datasets"
    assert set(d.domain) == {x for r in ROWS for x in r}, sorted(set(d.domain))
    w = d.pivot(index="category", columns="other", values="cosine")[DATASETS]
    dom = d.drop_duplicates("category").set_index("category").domain
    w["domain"] = dom
    w["mean"] = w[DATASETS].mean(axis=1)

    widths = [[(w.domain == x).sum() for x in r] for r in ROWS]
    span = max(sum(r) for r in widths) + 1.2 * (max(len(r) for r in ROWS) - 1)
    fig = plt.figure(figsize=(7.0, 8.6))
    outer = fig.add_gridspec(len(ROWS), 1, hspace=0.62, left=0.06, right=0.995, top=0.925, bottom=0.105)
    out_rows, first = [], None
    for i, (r, wr) in enumerate(zip(ROWS, widths)):
        # pad the row so every category column has the same printed width
        pad = span - sum(wr) - 1.2 * (len(r) - 1)
        g = outer[i].subgridspec(1, len(r) + 1, width_ratios=wr + [max(pad, 1e-3)], wspace=1.2 / np.mean(wr))
        for j, x in enumerate(r):
            ax = fig.add_subplot(g[0, j], sharey=first)
            first = first or ax
            s = w[w.domain == x].sort_values("mean", ascending=False)
            xs = np.arange(len(s))
            ax.vlines(xs, s[DATASETS].min(axis=1), s[DATASETS].max(axis=1), color=FS.FAINT, lw=0.8, zorder=1)
            for k in DATASETS:
                ax.scatter(xs, s[k], s=11, marker=MARKER[k], color=FS.DS_COLOR[k], edgecolor="white",
                           linewidth=0.3, zorder=3 if k == "vedb" else 2, label=FS.DS_LABEL[k])
            ax.set_xticks(xs)
            ax.set_xticklabels(s.index, rotation=ROT, ha="right", rotation_mode="anchor", fontsize=6.3,
                               color=ink(FS.DOMAIN_COLOR[x]))        # category names in their domain's color, as in Fig. 5
            ax.tick_params(axis="x", length=0, pad=2)
            ax.set_xlim(-0.7, len(s) - 0.3)
            ax.set_title(f"{FS.DOMAIN_LABEL[x]} (n = {len(s)})", fontsize=8, loc="left", pad=3,
                         color=ink(FS.DOMAIN_COLOR[x]), fontweight="bold")
            ax.axhline(0, color=FS.BASELINE, lw=0.5, zorder=0)
            if j == 0 and i == 1:
                ax.set_ylabel("Similarity to BabyView (cosine of category means)", fontsize=8)
            elif j > 0:
                ax.tick_params(axis="y", labelleft=False)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0", ".25", ".50", ".75", "1"])
            out_rows.append(s.assign(domain=x).reset_index())
    handles = [Line2D([], [], ls="", marker=MARKER[k], color=FS.DS_COLOR[k], markersize=4.5, label=FS.DS_LABEL[k])
               for k in DATASETS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               title="BabyView compared with", title_fontsize=8, handletextpad=0.2, columnspacing=1.4)
    FS.text_overlaps(fig, "fig_similarity_by_category")
    out = pd.concat(out_rows, ignore_index=True)[["domain", "category"] + DATASETS + ["mean"]]
    FS.dump("fig_similarity_by_category", out)
    MF.save(fig, "fig_similarity_by_category")


if __name__ == "__main__":
    main()
