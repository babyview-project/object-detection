#!/usr/bin/env python3
"""Every main-text figure of the revision, drawn like the UNR talk (talk-figures/unr-2026), DINOv3 only.

The talk's functions (fig_qwen_talk.py, fig_annotation_talk.py) are reused as they are; their output is redirected
here and renamed to the manuscript's panel names. New here: formats by domain for all 35 children, the five-dataset
percentile RDMs (with LVIS), real-only clustering with LVIS, and the individual-children panels for all 35 children.
Fig. 5C (agreement matrix), 8B (within-child) and 8C (age) come from make_dinov3_manuscript_figures.py and the
bv_vedb notebook and are copied in.

    python make_manuscript_figures.py      # -> figures/manuscript/ and manuscript_revision/figures/
"""
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
TALK = HERE.parent / "talk-figures" / "unr-2026"
sys.path.insert(0, str(TALK)); sys.path.insert(0, str(HERE))
import talk_style as ts  # noqa: E402
import fig_qwen_talk as Q  # noqa: E402
import fig_annotation_talk as A  # noqa: E402
import fig_style as FS  # noqa: E402

import variant as V  # noqa: E402  (QOV_DOMAINS=things27: THINGS-27 inputs, figures to *_things27 folders)
_T = Q._T
OUT = HERE / "figures" / ("manuscript" + _T); OUT.mkdir(parents=True, exist_ok=True)
DRAFT = V.manuscript_figures_dir(HERE.parent / "manuscript-2026" / "revision_private" / "manuscript_revision" / "figures")
RESP = V.manuscript_figures_dir(HERE.parent / "manuscript-2026" / "revision_private" / "figures")
for _d in (DRAFT, RESP):
    if _d.parent.exists():                                   # absent in the reproducibility capsule
        _d.mkdir(exist_ok=True)
RES_ = HERE / "results"
PRIV = HERE / "out" / "private"

# talk name -> manuscript panel name
NAMES = {"a01_scorecard": "fig1b_validation", "a03_format_confusion": "fig1c_format_validation",
         "a02_category_pr": "figS_category_pr",
         "q15c_long_tail_ccn_bv": "fig2a_long_tail", "q03_rank_frequency_bv_vedb": "fig2b_rank_frequency_bv_vedb",
         "q16_frequency_bv_vs_imagenet": "fig2c_frequency_imagenet", "q04_bv_vs_vedb_frequency": "fig2d_frequency_vedb",
         "q14_most_depicted_categories": "figS_most_depicted_categories", "q05_depictions_bv_vedb": "fig3c_depictions_bv_vedb",
         "q13_similarity_to_things_by_domain": "fig4a_similarity_to_things",
         "q08e_ego_vs_curated_dinov3": "fig6a_cluster_strength", "q09b_bv_vs_each_by_domain_dinov3": "fig6b_cluster_by_domain", "q09e_ego_vs_curated_by_domain_dinov3": "figS_ego_vs_curated_by_domain",
         "q11p_subject_rdms": "fig7a_subject_rdms", "q06_size_truncation_bv_vedb": "fig8a_size_truncation"}
_orig_save = ts.save


# SI Fig. A13 stacks three separately saved parts (figS_domain_clustering_values from fig4_structure.py, fig6b, fig6c),
# each scaled to the same width in LaTeX. Their plot frames share these left/right edges as fractions of the figure width
# (0.95 in and 6.95 in of a 7.0 in figure); the parts are saved uncropped so the fractions survive.
A13_EDGES = (0.95 / 7.0, 6.95 / 7.0)


def _a13_layout(fig, ax, bottom_in, top_in, height_in=None, title_in=0.06):
    """Place `ax` with the A13 edges (bottom/top margins in inches) and move its left title to the figure's left margin
    (it would overrun the right edge if it started at the plot frame)."""
    if height_in:
        fig.set_size_inches(fig.get_figwidth(), height_in)
    W, H = fig.get_size_inches(); l, r = A13_EDGES
    ax.set_position([l, bottom_in / H, r - l, (H - top_in - bottom_in) / H])
    t = ax._left_title
    if t.get_text():
        fig.text(0.1 / W, 1 - title_in / H, t.get_text(), ha="left", va="top", fontsize=t.get_fontsize(),
                 fontweight=t.get_fontweight(), color=t.get_color())
        t.set_text("")


def _print_style(fig, ax, h_in, bottom_in, top_in):
    """Redraw a talk-styled figure at print size like A13a (fig4_structure.si_domain_bars): 7.0 in wide, A13 edges,
    tick labels 6.5 pt, axis labels 7 pt, annotations (stars) 6.5 pt, thin lines; the title is dropped (the caption
    carries it) so nothing sits outside the plot edges."""
    import matplotlib.lines as mlines
    import matplotlib.collections as mcoll
    import matplotlib.patches as mpatches
    fig.set_size_inches(7.0, h_in)
    ax.set_title(""); ax._left_title.set_text("")
    for lab in ax.get_xticklabels():
        lab.set_fontsize(7); lab.set_fontweight("bold")
    for lab in ax.get_yticklabels():
        lab.set_fontsize(6.5); lab.set_fontweight("normal")
    ax.yaxis.label.set_fontsize(7); ax.yaxis.label.set_fontweight("normal"); ax.yaxis.labelpad = 2
    for tx in ax.texts:
        tx.set_fontsize(6.5)
    ax.tick_params(length=2, width=0.6, pad=1)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    for a in ax.get_children():
        if isinstance(a, mlines.Line2D):
            a.set_linewidth(min(a.get_linewidth(), 0.8)); m = a.get_marker()
            if m == "_":                                   # error-bar caps
                a.set_markersize(3); a.set_markeredgewidth(0.7)
            elif m not in (None, "None", "", " "):
                a.set_markersize(4); a.set_markeredgewidth(0.4)
        elif isinstance(a, mcoll.LineCollection):
            a.set_linewidth(0.7)
        elif isinstance(a, mpatches.Rectangle) and a.get_hatch():
            a.set_linewidth(0.8)
    W, H = fig.get_size_inches(); l, r = A13_EDGES
    ax.set_position([l, bottom_in / H, r - l, (H - top_in - bottom_in) / H])


def _layout_fig6b(fig):
    """SI A13b: print size, legend in one row above the plot, A13 edges."""
    ax = fig.axes[0]; old = ax.get_legend(); h, lab = ax.get_legend_handles_labels(); old.remove()
    _print_style(fig, ax, h_in=2.55, bottom_in=0.62, top_in=0.30)
    W, H = fig.get_size_inches()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(A13_EDGES[0], 1 - 0.04 / H), ncol=4, frameon=False,
               fontsize=6.8, borderaxespad=0, columnspacing=1.2, handletextpad=0.3)


def _layout_fig6c(fig):
    """SI A10B (real objects only per domain): print size, legend in one row above the plot, A13 edges."""
    ax = fig.axes[0]; old = ax.get_legend(); h, lab = ax.get_legend_handles_labels(); old.remove()
    _print_style(fig, ax, h_in=2.30, bottom_in=0.62, top_in=0.30)
    W, H = fig.get_size_inches()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(A13_EDGES[0], 1 - 0.04 / H), ncol=6, frameon=False,
               fontsize=6.8, borderaxespad=0, columnspacing=1.0, handletextpad=0.3, handlelength=1.4)


# figures placed by hand after bolden() (whose tight_layout would undo it) and saved without the tight crop
FIXED_LAYOUT = {"fig6b_cluster_by_domain": _layout_fig6b, "fig6c_real_only_by_domain": _layout_fig6c}


def save(fig, name, private=False, scale=ts.TEXT_SCALE):
    """Talk styling (Lato, bold), written to figures/manuscript/ under the manuscript name. Figures in FIXED_LAYOUT are
    laid out by their function and saved uncropped (no bbox_inches='tight')."""
    name = NAMES.get(name, name)
    ts.bolden(fig, scale)
    fixed = FIXED_LAYOUT.get(name)
    if fixed:
        fixed(fig)
    FS.text_overlaps(fig, name)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, **({} if fixed else dict(bbox_inches="tight", pad_inches=0.08)))
    plt.close(fig)
    if DRAFT.exists():
        for ext in ("png", "pdf"):                         # PDF keeps text editable (pdf.fonttype 42)
            shutil.copy(OUT / f"{name}.{ext}", DRAFT / f"{name}.{ext}")
    print("wrote", name)


ts.save = save
Q.ts.save = save
A.ts.save = save
C, L, DC, DL, DOM = Q.C, Q.L, Q.DC, Q.DL, Q.DOM
for k in ("imagenet", "lvis"):
    C[k] = ts.DS_COLOR[k]
L.update(imagenet="ImageNet", lvis="LVIS")
FMT_COL = {"real": "#cfcfcf", "toy": "#7E57C2", "picture": "#26A69A", "screen": "#F9A825"}


# ---- Fig. 2A / SI: long tail, BabyView and VEDB -----------------------------------------------------------------------
def long_tail(key="bv", n_top=60, per_domain=10):
    """The talk's CCN layout (q15c), with every row spanning the same width: the top-n panel's edges line up with the
    first and last domain panels, row 2 (5 domains) and row 3 (4 domains) both fill the width. Domain legend (3 x 3) in
    the top panel's empty upper right."""
    root = PRIV / (f"open_renamed{_T}" if key == "bv" else f"open_vedb_renamed{_T}")
    prev = Q.prevalence(root)                                   # main set (152)
    dom = pd.Series({c: DOM.get(c, "other") for c in prev.index})
    prev = prev[(prev > 0) & dom.isin(Q.CCN_DOMS)].sort_values(ascending=False); dom = dom[prev.index]
    n_frames = pd.read_csv(root / "frames_total.csv").frames.sum()
    FS.dump("fig2a_long_tail" if key == "bv" else "figS_long_tail_vedb",
            pd.DataFrame({"category": prev.index, "domain": dom.values, "prevalence": prev.values, "rank": np.arange(1, len(prev) + 1),
                          "frames_total": n_frames, "in_top_panel": np.arange(len(prev)) < n_top}))
    fig = plt.figure(figsize=(ts.SLIDE_W, ts.SLIDE_H * 1.08))
    gs = fig.add_gridspec(3, 20, height_ratios=[1.15, 1, 1], hspace=0.95, wspace=0.0,
                          left=0.085, right=0.985, top=0.94, bottom=0.095)

    def bars(ax, v, fs):
        ax.bar(range(len(v)), v.values, color=[DC[dom[c]] for c in v.index], width=0.8)
        ax.set_xticks(range(len(v)), v.index, rotation=45, ha="right", rotation_mode="anchor", fontsize=fs)
        ax.set_xlim(-0.7, len(v) - 0.3); ax.tick_params(axis="y", labelsize=7.5, length=2, pad=1)
        ax.tick_params(axis="x", length=0, pad=1)

    ax = fig.add_subplot(gs[0, :]); bars(ax, prev.head(n_top), 6.5)
    ax.set_title(f"{L[key]}: top {n_top} of {len(prev)} categories ({n_frames:,} frames)", loc="left", fontsize=10,
                 color=C[key], fontweight="bold", pad=3)
    nd = len(Q.CCN_DOMS); r1 = -(-nd // 2); lc = -(-nd // 3)
    for i, d in enumerate(Q.CCN_DOMS):
        ax.text(0.60 - (lc - 3) * 0.135 + (i % lc) * 0.135, 0.95 - (i // lc) * 0.13, Q.CCN_DL[d], color=DC[d], ha="left", va="top",
                fontsize=9, fontweight="bold", transform=ax.transAxes)
    gap = 0.9  # gap between panels, in grid columns
    for k, d in enumerate(Q.CCN_DOMS):
        n_in_row = r1 if k < r1 else nd - r1
        r, j = (1, k) if k < r1 else (2, k - r1)
        w = 20 / n_in_row
        x0, x1 = j * w, (j + 1) * w
        # place by position so all rows share the outer edges exactly
        a = fig.add_subplot(gs[r, 0])
        p0, pr = gs[r, 0].get_position(fig), gs[r, 19].get_position(fig)
        L0, W = p0.x0, pr.x1 - p0.x0
        cw = W / 20
        a.set_position([L0 + x0 * cw + (gap * cw / 2 if j else 0), p0.y0,
                        (x1 - x0) * cw - (gap * cw / 2 if j else 0) - (gap * cw / 2 if j < n_in_row - 1 else 0),
                        p0.height])
        bars(a, prev[dom == d].head(per_domain), 6.8)
        a.set_title(Q.CCN_DL[d], color=DC[d], fontsize=9.5, fontweight="bold", loc="left", pad=2)
    fig.text(0.012, 0.52, "Proportion of frames with object detection", rotation=90, va="center", fontsize=10,
             fontweight="bold")
    save(fig, "fig2a_long_tail" if key == "bv" else "figS_long_tail_vedb", scale=1.0)


# ---- Fig. 2E: categories most over-represented for children and for adults -------------------------------------------
def fig2e_frequency_ratio(n_side=15):
    """log2(BabyView / VEDB frame prevalence) for the n_side most child-heavy and most adult-heavy categories (>= 50 frames
    in each dataset); whiskers ±1 SE from resampling children and sessions (uncertainty_bv_vedb.py)."""
    R = RES_ / f"bv_vedb_renamed{_T}_core"
    fig, axs = plt.subplots(1, 2, figsize=(ts.SLIDE_W, ts.SLIDE_H * 1.15))
    for ax, (f, title) in zip(axs, (("category_frequency_ratio_se.csv", "all frames"),
                                    ("category_frequency_ratio_home_se.csv", "home-scene frames"))):
        t = pd.read_csv(R / f, index_col=0).sort_values("log2_ratio")
        s = pd.concat([t.head(n_side), t.tail(n_side)]); y = np.arange(len(s))
        FS.dump(f"fig2e_frequency_ratio_{'all' if f == 'category_frequency_ratio_se.csv' else 'home'}",
                s.assign(n_categories_ranked=len(t)), index=True)
        col = [C["bv"] if v > 0 else C["vedb"] for v in s.log2_ratio]
        ax.errorbar(s.log2_ratio, y, xerr=s.se, fmt="none", ecolor=ts.MUTED, capsize=2, lw=1)
        ax.scatter(s.log2_ratio, y, c=col, s=26, zorder=3)
        ax.set_yticks(y, s.index, fontsize=8.5); ax.axvline(0, color=ts.FAINT, lw=1, ls="--")
        ax.set_title(f"{title} ({len(t)} categories)", loc="left", fontsize=11)
    fig.supxlabel("log2 frame prevalence ratio, BabyView / VEDB", fontsize=11)
    fig.tight_layout(); save(fig, "fig2e_frequency_ratio")


# ---- Fig. 3A: format by domain, all 35 children ---------------------------------------------------------------------
def fig3a_formats_by_domain():
    """Format by domain, every BabyView child: per domain and format (toy, picture, screen), each child's share of that
    domain's objects (children with >= 20 objects in the domain; categories that are depictions by definition left
    out), mean ± 1 SE across children. Pooled shares are in format_depicted_by_domain.csv."""
    import unit_shares as US
    u = US.per_unit(DOM, exclude_intrinsic=True); u = u[u.dataset == "bv"]
    allu = US.per_unit(); allu = allu[allu.dataset == "bv"]
    doms = [d for d in FS.DOMAIN_ORDER if d in set(u.domain) and (u.domain == d).sum() >= 10]
    F = ["toy", "picture", "screen"]
    FS.dump("fig3a_formats_by_domain", u[u.domain.isin(doms)], private=True)
    fig, axs = plt.subplots(1, 3, figsize=(ts.SLIDE_W, ts.SLIDE_H), sharey=True)
    y = np.arange(len(doms))[::-1]
    for ax, f in zip(axs, F):
        for yi, d in zip(y, doms):
            v = u[u.domain == d][f] * 100
            FS.units(ax, yi, v, ts.MUTED, width=.5, s=10, horizontal=True, seed=int(yi))
            FS.mean_se(ax, yi, v.mean(), v.std() / np.sqrt(len(v)), horizontal=True, width=.55)
        ax.set_title(f"{f}  (all objects: {allu[f].mean() * 100:.1f}%)", loc="left", fontsize=11)
        ax.set_xlim(left=0); ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    axs[0].set_yticks(y, [DL.get(d, d) for d in doms])
    for tk, d in zip(axs[0].get_yticklabels(), doms):
        tk.set_color(DC.get(d, DC["other"])); tk.set_fontweight("bold")
    fig.suptitle(f"{len(allu)} children: dots = children (≥ 20 objects in the domain); line = mean ± 1 SE", x=.01, ha="left",
                 fontsize=11, color=ts.MUTED)
    fig.supxlabel("% of the domain's objects", fontsize=12, fontweight="bold")
    fig.tight_layout(); save(fig, "fig3a_formats_by_domain")


# ---- Fig. 5A: percentile RDMs, five datasets ------------------------------------------------------------------------
def fig5a_rdms():
    T = Q.tables()
    z = np.load(HERE / f"out/crossdataset_renamed{_T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    order = Q._rdm_order(T); n = len(order); iu = np.triu_indices(n, 1)
    keys = ["bv", "vedb", "lvis", "things", "imagenet"]
    R = {k: Q.rdm(T[k], order) for k in keys}
    doms = [Q.DDOM[c] for c in order]
    FS.dump("fig5a_rdms", pd.DataFrame([dict(dataset=k, category_a=order[i], category_b=order[j], domain_a=doms[i], domain_b=doms[j],
                                             cosine_distance=R[k][i, j]) for k in keys for i, j in zip(*iu)]))
    starts = [0] + [i for i in range(1, n) if doms[i] != doms[i - 1]]; ends = starts[1:] + [n]
    fig = plt.figure(figsize=(15, 3.9))
    w = 0.158; x0 = 0.115
    axs = [fig.add_axes([x0 + i * (w + 0.012), 0.06, w, 0.78]) for i in range(5)]
    for ax, k in zip(axs, keys):
        im = ax.imshow(Q._pct(R[k]), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        Q._blocks(ax, starts, lw=0.6)
        name = {"bv": "BabyView (child)", "vedb": "VEDB (adult)"}.get(k, L[k])
        ax.set_title(name, fontsize=12, fontweight="bold", color=C[k], pad=18)
        if k != "bv":
            ax.text(0.5, 1.01, f"ρ with BabyView = {spearmanr(R[k][iu], R['bv'][iu]).statistic:.2f}", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=9.5, color=ts.MUTED)
    cax = fig.add_axes([x0 + 5 * (w + 0.012), 0.2, 0.008, 0.5])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 1]); cb.ax.set_yticklabels(["0", "100"], fontsize=8); cb.outline.set_visible(False)
    cax.set_title("dissimilarity\npercentile", fontsize=8, loc="left")
    ax0 = axs[0]; mids = [(a + b - 1) / 2 for a, b in zip(starts, ends)]; ys = list(mids); gap = n * 0.07
    for _ in range(50):
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < gap:
                ys[i] = ys[i - 1] + gap
        if ys[-1] > n - 1:
            ys = [y - (ys[-1] - (n - 1)) for y in ys]
    for a, m, y in zip(starts, mids, ys):
        d = doms[a]
        ax0.annotate(DL.get(d, d), xy=(-0.5, m), xytext=(-n * 0.08, y), ha="right", va="center", fontsize=9,
                     color=DC.get(d, DC["other"]), fontweight="bold", annotation_clip=False,
                     arrowprops=dict(arrowstyle="-", color=DC.get(d, DC["other"]), lw=0.7, shrinkA=1, shrinkB=0))
    save(fig, "fig5a_rdms_five_datasets")


# ---- Fig. 6C: real objects only, with LVIS ---------------------------------------------------------------------------
def fig6c_real_only():
    RES = RES_ / f"crossdataset_renamed{_T}_core"
    dr = pd.read_csv(RES / "cluster_strength_by_domain_real.csv"); dr = dr[(dr.model == "dinov3") & (dr.domain != "ALL")]
    sg = pd.read_csv(RES / "cluster_strength_by_domain_real_differences.csv")
    sg = sg[(sg.model == "dinov3") & (sg.measure == "delta_sd")]
    doms = [d for d in Q._doms(["animals", "vehicles", "food_drink", "clothing", "furniture_rooms", "household", "toys"]) if d in set(dr.domain)]
    ks = ["things", "imagenet", "lvis", "vedb_real", "bv_real", "bv"]; w = 0.135
    off = {k: (j - 2.5) * w for j, k in enumerate(ks)}
    lab = dict(L, vedb_real="VEDB, real objects", bv_real="BabyView, real objects")
    FS.dump("fig6c_real_only_by_domain", dr[dr.domain.isin(doms) & dr.dataset.isin(ks)])
    fig, ax = plt.subplots(figsize=(ts.SLIDE_W, ts.SLIDE_H))
    for k in ks:
        s = dr[dr.dataset == k].set_index("domain").reindex(doms); x = np.arange(len(doms)) + off[k]
        kw = dict(color="white", edgecolor=C["bv"], lw=1.5, hatch="//") if k == "bv" else dict(color=C[k])
        ax.bar(x, s.delta_sd, w * 0.92, label="BabyView, all formats" if k == "bv" else lab[k], **kw)
        ax.errorbar(x, s.delta_sd, yerr=s.se_sd, fmt="none", color=ts.INK, capsize=1.5, lw=0.9)   # ±1 bootstrap SE
        pair = {"things": "bv_real - things", "imagenet": "bv_real - imagenet", "lvis": "bv_real - lvis",
                "vedb_real": "bv_real - vedb_real", "bv": "bv - bv_real"}.get(k)
        if pair:
            st = sg[sg.pair == pair].set_index("domain").reindex(doms).stars.fillna("")
            for xi, hi, t in zip(x, s.delta_sd + s.se_sd, st):
                if t and t != "n.s.":
                    ax.text(xi, hi + .04, t, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(len(doms)), [DL[d] for d in doms], rotation=30, ha="right", rotation_mode="anchor")
    for tk, d in zip(ax.get_xticklabels(), doms):
        tk.set_color(DC[d]); tk.set_fontweight("bold")
    ax.set_ylabel("domain clustering (Δ / SD)"); ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=10); ax.set_ylim(0, 5.2)
    ax.set_title(f"Real objects only ({sum(1 for l in open(ts.ANALYSIS.parent / 'data' / 'included_categories_qwen_core_real.txt') if l.strip())} categories; ± 1 SE). Stars: BabyView real vs each dataset (on hatched bars: all formats\n"
                 "vs real), BH across domains × comparisons (* q < .05, ** < .01, *** < .001)", loc="left", fontsize=10.5)
    fig.tight_layout(); save(fig, "fig6c_real_only_by_domain")


# ---- Fig. 5B (2026-11-22): domain clustering, BabyView compared with each dataset ---------------------------------------
def fig6a_bv_vs_each():
    """Domain clustering (Δ/SD) per dataset on the main set, ±1 SE (within-domain category bootstrap, 10,000 draws shared by
    all datasets). BabyView is compared with each dataset on its own (VEDB, THINGS, LVIS, ImageNet): the number above
    each dataset is BabyView minus that dataset, with the BH-corrected bootstrap test across the four comparisons
    (crossdataset_analysis: cluster_strength_differences_core.csv). No pooling of datasets."""
    X = RES_ / f"crossdataset_renamed{_T}_core"
    cs = pd.read_csv(X / "cluster_strength_core.csv"); cs = cs[cs.model == "dinov3"].set_index("dataset")
    df = pd.read_csv(X / "cluster_strength_differences_core.csv")
    df = df[(df.model == "dinov3") & (df.measure == "delta_sd")].set_index("pair")
    order = [("bv", "BabyView\n(child)"), ("vedb", "VEDB\n(adult)"), ("things", "THINGS"), ("lvis", "LVIS"), ("imagenet", "ImageNet")]
    FS.dump("fig5b_cluster_bv_vs_each", cs.loc[[k for k, _ in order], ["n", "delta_sd", "delta_sd_se"]].reset_index()
            .merge(df.reset_index().assign(dataset=lambda d: d.pair.str.replace("bv - ", "", regex=False))
                   [["dataset", "diff", "ci_low", "ci_high", "p_boot", "q_bh"]], on="dataset", how="left"))
    x = np.array([0, 1.25, 2.25, 3.25, 4.25])
    fig, ax = plt.subplots(figsize=(ts.SLIDE_W * 0.7, ts.SLIDE_H))
    v = np.array([cs.loc[k, "delta_sd"] for k, _ in order]); se = np.array([cs.loc[k, "delta_sd_se"] for k, _ in order])
    ax.axhline(v[0], color=C["bv"], lw=1, ls="--", alpha=.6, zorder=1)
    for xi, (k, _), vi, si in zip(x, order, v, se):
        ax.errorbar(xi, vi, yerr=si, fmt="o", ms=12 if k == "bv" else 10, color=ts.DS_COLOR[k], mec="white", mew=1.2,
                    capsize=5, lw=2, zorder=3)
        ax.text(xi + .14, vi, f"{vi:.2f}", va="center", ha="left", fontsize=11, color=ts.INK, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    top = (v + se).max(); lo = (v - se).min(); rng = top - lo
    for xi, (k, _) in zip(x[1:], order[1:]):
        r = df.loc[f"bv - {k}"]; st = FS.stars(r.q_bh, "n.s.")
        ax.text(xi, top + rng * .16, f"{r['diff']:+.2f}\n{st}", ha="center", va="bottom", fontsize=11,
                fontweight="bold" if st != "n.s." else "normal", color=ts.INK if st != "n.s." else ts.MUTED)
    ax.text(x[0], top + rng * .16, "BabyView\nminus:", ha="center", va="bottom", fontsize=10, color=ts.MUTED)
    ax.set_xticks(x, [l for _, l in order]); ax.set_xlim(-.6, 4.8)
    ax.set_ylim(max(0, lo - rng * .3), top + rng * .62)
    ax.set_ylabel("domain clustering (Δ / SD)")
    ax.set_title(f"{int(cs.loc['bv', 'n'])} categories; ± 1 SE (categories resampled within domains)", loc="left", fontsize=10,
                 color=ts.MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); save(fig, "fig5b_cluster_bv_vs_each")


# ---- Fig. 7B-C: all 35 children -------------------------------------------------------------------------------------
def domain_stats(D, cs, raw=False, idx=None):
    """Delta / SD (or raw delta) of RDM D over categories cs; idx = a bootstrap draw of category indices (pairs of a
    category with its own copy left out, as in the dataset-level bootstrap)."""
    sem = np.array([DOM.get(c, "other") for c in cs]); ix = np.arange(len(cs)) if idx is None else idx
    i, j = np.triu_indices(len(ix), 1); a, b = ix[i], ix[j]; ok = a != b
    x = D[a[ok], b[ok]]; same = sem[a][ok] == sem[b][ok]
    d = x[~same].mean() - x[same].mean()
    return d if raw else d / x.std()


def strat_draws(cs, n, rng):
    """Category bootstrap within domains (each domain keeps its size), as in crossdataset_analysis draws()."""
    sem = np.array([DOM.get(c, "other") for c in cs])
    by = [np.flatnonzero(sem == d) for d in sorted(set(sem))]
    return [np.concatenate([rng.choice(v, len(v)) for v in by]) for _ in range(n)]


def fig7_children(min_n=20, n_boot=10000, min_shared=20):
    T = Q.tables(); TH = T["things"]; CORE = set(Q.CORE)
    z = np.load(PRIV / f"open_renamed{_T}/sums_dinov3.npz", allow_pickle=True)
    subj, cats = list(z["subjects"]), list(z["categories"]); S, N = z["sum_all"], z["n_all"]
    ft = pd.read_csv(PRIV / f"open_renamed{_T}/frames_total.csv").set_index("subject").frames
    rng = np.random.default_rng(0)
    CM, rows = {}, []
    for i, sb in enumerate(subj):
        keep = N[i] >= min_n
        CM[sb] = pd.DataFrame(S[i][keep] / N[i][keep, None], index=np.array(cats)[keep])
        sh = [c for c in CM[sb].index if c in TH.index and c in CORE]   # the core categories, as in Figs. 5-6
        Dc, Dt = Q.rdm(CM[sb], sh), Q.rdm(TH, sh)
        d = domain_stats(Dc, sh) - domain_stats(Dt, sh)
        dr = strat_draws(sh, n_boot, rng)
        bc = np.array([domain_stats(Dc, sh, idx=ix) for ix in dr])
        bs = bc - np.array([domain_stats(Dt, sh, idx=ix) for ix in dr])
        rows.append(dict(subject=sb, frames=int(ft[sb]), categories=len(sh), child=domain_stats(Dc, sh),
                         delta_diff=domain_stats(Dc, sh, raw=True) - domain_stats(Dt, sh, raw=True),
                         things=domain_stats(Dt, sh), diff=d, se=bs.std(ddof=1), child_se=bc.std(ddof=1),
                         lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         p_boot=max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 2 / len(bs))))
    r = pd.DataFrame(rows).sort_values("frames").reset_index(drop=True)
    r["q_bh"] = FS.bh(r.p_boot)                                   # BH across the children
    r.to_csv(RES_ / f"open_renamed{_T}" / "per_child_clustering_things_all35.csv", index=False)
    pairs = []
    for x in range(len(subj)):
        for y in range(x + 1, len(subj)):
            a, b = CM[subj[x]], CM[subj[y]]; sh = a.index.intersection(b.index)
            if len(sh) < min_shared: continue
            pairs.append(dict(a=subj[x], b=subj[y], n_categories=len(sh),
                              spearman=spearmanr(Q.rdm(a, sh)[np.triu_indices(len(sh), 1)],
                                                 Q.rdm(b, sh)[np.triu_indices(len(sh), 1)]).statistic))
    P = pd.DataFrame(pairs); P.to_csv(RES_ / f"open_renamed{_T}" / "individual_rdm_pairs_all35.csv", index=False)

    fig, ax = plt.subplots(figsize=(ts.SLIDE_W, ts.SLIDE_H * 1.5))       # 35 rows: room for every row label
    y = np.arange(len(r))
    ym = len(r) + 0.9                                             # summary row: mean over children ± 1 SE across children
    for col_, k in (("things", "things"), ("child", "bv")):
        m_, se_ = r[col_].mean(), r[col_].std(ddof=1) / np.sqrt(len(r))
        ax.errorbar(m_, ym, xerr=se_, fmt="D", ms=8, color=C[k], capsize=4, lw=2, zorder=4)
    ax.axhline(len(r) + 0.2, color=ts.FAINT, lw=0.8)
    ax.hlines(y, r.things, r.child, color=ts.FAINT, lw=2)
    sig = (r.q_bh < .05) & (r["diff"] > 0)
    ax.scatter(r.things, y, s=40, color=C["things"], label="THINGS, same categories", zorder=3)
    ax.errorbar(r.child, y, xerr=r.child_se, fmt="none", ecolor=C["bv"], elinewidth=1, alpha=.6, zorder=2)   # ±1 SE per child
    ax.scatter(r.child[sig], y[sig], s=50, color=C["bv"], label="child > THINGS (BH q < .05)", zorder=3)
    ax.scatter(r.child[~sig], y[~sig], s=50, color="white", edgecolor=C["bv"], lw=1.4, label="n.s.", zorder=3)
    ax.set_yticks(list(y) + [ym], [f"{f / 1000:.1f}k · {n}" if f < 10_000 else f"{f / 1000:.0f}k · {n}" for f, n in zip(r.frames, r.categories)]
                  + [f"mean of {len(r)} (± SE)"], fontsize=7.5)
    ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_fontsize(9)
    ax.set_ylabel("children (frames · core categories)", fontsize=11)
    ax.set_xlabel("domain clustering (Δ / SD)"); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=10)
    ax.set_title(f"All {len(r)} children: child > THINGS for {(r['diff'] > 0).sum()} of {len(r)} "
                 f"({sig.sum()} significant, BH across children)", loc="left", fontsize=12)
    fig.tight_layout(); save(fig, "fig7b_children_vs_things")

    fig, ax = plt.subplots(figsize=(ts.SLIDE_W * 0.75, ts.SLIDE_H * 0.85))
    ax.hist(P.spearman, bins=np.arange(0.44, 0.82, 0.015), color=C["bv"], edgecolor="white")
    ax.axvline(P.spearman.mean(), color=ts.INK, lw=1.8)
    ax.text(0.03, 0.95, f"mean ρ = {P.spearman.mean():.2f}\nrange {P.spearman.min():.2f}–{P.spearman.max():.2f}\n"
            f"{len(P)} pairs, {P.n_categories.min()}–{P.n_categories.max()} shared categories",
            transform=ax.transAxes, va="top", fontsize=11)
    ax.set_xlabel("Spearman ρ between two children's RDMs"); ax.set_ylabel("pairs of children")
    fig.tight_layout(); save(fig, "fig7c_children_pairs")
    print(r[["frames", "categories", "child", "things", "diff", "lo", "hi", "delta_diff"]].round(3).to_string()); print("dsd>0", (r["diff"] > 0).sum(), "q<.05", (r.q_bh < .05).sum(), "delta>0", (r.delta_diff > 0).sum(), "big dsd>0", (r[r.frames >= 10000]["diff"] > 0).sum())
    print("pairs:", len(P), P.spearman.describe().round(3).to_dict(), "shared", P.n_categories.min(), P.n_categories.max())
    big = set(ft[ft >= 10_000].index)
    Pb = P[P.a.isin(big) & P.b.isin(big)]
    print("pairs among >=10k children:", len(Pb), round(Pb.spearman.mean(), 3), round(Pb.spearman.min(), 3), round(Pb.spearman.max(), 3))
    return r, P


def fig7a_all_children(min_n=20, ncol=7):
    """Every child's RDM on the core categories with >= min_n of the child's boxes, BabyView's pooled order, percentile
    color within each RDM; ordered by number of annotated frames."""
    T = Q.tables(); order = Q._rdm_order(T)
    z = np.load(PRIV / f"open_renamed{_T}/sums_dinov3.npz", allow_pickle=True)
    subj, cats = list(z["subjects"]), list(z["categories"]); S, N = z["sum_all"], z["n_all"]
    ft = pd.read_csv(PRIV / f"open_renamed{_T}/frames_total.csv").set_index("subject").frames
    kids = sorted(subj, key=lambda s_: -ft[s_])
    nrow = int(np.ceil(len(kids) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(ts.SLIDE_W, ts.SLIDE_W * nrow / ncol * 1.08))
    for ax in axs.flat:
        ax.axis("off")
    for j, (ax, sb) in enumerate(zip(axs.flat, kids)):
        i = subj.index(sb)
        cs = [c for c in order if c in cats and N[i, cats.index(c)] >= min_n]
        M = pd.DataFrame(S[i, [cats.index(c) for c in cs]] / N[i, [cats.index(c) for c in cs], None], index=cs)
        doms = [Q.DDOM[c] for c in cs]; starts = [0] + [q for q in range(1, len(cs)) if doms[q] != doms[q - 1]]
        ax.axis("on"); ax.imshow(Q._pct(Q.rdm(M, cs)), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        Q._blocks(ax, starts, lw=0.35)
        f = ft[sb]
        ax.set_title(f"{f / 1000:.0f}k fr · {len(cs)}" if f >= 10_000 else f"{f / 1000:.1f}k fr · {len(cs)}", fontsize=7.5,
                     pad=2, color=ts.INK if f >= 10_000 else ts.MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.01, wspace=0.08, hspace=0.25)
    save(fig, "fig7a_subject_rdms", scale=1.0)


def resp_blur():
    """Response Figure 7: crop sharpness (left) and domain clustering on all / sharpest half / sharpest third (right)."""
    D_ = PRIV / f"bv_vedb_renamed{_T}"                       # the renamed run's box sample (the core run reuses it)
    sh = pd.read_csv(D_ / "sharpness.csv.gz"); col = "sharpness"
    sh["dataset"] = np.load(D_ / "sample_dinov3.npz", allow_pickle=True)["dataset"]
    sh = sh[np.isfinite(sh[col]) & (sh[col] > 0)]
    B = pd.read_csv(RES_ / f"bv_vedb_renamed{_T}_core/blur_control.csv"); B = B[B.model == "dinov3"]
    Dd = pd.read_csv(RES_ / f"bv_vedb_renamed{_T}_core/blur_control_differences.csv"); Dd = Dd[Dd.model == "dinov3"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ts.SLIDE_W, ts.SLIDE_H * 0.8), gridspec_kw={"width_ratios": [1.2, 1]})
    bins = np.linspace(-1, 4, 70)
    for d in ("bv", "vedb"):
        v = np.log10(sh.loc[sh.dataset == d, col].clip(lower=1e-3))
        a.hist(v, bins=bins, density=True, histtype="step", lw=2.2, color=C[d], label=L[d])
    bvv = np.log10(sh.loc[sh.dataset == "bv", col].clip(lower=1e-3))
    for q in (50, 67):
        a.axvline(np.percentile(bvv, q), color=ts.MUTED, ls="--", lw=1.2)
    a.set_xlabel("crop sharpness (log10 Laplacian variance)"); a.set_ylabel("density")
    a.set_ylim(0, a.get_ylim()[1] * 1.3); a.legend(loc="upper right", fontsize=10)     # headroom: legend above the curves
    a.set_title("dashed: BabyView 50th / 67th percentile", loc="left", fontsize=10, color=ts.MUTED)
    cuts = ["all crops", "> BV p50", "> BV p67"]; lab = ["all crops", "sharpest\nhalf", "sharpest\nthird"]
    off = {"things": -0.08, "vedb": 0.0, "bv": 0.08}                 # small dodge so the ±SE whiskers do not overlap
    for j, d in enumerate(("things", "vedb", "bv")):
        t = B[B.dataset == d].set_index("sharp_cut").loc[cuts]
        b.errorbar(np.arange(3) + off[d], t.delta_sd, yerr=t.delta_sd_se, fmt="-o", color=C[d], lw=2.2, ms=8, capsize=0, elinewidth=1.6)
        b.text(2.2, t.delta_sd.iloc[-1], {"bv": "BabyView", "vedb": "VEDB", "things": "THINGS"}[d], color=C[d],
               va="center", fontsize=10.5, fontweight="bold")
    hi = (B.delta_sd + B.delta_sd_se).max()
    for k, c in enumerate(cuts):
        r = Dd[(Dd.sharp_cut == c) & (Dd.pair == "bv - things")].iloc[0]
        b.text(k, hi * 1.08, f"{r['diff_sd']:+.2f} {FS.stars(r['q_bh_sd'])}", ha="center", fontsize=9.5, color=ts.INK)
    b.text(-0.3, hi * 1.17, "BabyView − THINGS (BH across the three cuts):", fontsize=9.5, color=ts.MUTED)
    b.set_xticks(range(3), lab); b.set_ylim(0, hi * 1.27); b.set_xlim(-0.35, 2.85)
    b.set_ylabel("domain clustering, Δ / SD")
    n = int(B.categories.iloc[0])
    b.set_title(f"DINOv3, {n} categories (± SE)", loc="left", fontsize=10, color=ts.MUTED)
    fig.tight_layout(w_pad=3)
    ts.bolden(fig, ts.TEXT_SCALE)
    FS.text_overlaps(fig, "R3a_blur_sharpness")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"R3a_blur_sharpness.{ext}", bbox_inches="tight", pad_inches=0.08, dpi=200)
    plt.close(fig)
    if RESP.exists():
        for ext in ("png", "pdf"):
            shutil.copy(OUT / f"R3a_blur_sharpness.{ext}", RESP / f"R3a_blur_sharpness.{ext}")
    print("wrote R3a_blur_sharpness")


MONT = TALK / "figures" / "private" / "montages"
# talk montage -> manuscript panel. These show family homes (BabyView frames), so they are copied ONLY into the
# git-ignored manuscript draft folder, never into figures/manuscript/. Made by talk-figures/unr-2026/make_talk_montages.py.
MONTAGES = {"pipeline_crop_embed_average": "fig1a_pipeline_example", "most_depicted": "fig3b_most_depicted",
            "var_format": "fig3d_animals_by_format", "grid_fish_dog": "fig3e_fish_dog_child_adult",   # main set (2026-11-22)
            "strategy_similar_dissimilar": "fig4b_similar_dissimilar_things",
            "strategy_similar_dissimilar_imagenet": "figS_similar_dissimilar_imagenet",
            "strategy_similar_dissimilar_vedb": "figS_similar_dissimilar_vedb",
            "strategy_similar_dissimilar_lvis": "figS_similar_dissimilar_lvis",
            "var_exemplar": "figS_variation_exemplars", "var_viewpoint": "figS_variation_viewpoints",
            "grid_bus_truck": "figS_bus_truck_child_adult", "grid_cow_sheep": "figS_cow_sheep_child_adult",
            "grid_bear_rabbit": "figS_bear_rabbit_child_adult",
            "frames_chair": "figS_frames_chair", "frames_table": "figS_frames_table",
            "depicted_si": "figS_depicted_by_category"}             # SI: BabyView depictions, crowd-confirmed (2026-11-24)


# hand-picked versions (make_picked_montages.py; crowd-valid BabyView crops) replace the random ones once they exist
PICKED = {"fig4b_similar_dissimilar_things": "similar_dissimilar_things", "figS_similar_dissimilar_imagenet": "similar_dissimilar_imagenet",
          "figS_similar_dissimilar_vedb": "similar_dissimilar_vedb", "figS_similar_dissimilar_lvis": "similar_dissimilar_lvis",
          "fig3d_animals_by_format": "fig3d_animals_by_format", "fig3b_most_depicted": "fig3b_most_depicted",
          "fig3e_fish_dog_child_adult": "grid_fish_dog", "figS_bus_truck_child_adult": "grid_bus_truck",
          "figS_cow_sheep_child_adult": "grid_cow_sheep", "figS_bear_rabbit_child_adult": "grid_bear_rabbit"}


def montages():
    """Copy the exemplar montages (private) into the manuscript draft's figures folder: the hand-picked version when it
    exists, else the earlier random one; missing montages are listed, not fatal."""
    if not DRAFT.exists():
        return
    for src, dst in MONTAGES.items():
        pk = MONT / f"{PICKED.get(dst, '-')}_picked.jpg"
        f = pk if pk.exists() else MONT / f"{src}.jpg"
        if not f.exists():
            print("montage missing (make the picks):", dst); continue
        shutil.copy(f, DRAFT / f"{dst}.jpg")
        print("montage", dst, "(hand-picked)" if f == pk else "(random, not yet hand-picked)")


def copy_in():
    """Panels made elsewhere, already DINOv3-only and current."""
    for src, dst in ((HERE / f"figures/manuscript_dinov3{_T}/fig4a_rdm_agreement.png", "fig5b_rdm_agreement"),
                     (HERE / f"figures/bv_vedb_renamed{_T}/scene_statistics_within_child_density.png", "fig8b_within_child"),
                     (HERE / f"figures/manuscript_dinov3{_T}/fig7c_age_trends.png", "fig8c_age_trends"),
                     (HERE / f"figures/bv_vedb_renamed{_T}/dev_within_child.png", "figS_within_child_development")):
        for s in (src, src.with_suffix(".pdf")):
            if s.exists():
                shutil.copy(s, OUT / f"{dst}{s.suffix}")
                if DRAFT.exists():
                    shutil.copy(s, DRAFT / f"{dst}{s.suffix}")
        print("copied", dst)


def _vedb_long_tail():
    """SI VEDB long tail, drawn in the Fig. 2A layout (make_main_figures.py); replaces long_tail("vedb")."""
    import make_main_figures as MM
    MM.style(); MM.fig2_frequency(ds="vedb")


if __name__ == "__main__":
    ts.setup()
    only = sys.argv[1:]
    steps = {
        "validation": lambda: (A.a01_scorecard(), A.a02_category_pr(by_domain=False), A.a03_format_confusion()),
        "long_tail": lambda: (long_tail("bv"), _vedb_long_tail(), Q.q03_rank_frequency(), Q.q16_frequency_imagenet(), Q.q04_scatter(), fig2e_frequency_ratio()),
        "formats": lambda: (fig3a_formats_by_domain(), Q.q14_depicted_categories(), Q.q05_formats()),
        "similarity": Q.q13_similarity,
        "rdms": fig5a_rdms,
        "clustering": lambda: (fig6a_bv_vs_each(), Q.q09b_bv_vs_each_by_domain("dinov3"), fig6c_real_only()),
        "children": lambda: (fig7a_all_children(), fig7_children()),
        "age": Q.q06_size,
        "copy": copy_in,
        "montages": montages,
        "resp": resp_blur,
    }
    for k, f in steps.items():
        if not only or k in only:
            f()
