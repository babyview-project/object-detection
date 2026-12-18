#!/usr/bin/env python3
"""Main-text figures drawn at print size (2026-11-22): few panels, few labels, text >= 8 pt at the size printed.

Full-width figures are 7.0 in wide, one-column panels 3.4 in; nothing is scaled down in LaTeX (include at width =
the figure's own width), so the sizes below are the printed sizes. Every panel writes the table it plots (FS.dump).
  fig2_frequency       A: all categories ranked by frame prevalence, colored by domain, top ones named; below it,
                       one small panel per domain (its 10 most frequent categories, named; n and alpha);
                       B: BabyView vs VEDB prevalence (log-log), a few named
  fig3a_depicted       share of each domain's objects that are depicted: BabyView and VEDB (mean +- 1 SE over
                       children / sessions) and THINGS (pooled; format probe)
  fig5a_rdms           the five RDMs (percentile color), domain blocks outlined
  fig5b_clustering     domain clustering per dataset, BabyView minus each dataset
  fig6_children        RDMs of the six children with the most frames (all 18 in the SI figure)
  python make_main_figures.py        (QOV_DOMAINS=things27 for the THINGS-27 versions)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import make_manuscript_figures as M

Q, FS, ts, _T = M.Q, M.FS, M.ts, M._T
DC, DL, C = FS.DOMAIN_COLOR, FS.DOMAIN_LABEL, FS.DS_COLOR
RES = M.RES_
MAIN = list(Q.CORE)
INK, MUTED = "#222222", "#6B6B6B"
MASK = "--mask" in __import__("sys").argv     # gray out BabyView / VEDB crops (layout check)
MASK_DIR = __import__("os").environ.get("QOV_MASK_DIR")   # with --mask: write only <name>_masked.png here
DSN = {"bv": "BabyView", "vedb": "VEDB", "things": "THINGS", "lvis": "LVIS", "imagenet": "ImageNet"}


def style():
    FS.apply()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.7, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelweight": "normal"})


def save(fig, name, private=False):
    if MASK:                                                  # layout check: never overwrite the real outputs
        if MASK_DIR:
            fig.savefig(f"{MASK_DIR}/{name}_masked.png", dpi=150); print("wrote masked check", name)
        plt.close(fig); return
    FS.text_overlaps(fig, name)                               # prints any overlapping labels
    for ext in ("pdf", "png"):
        if not private:
            fig.savefig(M.OUT / f"{name}.{ext}", dpi=300)
        if M.DRAFT.exists():
            fig.savefig(M.DRAFT / f"{name}.{ext}", dpi=300)
    plt.close(fig); print("wrote", name)


def dom(c):
    d = Q.DDOM.get(c, "other"); return d if d in DC else "other"


def fig2_frequency(top=50, ds="bv"):
    """A (one combined plot): the `top` most frequent categories, named and colored by domain, and below them one panel
    per domain with its 10 most frequent categories (n, alpha). B (below A): children vs adults, with the domain key."""
    from matplotlib.ticker import FuncFormatter
    P = pd.read_csv(RES / f"main_set{_T}" / "prevalence.csv", index_col=0)
    p = P[f"{ds}_all"].sort_values(ascending=False) * 100
    d = [dom(c) for c in p.index]
    if ds != "bv":                                          # SI: the same panel A for VEDB, no panel B
        return fig2_long_tail_only(P, p, d, top, ds)
    FS.dump("main_fig2a_long_tail", pd.DataFrame({"category": p.index, "domain": d, "pct_frames": p.values, "rank": range(1, len(p) + 1)}))
    doms = [x for x in FS.DOMAIN_ORDER if x in set(d)] + (["other"] if "other" in set(d) and "other" not in FS.DOMAIN_ORDER else [])
    ncol = 4 if len(doms) <= 8 else 5; nrow = -(-len(doms) // ncol)
    H = 2.25 + 1.62 * nrow + (1.95 if FIG2_PANEL_B else 0)
    fig = plt.figure(figsize=(7.0, H)); y = lambda inch: 1 - inch / H          # noqa: E731  (inches from the top)
    XL, XR = 0.075, 0.99                # every panel's plot edges (figure fraction): 0.525 and 6.93 in
    # A, top: the most frequent categories, named
    ax = fig.add_axes([XL, y(1.62), XR - XL, 1.38 / H])
    q = p.head(top); dq = d[:top]
    ax.bar(np.arange(len(q)), q.values, width=0.78, color=[DC[x] for x in dq], lw=0)
    ax.set_xticks(np.arange(len(q)), q.index, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    ax.tick_params(axis="x", length=0, pad=1.5); ax.set_xlim(-0.7, len(q) - 0.3)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.spines[["top", "right"]].set_visible(False)   # no box
    fig.text(0.008, y((2.25 + 1.62 * nrow) / 2), "% of frames with a detection", rotation=90, ha="left", va="center", fontsize=8.5)
    ax.set_title(f"Children see a few categories very often (top {top} of {len(p)} categories; below: by domain)", loc="left")
    if FIG2_PANEL_B:
        fig.text(0.004, y(0.24 - 6 / 72), "A", fontsize=9, fontweight="bold", va="baseline")   # letters left of the plot edges
    _domain_legend(ax, doms)
    # A, below: one panel per domain (outer panels flush with A's left and right edges)
    L = pd.read_csv(RES / f"main_set{_T}" / "long_tail_powerlaw.csv")
    L = L[(L.dataset == ds) & (L.formats == "all")].set_index("domain")
    rows = _domain_panels(fig, p, d, doms, L, ncol, y, XL, XR)
    FS.dump("main_fig2a_domain_long_tails", pd.DataFrame(rows))
    if not FIG2_PANEL_B:                      # 2026-12-17: panel B cut (its exemplars repeat Fig. 3 and SI A6)
        save(fig, "main_fig2_frequency", private=True)
        return
    # B, below A: categories children see mostly as depictions (2 vehicles, 2 animals): BabyView vs VEDB exemplars
    yb = 2.25 + 1.62 * nrow + 0.05
    fig.text(0.004, y(yb), "B", fontsize=9, fontweight="bold", va="top")
    fig.text(XL, y(yb), "Many of children's objects are depictions", fontsize=9, fontweight="bold", va="top")
    g = pd.read_csv(M.HERE / "results" / "crossdataset_renamed" / "depiction_gap_bv_vs_vedb.csv").set_index("category")
    T_IN, GT, LW_ = 0.42, 0.04, 0.72                          # tile size, gap, label width (inches)
    CW = LW_ + 5 * (T_IN + GT) - GT + 0.10                    # one column block: labels, 3 + 2 tiles
    CS = (XR - XL) * 7.0 - 2 * CW                             # space between the two blocks: last tile ends at XR
    rows_b = []
    for k, c in enumerate(FIG2B_CATS):
        r_, c_ = divmod(k, 2)
        x0 = XL * 7.0 + c_ * (CW + CS); y0 = yb + 0.42 + r_ * (T_IN + 0.22)
        fig.text(x0 / 7.0, y(y0 + 0.02), c, fontsize=8.5, fontweight="bold", va="top")
        fig.text(x0 / 7.0, y(y0 + 0.19), "% depictions:", fontsize=6.5, color=MUTED, va="top")
        fig.text(x0 / 7.0, y(y0 + 0.31), f"children {g.bv_depicted[c]:.0%}", fontsize=6.5, color=C["bv"], va="top")
        fig.text(x0 / 7.0, y(y0 + 0.43), f"adults {g.vedb_depicted[c]:.0%}", fontsize=6.5, color=C["vedb"], va="top")
        xt = x0 + LW_
        for ds_, n_ in (("bv", 3), ("vedb", 2)):
            for j, (path, fmt) in enumerate(montage_tiles(c, ds_, n_)):
                ax_ = fig.add_axes([xt / 7.0, y(y0 + T_IN), T_IN / 7.0, T_IN / H])
                ax_.imshow(montage_img(path)); ax_.set_xticks([]); ax_.set_yticks([])
                for sp in ax_.spines.values():
                    sp.set_visible(True); sp.set_color(FS.FMT_COLOR.get(fmt, FS.FMT_COLOR["real"])); sp.set_linewidth(2.2)
                rows_b.append(dict(category=c, dataset=ds_, tile=j, format=fmt, bv_depicted=g.bv_depicted[c],
                                   vedb_depicted=g.vedb_depicted[c]))
                xt += T_IN + GT
            xt += 0.10
        if r_ == 0:                                           # column heads
            fig.text((x0 + LW_) / 7.0, y(yb + 0.38), "children (BabyView)", fontsize=7, color=C["bv"], va="bottom")
            fig.text((x0 + LW_ + 3 * (T_IN + GT) + 0.10) / 7.0, y(yb + 0.38), "adults (VEDB)", fontsize=7, color=C["vedb"],
                     va="bottom")
    FS.dump("main_fig2b_depicted_exemplars", pd.DataFrame(rows_b))
    hs = [plt.Line2D([], [], marker="s", ls="", ms=6, mfc="white", mec=FS.FMT_COLOR[f], mew=2) for f in ("real", "toy", "picture", "screen")]
    yl = yb + 0.42 + 2 * (T_IN + 0.22) + 0.02                 # format key below the rows
    fig.text(XL, y(yl + 0.10), "tile border = Qwen's format:", fontsize=7, color=MUTED, va="center")
    fig.legend(hs, ["real", "toy", "picture", "screen"], loc="center left", bbox_to_anchor=(XL + 1.50 / 7.0, 1 - (yl + 0.10) / H),
               frameon=False, ncol=4, fontsize=7, handletextpad=0.2, columnspacing=0.9, borderaxespad=0)
    save(fig, "main_fig2_frequency", private=True)     # BabyView crops: private outputs only


FIG2_PANEL_B = False                                        # Fig. 2B (depicted exemplars, BabyView vs VEDB) cut 2026-12-17
FIG2B_CATS = ["tractor", "bus", "sheep", "turtle"]          # 2 vehicles, 2 animals: >= 98% depicted for children
PICKS_DIR = M.HERE.parent / "talk-figures" / "unr-2026" / "figures" / "private" / "montages" / "picks"


def montage_tiles(cat, ds, n):
    """Exemplar crops for Fig. 2B: hand picks (picks.csv, panel fig3b_most_depicted) if present, else the candidates
    (BabyView: crowd-valid depicted crops, best crowd score first; VEDB: random draws). Returns [(path, format)]."""
    if not PICKS_DIR.exists():                              # reproducibility capsule: no BabyView crops, gray tiles
        t = pd.read_csv(M.HERE / "capsule" / "fig2b_tiles.csv").query("category == @cat and dataset == @ds").head(n)
        return [(None, x) for x in t.format]
    C_ = pd.read_csv(PICKS_DIR / "candidates.csv")
    C_ = C_[(C_.panel == "fig3b_most_depicted") & (C_.category == cat) & (C_.dataset == ds)].drop_duplicates("file")
    fm = {"photo": "picture", "drawing": "picture"}
    if (PICKS_DIR / "picks.csv").exists():
        P_ = pd.read_csv(PICKS_DIR / "picks.csv")
        f = P_[(P_.panel == "fig3b_most_depicted") & (P_.category == cat) & (P_.dataset == ds)].file.tolist()
        if len(f) >= n:
            C_ = C_.set_index("file").loc[f].reset_index()
    # overrides: VEDB clear true positives chosen by eye (2026-11-23); BabyView sharper crops for blurry ones (2026-11-24)
    ov = PICKS_DIR / f"fig2b_{ds}_picks.csv"
    if ov.exists():
        o = pd.read_csv(ov); o = o[o.category == cat].head(n)
        if len(o) >= n:
            return [(PICKS_DIR / f, fm.get(x, x)) for f, x in zip(o.file, o.fmt)]
    if ds == "bv" and "crowd_score" in C_:
        C_ = C_.sort_values("crowd_score", ascending=False, kind="stable")
    return [(PICKS_DIR / r.file, fm.get(r.qwen_format, r.qwen_format)) for r in C_.head(n).itertuples()]


def montage_img(path):
    from PIL import Image
    if path is None:                                        # capsule placeholder (see montage_tiles)
        return np.full((160, 160, 3), 150, dtype=np.uint8)
    im = Image.open(path).convert("RGB"); r = min(im.size)
    im = im.crop(((im.width - r) // 2, (im.height - r) // 2, (im.width + r) // 2, (im.height + r) // 2))
    if MASK:
        im = Image.new("RGB", im.size, (150, 150, 150))
    return np.asarray(im.resize((160, 160)))


def figS_bv_vs_vedb():
    """SI: BabyView vs VEDB frame prevalence (log-log; was Fig. 2B). Points colored by domain (the scheme's colors);
    labels placed so that they cover neither another label nor any point, with a thin leader line when moved away."""
    from matplotlib.ticker import FuncFormatter
    P = pd.read_csv(RES / f"main_set{_T}" / "prevalence.csv", index_col=0)
    s = P[(P.bv_all > 0) & (P.vedb_all > 0)]
    rho = spearmanr(s.bv_all, s.vedb_all).statistic
    FS.dump("figS_bv_vs_vedb", s[["bv_all", "vedb_all", "domain"]].reset_index())
    import matplotlib.patheffects as pe
    fig = plt.figure(figsize=(7.0, 6.6)); ax = fig.add_axes([0.10, 0.08, 0.86, 0.80])
    X, Y = s.vedb_all * 100, s.bv_all * 100
    col = [DC[dom(c)] for c in s.index]
    ax.scatter(X, Y, s=34, c=col, lw=0.5, edgecolors="white", zorder=3)
    lim = [min(X.min(), Y.min()) * 0.6, max(X.max(), Y.max()) * 1.6]
    ax.plot(lim, lim, color="0.6", lw=0.8, ls="--", zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    fmt = FuncFormatter(lambda v, _: f"{v:g}"); ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("% of frames with a detection, adults (VEDB)"); ax.set_ylabel("% of frames with a detection, children (BabyView)")
    fig.text(0.10, 0.985, f"Children vs adults (Spearman ρ = {rho:.2f})", fontsize=9, fontweight="bold", va="top")   # at the axes' left edge
    ax.text(0.03, 0.97, "seen more often by children", transform=ax.transAxes, va="top", fontsize=8.5, color=C["bv"])
    ax.text(0.97, 0.03, "seen more often by adults", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=C["vedb"])
    r = np.log2(s.bv_all / s.vedb_all)
    lab = list(dict.fromkeys(list(r.nlargest(8).index) + list(r.nsmallest(8).index) + list(s.bv_all.nlargest(5).index)))
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[X.values, Y.values]); rad = np.sqrt(34) / 2 * fig.dpi / 72 + 1.5
    from matplotlib.transforms import Bbox
    blocked = [Bbox([[x - rad, y - rad], [x + rad, y + rad]]) for x, y in pts]
    for t_ in ax.texts:
        blocked.append(t_.get_window_extent(rend))
    ang = np.deg2rad([0, 180, 45, 135, 315, 225, 90, 270, 20, 160, 340, 200, 65, 115, 295, 245])
    for c in sorted(lab, key=lambda c: -abs(r[c])):
        x0, y0 = X[c], Y[c]; done = False
        for dist in (4, 7, 11, 16, 22, 30):
            for a_ in ang:
                dx, dy = dist * np.cos(a_), dist * np.sin(a_)
                ha = "left" if dx > 1 else "right" if dx < -1 else "center"; va = "bottom" if dy > 1 else "top" if dy < -1 else "center"
                kw = dict(xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color=INK, ha=ha, va=va, zorder=5,
                          path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
                t = ax.annotate(c, (x0, y0), **kw)                    # test the text alone (a leader line would count)
                bb = t.get_window_extent(rend).expanded(1.04, 1.12)
                dxs = np.maximum(np.maximum(bb.x0 - pts[:, 0], pts[:, 0] - bb.x1), 0)
                dys = np.maximum(np.maximum(bb.y0 - pts[:, 1], pts[:, 1] - bb.y1), 0)
                dd = np.hypot(dxs, dys); own = dd[list(s.index).index(c)]
                nearest_ok = own <= np.delete(dd, list(s.index).index(c)).min() - 2      # its own dot is the closest
                if (ax.bbox.contains(bb.x0, bb.y0) and ax.bbox.contains(bb.x1, bb.y1) and nearest_ok
                        and not any(bb.overlaps(q) for q in blocked)):
                    blocked.append(bb); done = True
                    if dist >= 11 or (dist >= 7 and abs(dy) > 1):   # moved away (or diagonally): add a leader line
                        t.remove()
                        ax.annotate(c, (x0, y0), arrowprops=dict(arrowstyle="-", lw=0.6, color="0.45", shrinkA=0.5, shrinkB=3.5), **kw)
                    break
                t.remove()
            if done:
                break
    doms = [x for x in FS.DOMAIN_ORDER if x in set(dom(c) for c in s.index)]
    if "other" in set(dom(c) for c in s.index) and "other" not in doms:
        doms.append("other")
    hs = [plt.Line2D([], [], marker="o", ls="", ms=5, color=DC[x]) for x in doms]
    fig.legend(hs, [DL.get(x, x) for x in doms], loc="lower left", bbox_to_anchor=(0.10, 0.895), ncol=5, frameon=False,
               fontsize=7.5, handletextpad=0.25, columnspacing=1.0, handlelength=0.7, borderpad=0, borderaxespad=0)
    save(fig, "figS_bv_vs_vedb")


def _domain_legend(ax, doms):
    """Domain color key for the top-categories panel (bar color = domain)."""
    hs = [plt.Rectangle((0, 0), 1, 1, color=DC[x]) for x in doms]
    ax.legend(hs, [DL.get(x, x) for x in doms], loc="upper right", ncol=min(5, len(doms)), frameon=False, fontsize=6.5,
              handlelength=1.0, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.2)


DOMAIN_GAP = 0.055     # gap between domain panels (figure fraction, ~0.39 in): room for the next panel's y tick labels


def _domain_panels(fig, p, d, doms, L, ncol, y, XL, XR):
    """One panel per domain (its 10 most frequent categories; n, alpha), outer panels flush with XL and XR, the gaps wide
    enough that a panel's y tick labels clear the panel to its left (FS.text_overlaps checks it on save)."""
    rows = []; gap = DOMAIN_GAP; pw = (XR - XL - (ncol - 1) * gap) / ncol
    for k, x in enumerate(doms):
        r_, c_ = divmod(k, ncol)
        a = fig.add_axes([XL + c_ * (pw + gap), y(2.25 + 1.62 * r_ + 1.05), pw, 0.78 / fig.get_size_inches()[1]])
        qd = p[[dd == x for dd in d]]; n = len(qd); qd = qd.head(10)
        rows += [dict(domain=x, category=c, pct_frames=v, rank_in_domain=j + 1, n_domain=n) for j, (c, v) in enumerate(qd.items())]
        a.bar(np.arange(len(qd)), qd.values, width=0.8, color=DC[x], lw=0)
        a.set_xticks(np.arange(len(qd)), qd.index, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
        a.tick_params(axis="x", length=0, pad=1.5); a.set_xlim(-0.6, 9.6)
        al = f"\nα = {L.alpha[x]:.2f}" if x in L.index else ""
        a.set_title(DL.get(x, x), loc="left", fontsize=7.5, fontweight="bold", color=DC.get(x, INK), pad=2)
        a.text(0.98, 0.97, f"n = {n}{al}", transform=a.transAxes, ha="right", va="top", fontsize=6.5, color=MUTED)
        a.yaxis.set_major_locator(plt.MaxNLocator(3)); a.tick_params(axis="y", labelsize=6.5)
        a.spines[["top", "right"]].set_visible(False)
    return rows


def fig2_long_tail_only(P, p, d, top, ds):
    """Fig. 2A layout for another dataset (SI): top `top` categories named, then one panel per domain."""
    L = pd.read_csv(RES / f"main_set{_T}" / "long_tail_powerlaw.csv")
    L = L[(L.dataset == ds) & (L.formats == "all")].set_index("domain")
    doms = [x for x in FS.DOMAIN_ORDER if x in set(d)] + (["other"] if "other" in set(d) and "other" not in FS.DOMAIN_ORDER else [])
    ncol = 4 if len(doms) <= 8 else 5; nrow = -(-len(doms) // ncol)
    H = 2.25 + 1.62 * nrow; y = lambda inch: 1 - inch / H          # noqa: E731
    fig = plt.figure(figsize=(7.0, H))
    ax = fig.add_axes([0.075, y(1.62), 0.915, 1.38 / H])
    q = p.head(top)
    ax.bar(np.arange(len(q)), q.values, width=0.78, color=[DC[x] for x in d[:top]], lw=0)
    ax.set_xticks(np.arange(len(q)), q.index, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    ax.tick_params(axis="x", length=0, pad=1.5); ax.set_xlim(-0.7, len(q) - 0.3)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.008, y((2.25 + 1.62 * nrow) / 2), "% of frames with a detection", rotation=90, ha="left", va="center", fontsize=8.5)
    ax.set_title(f"{DSN[ds]} (adults): top {top} of {len(p)} categories; below: by domain", loc="left")
    _domain_legend(ax, doms)
    rows = _domain_panels(fig, p, d, doms, L, ncol, y, 0.075, 0.99)
    FS.dump(f"figS_long_tail_{ds}", pd.DataFrame(rows))
    save(fig, f"figS_long_tail_{ds}")


def fig3a_depicted():
    import unit_shares as US
    dmap = pd.read_csv(M.PRIV / f"open_renamed{_T}" / "categories.csv", index_col=0).domain.to_dict()
    u = US.per_unit(dmap, exclude_intrinsic=True)
    th = pd.read_csv(RES / f"crossdataset_renamed{_T}_core" / "format_depicted_by_domain.csv", index_col=0)
    doms = [x for x in FS.DOMAIN_ORDER if x in set(u.domain) and x in th.index and (u[(u.dataset == "bv")].domain == x).sum() >= 5]
    g = u.groupby(["dataset", "domain"]).depicted.agg(["mean", "sem", "count"]).reset_index()
    g = g[g.domain.isin(doms)]
    order = g[g.dataset == "bv"].sort_values("mean").domain.tolist()
    FS.dump("main_fig3a_depicted", g.merge(th[["things"]].rename(columns={"things": "things_pooled"}), left_on="domain", right_index=True))
    fig, ax = plt.subplots(figsize=(3.4, 2.7)); fig.subplots_adjust(left=0.30, right=0.97, bottom=0.22, top=0.9)
    y = np.arange(len(order))
    for k, (ds, off) in enumerate((("bv", .18), ("vedb", 0), ("things", -.18))):
        if ds == "things":
            x = th.reindex(order).things.values * 100; ax.scatter(x, y + off, s=18, marker="s", color=C["things"], label="THINGS", zorder=3)
        else:
            t = g[g.dataset == ds].set_index("domain").reindex(order)
            ax.errorbar(t["mean"] * 100, y + off, xerr=t["sem"] * 100, fmt="o", ms=4.5, color=C[ds], capsize=0, lw=1,
                        label="BabyView (children)" if ds == "bv" else "VEDB (adults)", zorder=3)
    ax.set_yticks(y, [DL.get(x, x) for x in order])
    for tk, x in zip(ax.get_yticklabels(), order):
        tk.set_color(DC[x])
    ax.set_xlim(0, 100); ax.set_xlabel("% of the domain's objects depicted\n(toys, pictures, screens)")
    ax.legend(frameon=False, loc="lower right", fontsize=7, handletextpad=0.3)
    ax.set_title("Depicted objects", loc="left")
    save(fig, "main_fig3a_depicted")


def fig5a_rdms(with_real=False):
    """Fig. 4 (one panel since 2026-11-24): the five RDMs in the same category order (domains: thin white lines and a
    bold box in the domain's color around each within-domain block). Larger
    than before, all the same size, and every domain named (as in the original submission's figure): BabyView, VEDB and
    LVIS on top, THINGS and ImageNet below; a strip in each domain's color along each matrix's left and top edges; names at the
    outer edges of each row; color = percentile of the dataset's own distances, with a color bar."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    T = Q.tables()
    z = np.load(M.HERE / f"out/crossdataset_renamed{_T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    order = Q._rdm_order(T); n = len(order); iu = np.triu_indices(n, 1)
    R = {k: Q.rdm(T[k], order) for k in ("bv", "vedb", "lvis", "things", "imagenet")}
    ks = ["bv", "vedb", "lvis", "things", "imagenet"]
    CC, NM = dict(C), dict(DSN)
    if with_real:                                   # mock (2026-11-25): add BabyView, real only (structure_150.py means)
        import data_driven_clusters as DD
        import domainwise_versions as DV
        Mv = DV.versions(*DV.pooled("open_renamed", DD.CATS)[:4])
        R["bv_real"] = Q.rdm(pd.DataFrame(Mv["bv_real"], index=DD.CATS), order)
        ks = ["bv", "bv_real", "vedb", "lvis", "things", "imagenet"]
        CC["bv_real"] = "#8DB3E2"; NM.update(bv="BabyView, all formats", bv_real="BabyView, real only")
    nk = len(ks)
    doms = [Q.DDOM[c] for c in order]
    starts = [0] + [i for i in range(1, n) if doms[i] != doms[i - 1]]; ends = starts[1:] + [n]
    uds = [doms[a_] for a_ in starts]
    strip = ListedColormap([DC.get(d_, "#BBBBBB") for d_ in uds])
    sid = np.repeat(np.arange(len(uds)), np.diff(starts + [n]))
    CB = 0.42                                                                  # color bar column right of LVIS (inches)
    HA = 0.30 + 2 * ((7.0 - 0.74 - 0.05 - 0.28 - CB) / 3) + 0.36 + 0.04       # panel A height (inches)
    PH, LEG = 1.30, 0.42                                                       # panel B: row height, header
    LAB, ST = 0.74, 0.07                                               # label column, strip width (inches)
    g_ = 0.14; sz = (7.0 - LAB - 0.05 - 2 * g_ - CB) / 3                # all five the same size: 3 + 2 grid
    TOP, GAPR = 0.30, 0.36
    if with_real:                                   # 3 x 2 RDMs, then color bar, then the 6 x 6 heatmap at full height
        HM, HL = 1.30, 0.80                         # heatmap side, its label margin (inches)
        sz = (7.0 - LAB - 0.05 - 2 * g_ - 0.50 - HL - HM) / 3; TOP, GAPR = 0.44, 0.50
        HA = TOP + 2 * sz + GAPR + 0.10
    W, H = 7.0, HA + LEG + 2 * PH + 0.05
    fig = plt.figure(figsize=(W, H)); fx = lambda x: x / W; fy = lambda yy: 1 - yy / H         # noqa: E731 (inches)

    def panel(k, x0, y0, s, left_names=False, right_names=False):
        ax = fig.add_axes([fx(x0), fy(y0 + s), fx(s), s / H])
        ax.imshow(Q._pct(R[k]), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        for a_ in starts[1:]:
            ax.axhline(a_ - .5, color="white", lw=0.35); ax.axvline(a_ - .5, color="white", lw=0.35)
        for a_, b_, d_ in zip(starts, ends, uds):                      # bold box in the domain's color on the diagonal
            if d_ != "other":
                ax.add_patch(plt.Rectangle((a_ - .5, a_ - .5), b_ - a_, b_ - a_, fill=False, ec=DC.get(d_, MUTED),
                                           lw=1.7, joinstyle="miter"))
        ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
        sl = fig.add_axes([fx(x0 - ST - 0.02), fy(y0 + s), fx(ST), s / H]); sl.imshow(sid[:, None], cmap=strip, aspect="auto",
                                                                                   vmin=-.5, vmax=len(uds) - .5, interpolation="nearest")
        stp = fig.add_axes([fx(x0), fy(y0 - 0.02), fx(s), ST / H]); stp.imshow(sid[None, :], cmap=strip, aspect="auto",
                                                                               vmin=-.5, vmax=len(uds) - .5, interpolation="nearest")
        for a_ in (sl, stp):
            a_.set_xticks([]); a_.set_yticks([]); [sp.set_visible(False) for sp in a_.spines.values()]
        rho = f"{spearmanr(R[k][iu], R['bv'][iu]).statistic:.2f}".lstrip("0")
        if with_real:                                                   # two title lines (narrower matrices)
            sub = "children" if k == "bv" else f"ρ with all formats = {rho}" if k == "bv_real" else f"ρ with BabyView = {rho}"
            fig.text(fx(x0), fy(y0 - 0.25), NM[k], ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=CC[k])
            fig.text(fx(x0), fy(y0 - 0.12), sub, ha="left", va="bottom", fontsize=6.8, color=MUTED)
        else:
            sub = "children" if k == "bv" else f"ρ with BabyView = {rho}"
            fig.text(fx(x0), fy(y0 - 0.10), DSN[k], ha="left", va="bottom", fontsize=9.5,
                     fontweight="bold", color=C[k])
            fig.text(fx(x0 + s), fy(y0 - 0.10), sub, ha="right", va="bottom", fontsize=7.5, color=MUTED)   # one title line
        for a_, b_, d_ in zip(starts, ends, uds):                      # every domain named at the row's outer edges
            yy = y0 + s * ((a_ + b_) / 2) / n
            nm = DL.get(d_, d_).replace("electronic device", "electronic\ndevice")
            if left_names:
                fig.text(fx(x0 - ST - 0.07), fy(yy), nm.replace("electronic\ndevice", "electronics") if with_real else nm, ha="right",
                         va="center", fontsize=5.8 if with_real else 7,
                         color=DC.get(d_, MUTED), fontweight="bold")
            if right_names:
                fig.text(fx(x0 + s + 0.06), fy(yy), nm, ha="left", va="center", fontsize=7.5 if s > 2.5 else 6.5,
                         color=DC.get(d_, MUTED), fontweight="bold")

    ys = (TOP, TOP + sz + GAPR)
    for i, k in enumerate(ks):
        r_, c_ = divmod(i, 3)
        panel(k, LAB + c_ * (sz + g_), ys[r_], sz, left_names=(c_ == 0))
    # free sixth slot: agreement between the five RDMs (lower triangle, Spearman rho), then the RDM color bar
    xc = LAB + 2 * (sz + g_); y6 = ys[1]
    A = np.full((nk, nk), np.nan)                                              # full matrix, diagonal left blank
    for i in range(nk):
        for j in range(nk):
            if i != j:
                A[i, j] = spearmanr(R[ks[i]][iu], R[ks[j]][iu]).statistic
    if not with_real:
        FS.dump("main_fig4_rdm_agreement", pd.DataFrame(A, index=ks, columns=ks).reset_index())
        cell = min((sz - 0.52) / 5, (sz - 0.40) / 5); hx = xc + sz - 5 * cell; hy = y6   # aligned with LVIS, top with the RDMs
    else:
        cell = HM / nk; hx = W - 0.05 - HM; hy = ys[0]; xc = hx - HL; y6 = ys[0]
    if with_real:                                     # lower triangle only (symmetric): drop the empty top row, right column
        rk, ck = ks[1:], ks[:-1]; Ah = A[1:, :-1].copy(); Ah[np.triu_indices(nk - 1, 1)] = np.nan
        cell = HM / (nk - 1)
    else:
        rk, ck, Ah = ks, ks, A
    nr = len(rk)
    ah = fig.add_axes([fx(hx), fy(hy + nr * cell), fx(nr * cell), nr * cell / H])
    gm = ListedColormap(plt.get_cmap("Greys")(np.linspace(0.12, 0.85, 256)))
    ah.imshow(np.ma.masked_invalid(Ah), cmap=gm, vmin=0, vmax=1, interpolation="nearest")
    for i in range(nr):
        for j in range(nr):
            if np.isfinite(Ah[i, j]):
                ah.text(j, i, f"{Ah[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7 if with_real else 6.3,
                        color="white" if Ah[i, j] > .55 else INK)
    hl = {**DSN, "bv": "BabyView all" if with_real else "BabyView", "bv_real": "BabyView real"}
    for a_ in range(1, nr):
        ah.axhline(a_ - .5, color="white", lw=0.8); ah.axvline(a_ - .5, color="white", lw=0.8)
    ah.set_yticks(range(nr), [hl[k] for k in rk], fontsize=6.5)
    ah.set_xticks(range(nr), [hl[k] for k in ck], fontsize=6.5, rotation=40, ha="right", rotation_mode="anchor")
    ah.tick_params(length=0, pad=2); [sp.set_visible(False) for sp in ah.spines.values()]
    for t_, k_ in list(zip(ah.get_yticklabels(), rk)) + list(zip(ah.get_xticklabels(), ck)):   # dataset colors
        t_.set_color(CC[k_]); t_.set_fontweight("bold")
    if with_real:
        fig.text(fx(hx + HM), fy(y6 - 0.10), "RDM agreement (Spearman ρ)", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    else:
        fig.text(fx(xc + sz), fy(y6 - 0.10), "RDM agreement (Spearman ρ)", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    cbx = LAB + 3 * sz + 2 * g_ + 0.08 if with_real else xc + sz + 0.08
    cb_ax = fig.add_axes([fx(cbx), fy(ys[0] + sz), fx(0.07), sz / H])   # vertical, right of the top-right RDM, full RDM height
    cb = fig.colorbar(ScalarMappable(Normalize(0, 100), "viridis"), cax=cb_ax, orientation="vertical")
    cb.set_ticks([0, 50, 100]); cb.ax.tick_params(labelsize=6.5, length=2, pad=1); cb.outline.set_visible(False)
    cb.ax.invert_yaxis()                                                         # dark (similar) at top, as in the matrices' blocks
    cb.set_label("distance percentile (dark = similar)", fontsize=6.5, color=MUTED, labelpad=2)
    fig.text(fx(0.02), fy(0.06), "A", fontsize=12, fontweight="bold", va="top")

    # B: each domain's clustering in each dataset (structure_150.py), one shared scale
    S = pd.read_csv(M.HERE / "results/structure_150/strength.csv"); S = S[S.grouping == "THINGS-27 domains"]
    Dif = pd.read_csv(M.HERE / "results/structure_150/differences.csv"); Dif = Dif[Dif.grouping == "THINGS-27 domains"]
    sets = ["bv_all", "bv_real", "vedb", "lvis", "things", "imagenet"]
    nm = {"bv_all": "BabyView, all formats", "bv_real": "BabyView, real only", **{k: DSN[k] for k in ("vedb", "lvis", "things", "imagenet")}}
    col = {"bv_all": C["bv"], "bv_real": "#8DB3E2", **{k: C[k] for k in ("vedb", "lvis", "things", "imagenet")}}
    rows = ["ALL"] + [d_ for d_ in uds if d_ != "other"]
    FS.dump("main_fig4b_domain_clustering", S[S.group.isin(rows)])
    y0 = HA; fig.text(fx(0.02), fy(y0 + 0.06), "B", fontsize=12, fontweight="bold", va="top")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in sets], [nm[k] for k in sets], loc="upper left",
               bbox_to_anchor=(fx(LAB - 0.10), fy(y0 + 0.06)), ncol=6, frameon=False, fontsize=7, handlelength=1.0,
               handletextpad=0.4, columnspacing=1.3, borderaxespad=0)
    fig.text(fx(W - 0.05), fy(y0 + 0.40), "* differs from BabyView, all formats; † from BabyView, real only (BH q < .05)",
             ha="right", va="bottom", fontsize=6.5, color=MUTED)
    x0b = LAB - ST - 0.02; gb = 0.17; pw = (W - 0.05 - x0b - 4 * gb) / 5; ph = PH - 0.40
    ymax = 3.9
    for i, r in enumerate(rows):
        rr, cc = divmod(i, 5)
        top_ = y0 + LEG + rr * PH + 0.20
        ax = fig.add_axes([fx(x0b + cc * (pw + gb)), fy(top_ + ph), fx(pw), ph / H])
        e = S[S.group == r].set_index("dataset").loc[sets]
        ax.bar(range(6), e.delta_sd, yerr=e.se, color=[col[k] for k in sets], width=0.78,
               error_kw=dict(lw=0.7, capsize=0, ecolor=INK))
        for j, k in enumerate(sets[2:], start=2):
            mk = ""
            for v, m in (("bv_all", "*"), ("bv_real", "†")):
                q = Dif[(Dif.version == v) & (Dif.vs == k) & (Dif.group == r)].q
                mk += m if len(q) and q.iloc[0] < .05 else ""
            if mk:
                ax.text(j, e.delta_sd[k] + e.se[k] + 0.05, mk, ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_ylim(0, ymax); ax.set_yticks([0, 1, 2, 3]); ax.set_xlim(-0.6, 5.6); ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=6.5, length=2, pad=1)
        if cc:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("clustering (Δ/SD)", fontsize=7, labelpad=2)
        ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
        t_ = "all domains" if r == "ALL" else DL.get(r, r)
        ax.set_title(f"{t_} ({int(e.n.iloc[0])})", fontsize=7.5, loc="left", pad=2, fontweight="bold",
                     color=INK if r == "ALL" else DC.get(r, MUTED))
    if with_real:                                                                # mock only: not a manuscript figure
        for ext in ("pdf", "png"):
            fig.savefig(M.HERE / f"results/structure_150/mock_fig4_with_real.{ext}", dpi=300)
        plt.close(fig); print("wrote mock_fig4_with_real")
    else:                                   # superseded 2026-11-30 by fig4_structure.py (writes main_fig4_structure)
        save(fig, "main_fig4_structure_v2_old")


def fig5b_clustering():
    X = RES / f"crossdataset_renamed{_T}_core"
    cs = pd.read_csv(X / "cluster_strength_core.csv"); cs = cs[cs.model == "dinov3"].set_index("dataset")
    df = pd.read_csv(X / "cluster_strength_differences_core.csv")
    df = df[(df.model == "dinov3") & (df.measure == "delta_sd")].set_index("pair")
    keys = ["bv", "vedb", "lvis", "things", "imagenet"]
    FS.dump("main_fig5b_clustering", cs.loc[keys, ["n", "delta_sd", "delta_sd_se"]].reset_index())
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); fig.subplots_adjust(left=0.19, right=0.97, bottom=0.14, top=0.9)
    x = np.array([0, 1.15, 2.15, 3.15, 4.15]); v = cs.loc[keys, "delta_sd"].values; se = cs.loc[keys, "delta_sd_se"].values
    ax.axhline(v[0], color=C["bv"], lw=0.8, ls="--", alpha=.6)
    for xi, k, vi, si in zip(x, keys, v, se):
        ax.errorbar(xi, vi, yerr=si, fmt="o", ms=6 if k == "bv" else 5, color=C[k], capsize=2.5, lw=1.2, zorder=3)
    top = (v + se).max(); lo = (v - se).min(); rg = top - lo
    for xi, k in zip(x[1:], keys[1:]):
        r = df.loc[f"bv - {k}"]; st = FS.stars(r.q_bh, "n.s.")
        ax.text(xi, top + rg * .12, f"{r['diff']:+.2f}\n{st}", ha="center", va="bottom", fontsize=7.5,
                color=INK if st != "n.s." else MUTED)
    ax.text(x[0], top + rg * .12, "BabyView\nminus", ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(x, [DSN[k] for k in keys], fontsize=7.5); ax.set_xlim(-.5, 4.6)
    ax.set_ylim(max(0, lo - rg * .25), top + rg * .55); ax.set_ylabel("domain clustering (Δ/SD)")
    ax.set_title("Grouping by domain", loc="left")
    save(fig, "main_fig5b_clustering")


def fig6_children(k=6):
    z = np.load(M.PRIV / f"open_renamed{_T}/sums_dinov3.npz", allow_pickle=True)
    subj, cats = list(z["subjects"]), list(z["categories"]); S, N = z["sum_all"], z["n_all"]
    st = pd.read_csv(RES / f"open_renamed{_T}" / "top_children_rdm_stats.csv").sort_values("frames", ascending=False)
    T = Q.tables(); order = [c for c in Q._rdm_order(T) if c in MAIN]
    doms = [Q.DDOM[c] for c in order]; starts = [i for i in range(1, len(order)) if doms[i] != doms[i - 1]]
    fig, axs = plt.subplots(1, k, figsize=(7.0, 1.55)); fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.07)
    cm = plt.get_cmap("viridis").copy(); cm.set_bad("#d9d9d9")
    for j, (ax, s) in enumerate(zip(axs, st.subject.head(k)), 1):
        i = subj.index(s); have = [c for c in order if N[i, cats.index(c)] >= 5]
        X = pd.DataFrame(S[i, [cats.index(c) for c in have]] / N[i, [cats.index(c) for c in have], None], index=have)
        D = Q.rdm(X, have); F = np.full((len(order), len(order)), np.nan); ix = [order.index(c) for c in have]
        F[np.ix_(ix, ix)] = D; iu = np.triu_indices(len(F), 1); v = np.sort(F[iu][~np.isnan(F[iu])])
        Pm = np.where(np.isnan(F), np.nan, np.searchsorted(v, np.nan_to_num(F)) / len(v)); np.fill_diagonal(Pm, 0)
        ax.imshow(np.ma.masked_invalid(Pm), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        for a in starts:
            ax.axhline(a - .5, color="white", lw=0.4); ax.axvline(a - .5, color="white", lw=0.4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"child {j}", fontsize=8.5, pad=3)
    save(fig, "main_fig6_children")


def fig3b_similarity_categories(rows=((("animal", "food", "clothing", "furniture")), ("home decor", "container", "tool"),
                                      ("electronic device", "vehicle", "other"))):
    """Each main-set category's similarity to BabyView in each other dataset (cosine between z-scored DINOv3 category
    means; results/main_set*/similarity_categorywise.csv, as the Part 2 numbers). One panel per domain; within a panel,
    categories ordered by their mean similarity over the four datasets. Same category spacing in every row."""
    c = pd.read_csv(Q.Q / f"results/main_set{_T}/similarity_categorywise.csv")
    c = c[c.category.isin(MAIN)]
    c["domain"] = c.category.map(dom)
    order = c.groupby("category").cosine.mean()
    others = ["vedb", "lvis", "things", "imagenet"]
    mk = {"vedb": "o", "lvis": "s", "things": "^", "imagenet": "D"}
    FS.dump("fig3b_similarity_categories", c.assign(mean_over_datasets=c.category.map(order)))
    n = {d: c[c.domain == d].category.nunique() for d in c.domain.unique()}
    assert sum(n[d] for r in rows for d in r) == len(MAIN), "every domain in one row"
    width = max(sum(n[d] for d in r) for r in rows) + 2.2 * max(len(r) for r in rows)
    fig = plt.figure(figsize=(7.0, 7.1))
    outer = fig.add_gridspec(len(rows), 1, hspace=1.0, left=0.075, right=0.995, top=0.925, bottom=0.12)
    first = None
    for ri, r in enumerate(rows):
        used = sum(n[d] for d in r) + 2.2 * len(r)
        g = outer[ri].subgridspec(1, len(r) + 1, width_ratios=[n[d] + 1.2 for d in r] + [max(width - used, 1e-3)], wspace=0.0)
        for j, d in enumerate(r):
            ax = fig.add_subplot(g[0, j], sharey=first); first = first or ax
            cats = order[order.index.isin(c[c.domain == d].category)].sort_values(ascending=False).index.tolist()
            x = np.arange(len(cats))
            w = c[c.domain == d].pivot(index="category", columns="other", values="cosine").reindex(cats)
            ax.vlines(x, w[others].min(axis=1), w[others].max(axis=1), color="#d0d0d0", lw=0.6, zorder=1)
            for o in others:
                ax.scatter(x, w[o], marker=mk[o], s=9 if o != "imagenet" else 7, color=C[o], lw=0, zorder=3,
                           label=f"BabyView vs {DSN[o]}" if (ri, j) == (0, 0) else None)
            ax.set_xticks(x, cats, rotation=90, fontsize=7)
            ax.set_xlim(-0.7, len(cats) - 0.3)
            ax.set_title(f"{DL[d]} ({len(cats)})", loc="left", fontsize=8, color=INK, pad=2)
            ax.plot([0, 1], [1.0, 1.0], transform=ax.transAxes, clip_on=False, color=DC[d], lw=2.2, solid_capstyle="butt")
            ax.tick_params(axis="x", length=0, pad=1.5)
            ax.grid(axis="y", color="#ececec", lw=0.5, zorder=0)
            if j:
                ax.tick_params(axis="y", labelleft=False, length=0); ax.spines["left"].set_visible(False)
            else:
                ax.set_ylabel("similarity to BabyView\n(cosine)", fontsize=8)
    first.set_ylim(-0.08, 1.0); first.set_yticks([0, .25, .5, .75, 1.0], ["0", ".25", ".50", ".75", "1"])
    fig.legend(loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=4, frameon=False, fontsize=7.5, handletextpad=0.2,
               columnspacing=1.4, markerscale=1.6)
    save(fig, "main_fig3b_similarity_categories")


def fig3b_similarity_categories_h(cols=(("animal", "food", "clothing", "furniture", "home decor", "vehicle"),
                                        ("container", "tool", "electronic device", "other"))):
    """Horizontal version of fig3b_similarity_categories (easier to read): one row per category with its name level,
    x = similarity to BabyView; domains stacked in two page columns; within a domain, categories ordered by their mean
    similarity over the four datasets (most similar on top). Same data and table as fig3b_similarity_categories."""
    c = pd.read_csv(Q.Q / f"results/main_set{_T}/similarity_categorywise.csv")
    c = c[c.category.isin(MAIN)]; c["domain"] = c.category.map(dom)
    order = c.groupby("category").cosine.mean()
    others = ["vedb", "lvis", "things", "imagenet"]
    sty = {"vedb": dict(marker="o", s=16, color=C["vedb"], lw=0),
           "lvis": dict(marker="s", s=13, color=C["lvis"], lw=0),
           "things": dict(marker="^", s=17, color=C["things"], lw=0),
           "imagenet": dict(marker="D", s=11, facecolor="white", edgecolor=C["imagenet"], lw=0.8)}
    n = {d: c[c.domain == d].category.nunique() for d in c.domain.unique()}
    assert sum(n[d] for col in cols for d in col) == len(MAIN), "every domain in one column"
    HEAD = 2.2                                                   # rows of space for each domain's title
    tall = max(sum(n[d] + HEAD for d in col) for col in cols)
    fig = plt.figure(figsize=(7.0, 9.2))
    outer = fig.add_gridspec(1, len(cols), wspace=0.42, left=0.13, right=0.985, top=0.955, bottom=0.045)
    first = None
    for ci, col in enumerate(cols):
        used = sum(n[d] + HEAD for d in col)
        g = outer[ci].subgridspec(len(col) + 1, 1, height_ratios=[n[d] + HEAD for d in col] + [max(tall - used, 1e-3)], hspace=0)
        for j, d in enumerate(col):
            ax = fig.add_subplot(g[j, 0], sharex=first); first = first or ax
            cats = order[order.index.isin(c[c.domain == d].category)].sort_values(ascending=False).index.tolist()
            y = np.arange(len(cats))
            w = c[c.domain == d].pivot(index="category", columns="other", values="cosine").reindex(cats)
            ax.hlines(y, w[others].min(axis=1), w[others].max(axis=1), color="#d4d4d4", lw=0.7, zorder=1)
            for o in others:
                ax.scatter(w[o], y, zorder=3, label=f"BabyView vs {DSN[o]}" if (ci, j) == (0, 0) else None, **sty[o])
            ax.set_yticks(y, cats, fontsize=7); ax.set_ylim(len(cats) - 0.4, -HEAD + 0.25)
            ax.tick_params(axis="y", length=0, pad=2)
            for s in ("left", "top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="x", color="#e6e6e6", lw=0.5, zorder=0)
            ax.text(-0.02, -HEAD + 0.55, f"{DL[d]} ({len(cats)})", transform=ax.get_yaxis_transform(), ha="right", va="top",
                    fontsize=8, fontweight="bold", color=INK)
            ax.plot([0.0, 1.0], [-0.95, -0.95], transform=ax.get_yaxis_transform(), clip_on=False, color=DC[d], lw=1.8,
                    solid_capstyle="butt")
            last = j == len(col) - 1
            ax.spines["bottom"].set_visible(last)
            ax.tick_params(axis="x", labelbottom=last, length=2.5 if last else 0)
            if last:
                ax.set_xlabel("similarity to BabyView (cosine)", fontsize=8)
    first.set_xlim(-0.06, 1.0); first.set_xticks([0, .25, .5, .75, 1.0], ["0", ".25", ".50", ".75", "1"])
    fig.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=4, frameon=False, fontsize=7.5, handletextpad=0.15,
               columnspacing=1.3, markerscale=1.5)
    save(fig, "main_fig3b_similarity_categories_h")


def fig3b_similarity_domains(n_boot=10_000):
    """Main-text summary of fig3b_similarity_categories: per domain (and all 150 categories), each comparison's median
    similarity to BabyView +- 1 SE (bootstrap over the domain's categories, n_boot draws; the text reports these medians
    with 95% CIs), every category as a faint dot behind. Same data as fig3b_similarity_categories.
    Domains ordered by their BabyView-THINGS median (lowest first; "other" last). Brackets: adjacent comparisons
    (VEDB-LVIS, LVIS-THINGS, THINGS-ImageNet) within each group, paired bootstrap over the group's categories of the
    difference in medians (n_boot draws, two-sided, p floor 2/n), BH over all brackets in the figure (one family)."""
    c = pd.read_csv(Q.Q / f"results/main_set{_T}/similarity_categorywise.csv")
    c = c[c.category.isin(MAIN)]; c["domain"] = c.category.map(dom)
    others = ["vedb", "lvis", "things", "imagenet"]
    mk = {"vedb": "o", "lvis": "s", "things": "^", "imagenet": "D"}
    med_t = c[c.other == "things"].groupby("domain").cosine.median()
    doms = sorted((d for d in set(c.domain) if d != "other"), key=lambda d: med_t[d]) + (["other"] if "other" in set(c.domain) else [])
    groups = [("all", c)] + [(d, c[c.domain == d]) for d in doms]
    pairs = [("vedb", "lvis"), ("lvis", "things"), ("things", "imagenet")]
    rng = np.random.default_rng(0); rows = []
    for g, s in groups:
        for o in others:
            v = s[s.other == o].cosine.to_numpy()
            b = np.median(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
            rows.append(dict(group=g, other=o, categories=len(v), median=np.median(v), se=b.std(ddof=1),
                             ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5)))
    S = pd.DataFrame(rows); FS.dump("fig3b_similarity_domains", S)
    FS.dump("palette", pd.DataFrame([dict(kind="domain", key=d, color=FS.DOMAIN_COLOR[d]) for d in FS.DOMAIN_ORDER] +
                                    [dict(kind="dataset", key=k, color=v) for k, v in FS.DS_COLOR.items()]))   # for R
    tests = []
    for g, s in groups:
        W = s.pivot(index="category", columns="other", values="cosine")
        ix = rng.integers(0, len(W), (n_boot, len(W)))
        for a, b in pairs:
            A, B = W[a].to_numpy(), W[b].to_numpy()
            d = np.median(A[ix], axis=1) - np.median(B[ix], axis=1)
            tests.append(dict(group=g, comparison=f"{a} - {b}", categories=len(W), diff=np.median(A) - np.median(B),
                              se=d.std(ddof=1), ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5),
                              p_boot=max(2 * min((d <= 0).mean(), (d >= 0).mean()), 2 / n_boot)))
    Tt = pd.DataFrame(tests); Tt["q_bh"] = FS.bh(Tt.p_boot); FS.dump("fig3b_similarity_domains_tests", Tt)
    fig, ax = plt.subplots(figsize=(7.0, 2.8)); fig.subplots_adjust(left=0.085, right=0.995, top=0.88, bottom=0.15)
    step, off = 1.0, {o: k for o, k in zip(others, np.linspace(-0.3, 0.3, 4))}
    xs = {g: i * step + (0.45 if i else 0) for i, (g, _) in enumerate(groups)}      # gap after "all"
    jit = np.random.default_rng(1)
    for g, s in groups:
        for o in others:
            x0 = xs[g] + off[o]; v = s[s.other == o].cosine.to_numpy()
            ax.scatter(x0 + jit.uniform(-0.05, 0.05, len(v)), v, s=3.5, color=C[o], alpha=0.28, lw=0, zorder=1)
            r = S[(S.group == g) & (S.other == o)].iloc[0]
            ax.errorbar(x0, r["median"], yerr=r.se, fmt="none", ecolor=C[o], elinewidth=1.1, capsize=0, zorder=3)
            face = "white" if o == "imagenet" else C[o]
            ax.scatter(x0, r["median"], marker=mk[o], s=26 if o != "imagenet" else 20, facecolor=face, edgecolor=C[o],
                       lw=0.9, zorder=4, label=f"BabyView vs {DSN[o]}" if g == "all" else None)
    for i, (g, s) in enumerate(groups[1:], 1):
        if i % 2 == 0:
            ax.axvspan(xs[g] - 0.47, xs[g] + 0.47, color="#f4f4f4", zorder=0, lw=0)
    ax.axvline((xs["all"] + xs[doms[0]]) / 2 + 0.05, color="#bdbdbd", lw=0.6, zorder=0)
    ax.set_xticks([xs[g] for g, _ in groups],
                  [f"all\n({s.category.nunique()})" if g == "all" else
                   (f"{DL[g]}".replace(" ", "\n") + f" ({s.category.nunique()})" if " " in DL[g] else f"{DL[g]}\n({s.category.nunique()})")
                   for g, s in groups],
                  fontsize=7)
    for tk, (g, _) in zip(ax.get_xticklabels(), groups):
        tk.set_fontweight("bold" if g == "all" else "normal")
    for g, _ in groups[1:]:
        ax.plot([xs[g] - 0.42, xs[g] + 0.42], [-0.1, -0.1], color=DC[g], lw=2.2, solid_capstyle="butt", clip_on=False, zorder=5)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.set_xlim(xs["all"] - 0.5, xs[doms[-1]] + 0.5); ax.set_ylim(-0.1, 1.17)
    for r in Tt.itertuples():
        a, b = r.comparison.split(" - "); y = 1.10 if (a, b) == ("lvis", "things") else 1.025
        FS.bracket(ax, xs[r.group] + off[a] + 0.02, xs[r.group] + off[b] - 0.02, y, FS.stars(r.q_bh), h=0.015, fontsize=7)
    ax.spines["left"].set_bounds(-0.1, 1.0)
    ax.set_yticks([0, .25, .5, .75, 1.0], ["0", ".25", ".50", ".75", "1"])
    ax.set_ylabel("similarity to BabyView\n(cosine)", fontsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
    fig.legend(loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=4, frameon=False, fontsize=7.5, handletextpad=0.15,
               columnspacing=1.4, markerscale=1.1)
    save(fig, "main_fig3b_similarity_domains")
    print(S[S.group == "all"].round(3).to_string(index=False))
    print(Tt.round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    style()
    pick = [a for a in sys.argv[1:] if not a.startswith("--")]
    for f in (fig2_frequency, figS_bv_vs_vedb, fig3a_depicted, fig5a_rdms, fig5b_clustering, fig6_children, fig3b_similarity_categories, fig3b_similarity_categories_h, fig3b_similarity_domains):
        if not pick or f.__name__ in pick:
            f()
