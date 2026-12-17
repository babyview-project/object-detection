#!/usr/bin/env python3
"""Superordinate structure on the 150 main-set categories, two groupings x two BabyView versions (2026-11-23).

Groupings
  THINGS-27 domains (data/category_domains_things27.csv; categories outside the 9 domains count only as
  between-group pairs)
  BabyView clusters: average-linkage tree of the pooled BabyView RDM (all formats, all children), cut into 9 clusters
  (one is a single category, guitar, and is not shown). BabyView is scored on the data its clusters come from, so these
  groups favor BabyView by construction; the question they answer is whether the OTHER datasets (and real-only
  BabyView) share BabyView's groups.
BabyView versions: all formats; real objects only (every category has >= 6 real detections; tractor 6, fire truck 13,
lion 14, the rest >= 21).
Measures (as Figs. 5B / 6B): overall Delta/SD; each group's Delta_g/SD = (mean distance from the group's categories
to all others - mean within) / SD. 10,000 bootstrap resamples of categories within groups (shared by all datasets);
BH per grouping and BabyView version, overall (4 comparisons) and across groups x datasets separately.
Outputs: results/structure_150/{groups.csv, strength.csv, differences.csv, rdms_<grouping>.{pdf,png},
differences_<grouping>.{pdf,png}}
  QOV_LABELS=renamed QOV_DOMAINS=things27 python structure_150.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

import data_driven_clusters as DD  # noqa: E402
import domainwise_versions as DV  # noqa: E402
import fig_style as FS  # noqa: E402
from plot_bv_cluster_rdms import pct  # noqa: E402

OUT = DD.HERE / "results" / "structure_150"
K, N_BOOT, MIN_G = 9, 10000, 3   # 10,000 draws, as the text and SI tables (2026-12-17)
BV = ["bv_all", "bv_real"]
OTH = ["vedb", "things", "lvis", "imagenet"]
NAME = {"bv_all": "BabyView, all formats", "bv_real": "BabyView, real only", "vedb": "VEDB", "things": "THINGS",
        "lvis": "LVIS", "imagenet": "ImageNet"}
# BabyView clusters: named by content (identified by a member category)
CLUSTER_NAMES = [("dog", "animals + vehicles"), ("shirt", "clothing, bedding + furniture"), ("oven", "appliances"),
                 ("cup", "kitchen, food + containers"), ("phone", "electronics + office"), ("watch", "accessories"),
                 ("light", "lights + decor"), ("broom", "cleaning tools + poles"), ("guitar", "guitar")]
CLUSTER_COL = {"animals + vehicles": "#2BA59A", "clothing, bedding + furniture": "#9B7EC8", "appliances": "#E07A5F",
               "kitchen, food + containers": "#D9A33A", "electronics + office": "#5B8DD6", "accessories": "#C76FA6",
               "lights + decor": "#8AA83A", "cleaning tools + poles": "#8C7B6B", "guitar": "#BBBBBB"}


def data():
    cats = DD.CATS
    M = DV.versions(*DV.pooled("open_renamed", cats)[:4]); M = {k: M[k] for k in BV}
    va, vr, vna, vnr, _ = DV.pooled("open_vedb_renamed", cats); M["vedb"] = va / np.maximum(vna, 1)[:, None]
    z = np.load(DD.HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    for k in ("things", "lvis", "imagenet"):
        M[k] = pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])).loc[cats].values.astype(float)
    return cats, {k: DD.rdm(v) for k, v in M.items()}


def groupings(cats, D):
    th = pd.read_csv(DD.HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats).fillna("none")
    L = linkage(squareform(D["bv_all"], checks=False), "average"); cl = fcluster(L, K, "maxclust")
    name = {}
    for member, nm in CLUSTER_NAMES:
        name[cl[cats.index(member)]] = nm
    assert len(set(name.values())) == K and len(name) == K, f"cluster naming failed: {name}"
    return {"THINGS-27 domains": th.values, "BabyView clusters": np.array([name[c] for c in cl])}, L


def stats(D, g):
    vc = pd.Series(g).value_counts()
    groups = [k for k in vc.index if vc[k] >= MIN_G and not str(k).startswith("other:") and k != "none"]
    rng = np.random.default_rng(0)
    B = [np.concatenate([rng.choice(np.flatnonzero(g == s), (g == s).sum()) for s in np.unique(g)]) for _ in range(N_BOOT)]
    pt = {k: DV.gdelta(D[k], g, groups) for k in D}; bs = {k: np.array([DV.gdelta(D[k], g, groups, ix) for ix in B]) for k in D}
    ov = {k: DD.dsd(D[k], g) for k in D}; ovb = {k: np.array([DD.dsd(D[k], g, ix) for ix in B]) for k in D}
    S = [dict(dataset=k, group="ALL", n=len(g), delta_sd=ov[k], se=ovb[k].std(ddof=1)) for k in D]
    S += [dict(dataset=k, group=gr, n=int(vc[gr]), delta_sd=pt[k][j], se=np.nanstd(bs[k][:, j], ddof=1))
          for k in D for j, gr in enumerate(groups)]
    Dif = []
    for v in BV:
        part = []
        for o in OTH:
            for j, gr in enumerate(["ALL"] + groups):
                x = (ovb[v] - ovb[o]) if gr == "ALL" else (bs[v][:, j - 1] - bs[o][:, j - 1]); x = x[~np.isnan(x)]
                d = (ov[v] - ov[o]) if gr == "ALL" else (pt[v][j - 1] - pt[o][j - 1])
                part.append(dict(version=v, vs=o, group=gr, n=len(g) if gr == "ALL" else int(vc[gr]), diff=d,
                                 lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5),
                                 p=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))))
        # BH families as in the text: overall clustering (BabyView vs the four datasets) on its own; the domains together
        for fam in ([r for r in part if r["group"] == "ALL"], [r for r in part if r["group"] != "ALL"]):
            for r, q_ in zip(fam, DV.bh([r["p"] for r in fam])):
                r["q"] = q_
        Dif += part
    return pd.DataFrame(S), pd.DataFrame(Dif), groups


def gcolor(gn, gr):
    return FS.DOMAIN_COLOR.get(gr, "#999999") if gn.startswith("THINGS") else CLUSTER_COL.get(gr, "#999999")


SI = "--si" in sys.argv          # SI copies (si_*.pdf): no in-figure titles
# SI A15 stacks si_rdms_bv_clusters above si_bars_bv_clusters, both scaled to the same width in LaTeX: both are 7.0 in wide,
# saved uncropped, with the plot frames' left/right edges at these inch positions (first heatmap / first bar panel on the
# left; overall-clustering bars / last bar panel on the right)
FIG_W, EDGE_L, EDGE_R = 7.0, 0.55, 6.85


def fig_rdms(gn, cats, D, g, groups, S, L, slug):
    FS.apply(); plt.rcParams.update({"font.size": 7})
    if gn.startswith("THINGS"):
        rank = {d: i for i, d in enumerate([d for d in FS.DOMAIN_ORDER if d in groups])}
        order = sorted(range(len(cats)), key=lambda i: (rank.get(g[i], 99), cats[i]))
    else:
        order = dendrogram(L, no_plot=True)["leaves"]
    go = g[order]; n = len(cats)
    s_in, gx, gy, bot = 1.35, 0.25, 0.38, 0.15                 # heatmap side, gaps, bottom margin (inches)
    H = bot + 2 * s_in + gy + (0.20 if SI else 0.62)
    fig = plt.figure(figsize=(FIG_W, H)); fx = lambda v: v / FIG_W; fy = lambda v: v / H  # noqa: E731
    xs = [EDGE_L + j * (s_in + gx) for j in range(3)] * 2; ys = [bot + s_in + gy] * 3 + [bot] * 3
    for (k, x, y) in zip(BV + OTH, xs, ys):
        ax = fig.add_axes([fx(x), fy(y), fx(s_in), fy(s_in)])
        ax.imshow(pct(D[k])[np.ix_(order, order)], cmap="viridis", interpolation="none")
        for gr in groups:                                         # color strips on the left and top edges
            ix = np.flatnonzero(go == gr)
            for s_, e_ in _runs(ix):
                ax.add_patch(plt.Rectangle((-5.5, s_ - 0.5), 4, e_ - s_, color=gcolor(gn, gr), clip_on=False, lw=0))
                ax.add_patch(plt.Rectangle((s_ - 0.5, -5.5), e_ - s_, 4, color=gcolor(gn, gr), clip_on=False, lw=0))
                ax.add_patch(plt.Rectangle((s_ - 0.5, s_ - 0.5), e_ - s_, e_ - s_, fill=False, ec="white", lw=0.6))
        ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.axis("off")   # frame = heatmap; strips sit outside
        ax.set_title(NAME[k], fontsize=7.5, loc="left", pad=4.5)
    # overall strength
    top_row = bot + s_in + gy
    axb = fig.add_axes([fx(EDGE_R - 0.95), fy(top_row + 0.12), fx(0.95), fy(s_in - 0.12)])
    o = S[S.group == "ALL"].set_index("dataset").loc[BV + OTH]
    col = [FS.DS_COLOR["bv"], "#7FA8DC"] + [FS.DS_COLOR[k] for k in OTH]
    axb.barh(range(6), o.delta_sd, xerr=o.se, color=col, height=0.62, error_kw=dict(lw=0.7))
    axb.set_yticks(range(6), [NAME[k].replace("BabyView, ", "BV ") for k in BV + OTH], fontsize=6.5); axb.invert_yaxis()
    for j, k in enumerate(OTH, start=2):
        marks = ""
        for v, m in (("bv_all", "*"), ("bv_real", "†")):
            q = DIF_CURRENT[(DIF_CURRENT.version == v) & (DIF_CURRENT.vs == k) & (DIF_CURRENT.group == "ALL")].q
            marks += m if len(q) and q.iloc[0] < .05 else ""
        if marks:
            axb.text(o.delta_sd[k] + o.se[k] + 0.04, j, marks, va="center", fontsize=7, color="0.15")
    axb.set_xlim(0, (o.delta_sd + o.se).max() * 1.25)
    axb.tick_params(axis="x", labelsize=6.5); axb.set_xlabel("Δ/SD (±1 SE)", fontsize=6.5)
    axb.set_title("overall clustering", fontsize=7.5, loc="left", pad=2)
    axb.text(1, -0.40 / (s_in - 0.12), "* vs BV all, † vs BV real (q < .05)", transform=axb.transAxes, fontsize=5.8, color="0.35",
             va="top", ha="right")                                     # below the x label, ending at the right edge
    # key
    kx = xs[2] + s_in + 0.15; axk = fig.add_axes([fx(kx), fy(bot), fx(FIG_W - 0.05 - kx), fy(top_row - bot - 0.45)]); axk.axis("off")
    kg = _ordered(gn, groups, g, L); step = 1 / max(len(kg), 1); kw = 0.12 / (FIG_W - 0.05 - kx)
    for i, gr in enumerate(kg):
        axk.add_patch(plt.Rectangle((0, 1 - (i + 1) * step + 0.15 * step), kw, 0.7 * step, color=gcolor(gn, gr), transform=axk.transAxes))
        axk.text(kw * 1.5, 1 - (i + 0.5) * step, f"{gr} ({(g == gr).sum()})", va="center", fontsize=6.5, transform=axk.transAxes)
    sub = ("THINGS-27 domains; categories outside the 9 domains are at the end, unmarked" if gn.startswith("THINGS") else
           "BabyView's own clusters (average linkage on the pooled BabyView RDM, 9 clusters; ordered by the tree)")
    if not SI:                                                    # SI version: no title (the caption has it)
        fig.text(0.01, 1 - fy(0.04), f"RDMs of the 150 categories, sorted by {gn}", fontsize=8.5, fontweight="bold", va="top")
        fig.text(0.01, 1 - fy(0.22), sub + ". Color: percentile of each RDM's distances (dark = similar).", fontsize=6.5, color="0.35", va="top")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{'si_' if SI else ''}rdms_{slug}.{ext}", dpi=300)          # uncropped: fixed edges (A15)
    plt.close(fig)


G_CURRENT = {}
DIF_CURRENT = pd.DataFrame()


def _ordered(gn, groups, g, L):
    """THINGS-27: the fig_style domain order; BabyView clusters: order of first appearance along the tree."""
    if gn.startswith("THINGS"):
        return [d for d in FS.DOMAIN_ORDER if d in groups]
    leaves = dendrogram(L, no_plot=True)["leaves"]
    return [x for x in dict.fromkeys(g[leaves]) if x in groups]


def _runs(ix):
    if not len(ix):
        return []
    br = np.flatnonzero(np.diff(ix) > 1); s = np.r_[ix[0], ix[br + 1]]; e = np.r_[ix[br], ix[-1]] + 1
    return list(zip(s, e))


def fig_diff(gn, Dif, S, groups, slug):
    FS.apply(); plt.rcParams.update({"font.size": 7})
    if gn.startswith("THINGS"):
        groups = [d for d in FS.DOMAIN_ORDER if d in groups]
    else:
        groups = _ordered(gn, groups, G_CURRENT["g"], G_CURRENT["L"])
    rows = ["ALL"] + groups
    nlab = Dif.drop_duplicates("group").set_index("group").n.to_dict()
    H = 0.36 * len(rows) + 1.45; fig = plt.figure(figsize=(7.0, H))
    lw = 1.85; pw = (7.0 - lw - 0.2) / 2
    off = {o: (i - 1.5) * 0.18 for i, o in enumerate(OTH)}
    for i, v in enumerate(BV):
        ax = fig.add_axes([(lw + i * pw + 0.1) / 7.0, 0.55 / H, (pw - 0.25) / 7.0, (0.36 * len(rows) - 0.1) / H])
        d = Dif[Dif.version == v]
        for o in OTH:
            e = d[d.vs == o].set_index("group").reindex(rows); y = np.arange(len(rows)) + off[o]
            ax.errorbar(e["diff"], y, xerr=[e["diff"] - e.lo, e.hi - e["diff"]], fmt="none", lw=0.8, color=FS.DS_COLOR[o])
            sig = (e.q < .05).values
            ax.plot(e["diff"][sig], y[sig], "o", ms=3.6, color=FS.DS_COLOR[o])
            ax.plot(e["diff"][~sig], y[~sig], "o", ms=3.6, mfc="white", mec=FS.DS_COLOR[o], mew=0.9)
            for yy, hi_, lo_, q_ in zip(y, e.hi, e.lo, e.q):            # stars beyond the CI, on the side away from 0
                if q_ < .05:
                    st = "***" if q_ < .001 else "**" if q_ < .01 else "*"
                    pos = hi_ >= 0 and abs(hi_) >= abs(lo_)
                    ax.text(hi_ + 0.06 if pos else lo_ - 0.06, yy, st, ha="left" if pos else "right", va="center",
                            fontsize=6.5, color=FS.DS_COLOR[o], fontweight="bold")
        ax.axvline(0, color="0.5", lw=0.7, ls="--"); ax.axhline(0.5, color="0.8", lw=0.6)
        xl = np.nanmax(np.abs(Dif[["lo", "hi"]].values)) + 0.45; ax.set_xlim(-xl, xl)
        ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_title(NAME[v], fontsize=8, loc="left", pad=3)
        ax.set_yticks(range(len(rows)), [""] * len(rows)); ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("BabyView − dataset (Δ/SD)", fontsize=7)
        if i == 0:
            for j, r in enumerate(rows):
                lab = "all groups (overall)" if r == "ALL" else f"{r} ({nlab[r]})"
                ax.text(-0.04, j, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                        color="0.15" if r == "ALL" else gcolor(gn, r), fontweight="bold")
    hs = [plt.Line2D([], [], marker="o", ls="", ms=4, color=FS.DS_COLOR[o]) for o in OTH]
    hs += [plt.Line2D([], [], marker="o", ls="", ms=4, color="0.35"),
           plt.Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec="0.35", mew=0.9)]
    fig.legend(hs, [NAME[o] for o in OTH] + ["significant (BH q < .05)", "not significant"], loc="upper right",
               bbox_to_anchor=(0.995, 1 - 0.08 / H), ncol=6, frameon=False, fontsize=6.8, handletextpad=0.2, columnspacing=0.8)
    fig.text(0.01, 1 - 0.1 / H, f"Clustering of each group, BabyView minus each dataset: {gn}", fontsize=8.5, fontweight="bold", va="top")
    fig.legends[-1].set_bbox_to_anchor((0.995, 1 - 0.62 / H))
    note = ("150 categories; (n) = categories in the group; lines: 95% CI; solid dot = BabyView differs from the dataset "
            "(BH q < .05; * < .05, ** < .01, *** < .001), hollow = not significant"
            + ("" if gn.startswith("THINGS") else "; clusters come from the BabyView RDM (all formats), so they favor BabyView by construction"))
    import textwrap
    fig.text(0.01, 1 - 0.30 / H, "\n".join(textwrap.wrap(note, 165)), fontsize=6.5, color="0.35", va="top", linespacing=1.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"differences_{slug}.{ext}", dpi=300)
    plt.close(fig)


def fig_bars(gn, S, Dif, groups, g, L, slug):
    """Small multiples: one panel per group (first: all groups pooled), each dataset's own clustering, +-1 SE.
    Above a bar: * = differs from BabyView all formats, dagger = differs from BabyView real only (BH q < .05)."""
    import textwrap
    FS.apply(); plt.rcParams.update({"font.size": 7})
    rows = ["ALL"] + _ordered(gn, groups, g, L)
    ncol = 5; nrow = -(-len(rows) // ncol)
    sets = BV + OTH
    col = {"bv_all": FS.DS_COLOR["bv"], "bv_real": "#8DB3E2", **{o: FS.DS_COLOR[o] for o in OTH}}
    PH, TOP = 1.45, (0.40 if SI else 0.75)                                        # panel row height, header (inches)
    H = TOP + PH * nrow + 0.1
    fig = plt.figure(figsize=(FIG_W, H))
    gp = 0.33; pw = (EDGE_R - EDGE_L - (ncol - 1) * gp) / ncol           # columns span EDGE_L..EDGE_R (A15)
    for i, r in enumerate(rows):
        rr, cc = divmod(i, ncol)
        ax = fig.add_axes([(EDGE_L + cc * (pw + gp)) / FIG_W, 1 - (TOP + rr * PH + PH - 0.08) / H, pw / FIG_W, (PH - 0.55) / H])
        e = S[(S.grouping == gn) & (S.group == r)].set_index("dataset").loc[sets]
        ax.bar(range(6), e.delta_sd, yerr=e.se, color=[col[k] for k in sets], width=0.75, error_kw=dict(lw=0.7, capsize=0))
        top = (e.delta_sd + e.se).max() * 1.28
        for j, k in enumerate(OTH, start=2):
            marks = ""
            for v, m in (("bv_all", "*"), ("bv_real", "†")):
                q = Dif[(Dif.grouping == gn) & (Dif.version == v) & (Dif.vs == k) & (Dif.group == r)].q
                marks += m if len(q) and q.iloc[0] < .05 else ""
            if marks:
                ax.text(j, e.delta_sd[k] + e.se[k] + top * 0.015, marks, ha="center", va="bottom", fontsize=7, color="0.15")
        ax.set_ylim(min(0, (e.delta_sd - e.se).min() * 1.2), top); ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xticks([]); ax.tick_params(axis="y", labelsize=6); ax.spines["bottom"].set_visible(False)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        title = "all groups" if r == "ALL" else r
        ax.set_title("\n".join(textwrap.wrap(f"{title} ({int(e.n.iloc[0])})", 22)), fontsize=6.8, loc="left", pad=2,
                     fontweight="bold", color="0.15" if r == "ALL" else gcolor(gn, r))
        if cc == 0:
            ax.set_ylabel("clustering (Δ/SD)", fontsize=6.3, labelpad=2)
    sub = ("THINGS-27 domains" if gn.startswith("THINGS") else
           "BabyView's own clusters (average linkage on the pooled BabyView RDM, all formats; these favor BabyView by construction)")
    if not SI:
        fig.text(0.01, 1 - 0.08 / H, f"Clustering of each group in each dataset: {gn}", fontsize=8.5, fontweight="bold", va="top")
    note = (f"{sub}. 150 categories; (n) = categories in the group; bars ±1 SE; each panel has its own scale. "
            "Above a bar: * differs from BabyView all formats, † differs from BabyView real only (BH q < .05).")
    if not SI:
        fig.text(0.01, 1 - 0.30 / H, "\n".join(textwrap.wrap(note, 160)), fontsize=6.3, color="0.35", va="top", linespacing=1.3)
    hs = [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in sets]
    fig.legend(hs, [NAME[k] for k in sets], loc="upper left", bbox_to_anchor=(EDGE_L / FIG_W, 1 - (0.05 if SI else 0.66) / H), ncol=6, frameon=False, borderaxespad=0,
               fontsize=6.8, handlelength=1.0, handletextpad=0.4, columnspacing=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{'si_' if SI else ''}bars_{slug}.{ext}", dpi=300)          # uncropped: fixed edges (A15)
    plt.close(fig)


def replot():
    cats, D = data(); G, L = groupings(cats, D)
    S = pd.read_csv(OUT / "strength.csv"); Dif = pd.read_csv(OUT / "differences.csv")
    for gn, g in G.items():
        slug = "things27" if gn.startswith("THINGS") else "bv_clusters"
        groups = [x for x in S[(S.grouping == gn) & (S.group != "ALL")].group.unique()]
        Sg, Dg = S[S.grouping == gn], Dif[Dif.grouping == gn]
        G_CURRENT.update(g=g, L=L); globals()["DIF_CURRENT"] = Dg
        fig_rdms(gn, cats, D, g, groups, Sg, L, slug); fig_diff(gn, Dg, Sg, groups, slug)
        fig_bars(gn, S, Dif, groups, g, L, slug)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cats, D = data(); G, L = groupings(cats, D)
    pd.DataFrame([dict(grouping=gn, category=c, group=v) for gn, g in G.items() for c, v in zip(cats, g)]).to_csv(OUT / "groups.csv", index=False)
    allS, allD = [], []
    for gn, g in G.items():
        slug = "things27" if gn.startswith("THINGS") else "bv_clusters"
        S, Dif, groups = stats(D, g); S["grouping"] = gn; Dif["grouping"] = gn
        allS.append(S); allD.append(Dif)
        G_CURRENT.update(g=g, L=L); globals()["DIF_CURRENT"] = Dif
        fig_rdms(gn, cats, D, g, groups, S, L, slug); fig_diff(gn, Dif, S, groups, slug)
        fig_bars(gn, S.assign(grouping=gn), Dif, groups, g, L, slug)
    S = pd.concat(allS); Dif = pd.concat(allD)
    S.to_csv(OUT / "strength.csv", index=False); Dif.to_csv(OUT / "differences.csv", index=False)
    pd.set_option("display.width", 220)
    for gn in G:
        print(gn); print(S[S.grouping == gn].pivot(index="group", columns="dataset", values="delta_sd")[BV + OTH].round(2))
        t = Dif[Dif.grouping == gn].assign(c=lambda d: [f"{x:+.2f}{'*' if q < .05 else ''}" for x, q in zip(d["diff"], d.q)])
        print(t.pivot_table(index="group", columns=["version", "vs"], values="c", aggfunc="first").to_string()); print()


if __name__ == "__main__":
    replot() if "--replot" in sys.argv else main()
