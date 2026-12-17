#!/usr/bin/env python3
"""Fig. 4 (2026-11-30; layout chosen from mock_fig4_v3) and the SI per-domain clustering values.
A: seven RDMs on the 150 categories in Fig. 4's order. Top row, children's views: BabyView all formats, real only,
   depicted only (toys, pictures, screens; categories with < 30 depicted exemplars shown in gray), then the color bar.
   Bottom row: VEDB, LVIS, THINGS, ImageNet.
B: RDM agreement (Spearman rho, lower triangle) on the 150 categories; depicted only on the pairs of its 132 categories.
C: overall domain clustering (Delta/SD, THINGS-27 domains, +-1 SE). Six datasets from structure_150 (strength.csv,
   differences.csv; * vs BabyView all formats, dagger vs real only, BH q < .05); depicted only computed here the same
   way (DD.dsd, 10,000 within-domain category bootstraps) on its categories.
Manuscript Fig. 5 (2026-12-09; Fig. 4 is the similarity-by-category plot): main_fig4_structure_exemplars (manuscript_revision/figures_things27 only, private:
  BabyView frames) = A, exemplar grid B (fig4_exemplars.py), agreement C, clustering D.
Output: main_fig4_structure (no exemplars; make_main_figures.save: figures/manuscript_things27 + manuscript_revision/figures_things27),
  results/structure_150/fig4_numbers.csv, fig4_agreement.csv, fig4_depicted_differences.csv;
  si_domain_bars(): manuscript_revision/figures_things27/figS_domain_clustering_values.{pdf,png}
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python fig4_structure.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from scipy.stats import spearmanr

import make_main_figures as F
import data_driven_clusters as DD
import domainwise_versions as DV

Q, FS, M, C, DC, DL, INK, MUTED = F.Q, F.FS, F.M, F.C, F.DC, F.DL, F.INK, F.MUTED
OUT = M.HERE / "results" / "structure_150"
MIN_DEP, N_BOOT = 30, 10000
TOP = ["bv", "bv_real", "bv_depicted"]; BOT = ["vedb", "lvis", "things", "imagenet"]; KS = TOP + BOT
COL = {**C, "bv_real": "#8DB3E2", "bv_depicted": "#7B4FA0"}
NM = {**F.DSN, "bv": "BabyView, all formats", "bv_real": "BabyView, real only", "bv_depicted": "BabyView, depicted only"}
SH = {**F.DSN, "bv": "BabyView all", "bv_real": "BabyView real", "bv_depicted": "BabyView depicted"}
SK = {"bv": "bv_all", "bv_real": "bv_real", "bv_depicted": "bv_depicted", **{k: k for k in BOT}}   # strength.csv keys


def pctn(D):
    """Percentiles of the finite off-diagonal distances; NaN stays NaN."""
    ok = np.isfinite(D); iu = np.triu_indices(len(D), 1); v = np.sort(D[iu][ok[iu]])
    P = np.where(ok, np.searchsorted(v, np.nan_to_num(D)) / len(v), np.nan)
    d = np.isfinite(D).any(1); P[np.diag_indices(len(D))] = np.where(d, 0, np.nan)
    return P


def colorbar(fig, cax, fs=6.3, short=False):
    """Vertical percentile color bar, read as dissimilarity: 100 = most dissimilar (yellow) at the top, 0 = least
    dissimilar at the bottom (2026-12-17, co-author comment). short: numbers only on the ticks, with
    'most dissimilar' above and 'least dissimilar' below the bar."""
    cb = fig.colorbar(ScalarMappable(Normalize(0, 100), "viridis"), cax=cax, orientation="vertical")
    if short:
        cb.set_ticks([0, 50, 100])
        cax.text(0.5, 1.03, "most dissimilar", transform=cax.transAxes, ha="center", va="bottom", fontsize=fs, color=INK)
        cax.text(0.5, -0.03, "least dissimilar", transform=cax.transAxes, ha="center", va="top", fontsize=fs, color=INK)
    else:
        cb.set_ticks([0, 50, 100], labels=["0 least dissimilar", "50", "100 most dissimilar"])
    cb.ax.tick_params(labelsize=fs, length=2, pad=2); cb.outline.set_visible(False)
    cb.set_label("dissimilarity (percentile)", fontsize=fs, color=MUTED, labelpad=2)
    cb.ax.yaxis.set_label_position("left")
    return cb


def si_domain_bars():
    """SI: each domain's clustering in each dataset (former Fig. 4B, without the 'all domains' panel now in Fig. 4C)."""
    F.style()
    T = Q.tables()
    z = np.load(M.HERE / f"out/crossdataset_renamed{F._T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    order = Q._rdm_order(T); doms = [Q.DDOM[c] for c in order]
    uds = [d for i, d in enumerate(doms) if i == 0 or d != doms[i - 1]]
    S = pd.read_csv(OUT / "strength.csv"); S = S[S.grouping == "THINGS-27 domains"]
    Dif = pd.read_csv(OUT / "differences.csv"); Dif = Dif[Dif.grouping == "THINGS-27 domains"]
    sets = ["bv_all", "bv_real", "vedb", "lvis", "things", "imagenet"]
    nm = {"bv_all": NM["bv"], "bv_real": NM["bv_real"], **{k: NM[k] for k in BOT}}
    col = {"bv_all": COL["bv"], "bv_real": COL["bv_real"], **{k: COL[k] for k in BOT}}
    rows = [d for d in uds if d != "other"]
    FS.dump("figS_domain_clustering_values", S[S.group.isin(rows)])
    W, PH, LEG = 7.0, 1.30, 0.45; nr = int(np.ceil(len(rows) / 5)); H = LEG + nr * PH + 0.05
    fig = plt.figure(figsize=(W, H)); fx = lambda x: x / W; fy = lambda y: 1 - y / H  # noqa: E731
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in sets], [nm[k] for k in sets], loc="upper left",
               bbox_to_anchor=(fx(0.95), fy(0.04)), ncol=6, frameon=False, fontsize=6.8, handlelength=1.0,
               handletextpad=0.4, columnspacing=1.1, borderaxespad=0)
    fig.text(fx(W - 0.05), fy(0.36), "* differs from BabyView, all formats; † from BabyView, real only (BH q < .05)",
             ha="right", va="bottom", fontsize=6.3, color=MUTED)
    # SI A13 stacks this above fig6b/fig6c: plot edges at 0.95 in and 6.95 in of 7.0 in in every part (make_manuscript_figures.A13_EDGES)
    x0 = 0.95; gb = 0.17; pw = (W - 0.05 - x0 - 4 * gb) / 5; ph = PH - 0.40
    for i, r in enumerate(rows):
        rr, cc = divmod(i, 5)
        top_ = LEG + rr * PH + 0.20
        ax = fig.add_axes([fx(x0 + cc * (pw + gb)), fy(top_ + ph), fx(pw), ph / H])
        e = S[S.group == r].set_index("dataset").loc[sets]
        ax.bar(range(6), e.delta_sd, yerr=e.se, color=[col[k] for k in sets], width=0.78, error_kw=dict(lw=0.7, capsize=0, ecolor=INK))
        for j, k in enumerate(sets[2:], start=2):
            mk = ""
            for v, m in (("bv_all", "*"), ("bv_real", "†")):
                q = Dif[(Dif.version == v) & (Dif.vs == k) & (Dif.group == r)].q
                mk += m if len(q) and q.iloc[0] < .05 else ""
            if mk:
                ax.text(j, e.delta_sd[k] + e.se[k] + 0.05, mk, ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_ylim(0, 3.9); ax.set_yticks([0, 1, 2, 3]); ax.set_xlim(-0.6, 5.6); ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=6.5, length=2, pad=1)
        if cc:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("clustering (Δ/SD)", fontsize=7, labelpad=2)
        ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
        ax.set_title(f"{DL.get(r, r)} ({int(e.n.iloc[0])})", fontsize=7.5, loc="left", pad=2, fontweight="bold", color=DC.get(r, MUTED))
    for ext in ("pdf", "png"):
        fig.savefig(M.DRAFT / f"figS_domain_clustering_values.{ext}", dpi=300)
    plt.close(fig); print("wrote figS_domain_clustering_values")


def main(exemplars=False):
    """exemplars=True (the manuscript's Fig. 5 since 2026-12-09; private: BabyView frames): fig4_exemplars' grid as
    panel B under A (one category per THINGS-27 domain); B, C become C, D. Without exemplars: the public version."""
    F.style()
    T = Q.tables()
    z = np.load(M.HERE / f"out/crossdataset_renamed{F._T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    order = Q._rdm_order(T); n = len(order)
    Sa, Sr, na, nr, _ = DV.pooled("open_renamed", DD.CATS)
    V = DV.versions(Sa, Sr, na, nr); ndep = pd.Series(na - nr, index=DD.CATS)
    R = {k: Q.rdm(T[k], order) for k in ["bv"] + BOT}
    R["bv_real"] = Q.rdm(pd.DataFrame(V["bv_real"], index=DD.CATS), order)
    have = np.array([ndep[c] >= MIN_DEP for c in order]); sub = [c for c, h in zip(order, have) if h]
    Dd = np.full((n, n), np.nan); hi = np.flatnonzero(have)
    Dd[np.ix_(hi, hi)] = Q.rdm(pd.DataFrame(V["bv_depicted"], index=DD.CATS), sub); R["bv_depicted"] = Dd
    doms = [Q.DDOM[c] for c in order]
    starts = [0] + [i for i in range(1, n) if doms[i] != doms[i - 1]]; ends = starts[1:] + [n]; uds = [doms[a] for a in starts]

    # agreement on the 150 categories; depicted only on the pairs of its categories (>= MIN_DEP depicted exemplars)
    iu = np.triu_indices(n, 1)
    A = np.full((7, 7), np.nan)
    for i, a in enumerate(KS):
        for j, b in enumerate(KS):
            if i > j:
                x, y = R[a][iu], R[b][iu]; ok = np.isfinite(x) & np.isfinite(y)
                A[i, j] = spearmanr(x[ok], y[ok]).statistic
    # clustering: six from structure_150, depicted here
    S = pd.read_csv(OUT / "strength.csv"); S = S[(S.grouping == "THINGS-27 domains") & (S.group == "ALL")].set_index("dataset")
    Dif = pd.read_csv(OUT / "differences.csv"); Dif = Dif[(Dif.grouping == "THINGS-27 domains") & (Dif.group == "ALL")]
    th = pd.read_csv(M.HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis
    g = th.reindex(sub).fillna("none").values; Dsub = Dd[np.ix_(hi, hi)]
    rng = np.random.default_rng(0)
    B = [np.concatenate([rng.choice(np.flatnonzero(g == s), (g == s).sum()) for s in np.unique(g)]) for _ in range(N_BOOT)]
    dep = DD.dsd(Dsub, g); dep_se = np.std([DD.dsd(Dsub, g, ix) for ix in B], ddof=1)
    S.loc["bv_depicted", ["delta_sd", "se", "n"]] = [dep, dep_se, len(sub)]
    num = S.loc[[SK[k] for k in KS], ["n", "delta_sd", "se"]]
    if not exemplars:                                   # tables once (identical in both versions)
        num.to_csv(OUT / "fig4_numbers.csv"); pd.DataFrame(A, index=KS, columns=KS).to_csv(OUT / "fig4_agreement.csv")
        FS.dump("main_fig4_structure", num.reset_index())
        import fig4c_options_mock as OPT                # depicted only vs each dataset, on the depicted categories
        OPT.depicted_diffs().to_csv(OUT / "fig4_depicted_differences.csv", index=False)

    # ---- layout (inches)
    W = 7.0; LAB, ST, g_ = 0.74, 0.07, 0.13
    sz = (W - LAB - 0.05 - 3 * g_) / 4
    y1 = 0.44; y2 = y1 + sz + 0.50; HA = y2 + sz + 0.12
    HB = 3.10
    if exemplars:
        import fig4_exemplars as EX
        yE = HA; HA += EX.rows_height(W, LAB)
    H = HA + HB
    fig = plt.figure(figsize=(W, H)); fx = lambda x: x / W; fy = lambda y: 1 - y / H  # noqa: E731
    strip = ListedColormap([DC.get(d, "#BBBBBB") for d in uds]); sid = np.repeat(np.arange(len(uds)), np.diff(starts + [n]))
    vir = plt.get_cmap("viridis").copy(); vir.set_bad("#E6E6E6")

    def panel(k, x0, y0, left):
        ax = fig.add_axes([fx(x0), fy(y0 + sz), fx(sz), sz / H])
        ax.imshow(np.ma.masked_invalid(pctn(R[k])), cmap=vir, vmin=0, vmax=1, interpolation="nearest")
        for a in starts[1:]:
            ax.axhline(a - .5, color="white", lw=0.3); ax.axvline(a - .5, color="white", lw=0.3)
        for a, b, d in zip(starts, ends, uds):
            if d != "other":
                ax.add_patch(plt.Rectangle((a - .5, a - .5), b - a, b - a, fill=False, ec=DC.get(d, MUTED), lw=1.3))
        ax.axis("off")
        for rect, img in (([x0 - ST - 0.02, y0, ST, sz], sid[:, None]), ([x0, y0 - 0.02 - ST, sz, ST], sid[None, :])):
            s_ = fig.add_axes([fx(rect[0]), fy(rect[1] + rect[3]), fx(rect[2]), rect[3] / H])
            s_.imshow(img, cmap=strip, aspect="auto", vmin=-.5, vmax=len(uds) - .5, interpolation="nearest"); s_.axis("off")
        if left:
            for a, b, d in zip(starts, ends, uds):
                fig.text(fx(x0 - ST - 0.06), fy(y0 + sz * ((a + b) / 2) / n), DL.get(d, d).replace("electronic device", "electronics"),
                         ha="right", va="center", fontsize=5.8, color=DC.get(d, MUTED), fontweight="bold")
        j = KS.index(k)
        sub_ = {"bv": "children's egocentric views", "bv_real": "real objects", "bv_depicted": f"toys, pictures, screens ({have.sum()} categories)",
                "vedb": "adults' egocentric views", "lvis": "curated: objects in everyday scenes", "things": "curated: object photographs",
                "imagenet": "curated: web images"}[k]
        fig.text(fx(x0), fy(y0 - 0.23), NM[k].replace("BabyView, ", "BabyView, ") if False else NM[k], fontsize=7.8,
                 fontweight="bold", color=COL[k], va="bottom")
        fig.text(fx(x0), fy(y0 - 0.11), sub_, fontsize=6.3, color=MUTED, va="bottom")

    for i, k in enumerate(TOP):
        panel(k, LAB + i * (sz + g_), y1, i == 0)
    for i, k in enumerate(BOT):
        panel(k, LAB + i * (sz + g_), y2, i == 0)
    xcb = LAB + 3 * (sz + g_) + 0.10
    cb_ax = fig.add_axes([fx(xcb + 0.18), fy(y1 + 0.72 * sz), fx(0.08), 0.72 * sz / H])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 100), "viridis"), cax=cb_ax, orientation="vertical")
    colorbar(fig, cb_ax)
    fig.text(fx(xcb), fy(y1 + 0.72 * sz + 0.10), "gray: categories with fewer\nthan 30 depicted exemplars", fontsize=5.8,
             color=MUTED, va="top")
    fig.text(fx(0.02), fy(0.06), "A", fontsize=12, fontweight="bold", va="top")
    if exemplars:
        EX.draw_rows(fig, fx, fy, yE, LAB, W, letter="B")

    # ---- B: agreement triangle
    yb = HA + 0.10
    fig.text(fx(0.02), fy(yb), "C" if exemplars else "B", fontsize=12, fontweight="bold", va="top")
    # panel edges align with A: B's matrix starts at A's matrix edge (LAB); C's y-axis at A's third column, its right
    # edge at A's right edge; the letters sit outside these edges
    cell = 0.33; hx = LAB; hy = yb + 0.25
    ah = fig.add_axes([fx(hx), fy(hy + 6 * cell), fx(6 * cell), 6 * cell / H])
    Ah = A[1:, :-1]
    gm = ListedColormap(plt.get_cmap("Greys")(np.linspace(0.12, 0.85, 256)))
    # BabyView versions vs each other (all / real / depicted: rows 0-1, columns 0-1) share most of their exemplars, so
    # their high rho is expected: shown unshaded, in muted italics, so the comparisons between datasets stand out
    wb = np.zeros_like(Ah, bool); wb[0, 0] = wb[1, 0] = wb[1, 1] = True
    ah.imshow(np.ma.masked_where(~np.isfinite(Ah) | wb, Ah), cmap=gm, vmin=0, vmax=1, interpolation="nearest")
    for i in range(6):
        for j in range(6):
            if np.isfinite(Ah[i, j]):
                ah.text(j, i, f"{Ah[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                        color=MUTED if wb[i, j] else ("white" if Ah[i, j] > .55 else INK), style="italic" if wb[i, j] else "normal")
    for a in range(1, 6):
        ah.axhline(a - .5, color="white", lw=0.8); ah.axvline(a - .5, color="white", lw=0.8)
    ah.set_yticks(range(6), [SH[k].replace("BabyView ", "BabyView\n") for k in KS[1:]], fontsize=6.3, linespacing=1.0)
    ah.set_xticks(range(6), [SH[k] for k in KS[:-1]], fontsize=6.3, rotation=40, ha="right", rotation_mode="anchor")
    ah.tick_params(length=0, pad=2); [sp.set_visible(False) for sp in ah.spines.values()]
    for t_, k_ in list(zip(ah.get_yticklabels(), KS[1:])) + list(zip(ah.get_xticklabels(), KS[:-1])):
        t_.set_color(COL[k_]); t_.set_fontweight("bold")
    fig.text(fx(hx), fy(hy - 0.06), f"RDM agreement (Spearman ρ)\n150 categories (depicted only: {len(sub)})", fontsize=7.3,
             color=MUTED, va="bottom", linespacing=1.25)

    # ---- C: overall clustering
    xC = LAB + 2 * (sz + g_); xR = LAB + 3 * (sz + g_) + sz
    fig.text(fx(xC - 0.55), fy(yb), "D" if exemplars else "C", fontsize=12, fontweight="bold", va="top")
    ax = fig.add_axes([fx(xC), fy(hy + 6 * cell), fx(xR - xC), 6 * cell / H])
    e = num.copy()
    ax.bar(range(7), e.delta_sd, yerr=e.se, color=[COL[k] for k in KS], width=0.5, error_kw=dict(lw=0.7, capsize=0, ecolor=INK))
    for j, k in enumerate(KS):
        mk = ""
        if k in BOT:
            for v, m in (("bv_all", "*"), ("bv_real", "†")):
                q = Dif[(Dif.version == v) & (Dif.vs == k)].q
                mk += m if len(q) and q.iloc[0] < .05 else ""
        ax.text(j, e.delta_sd.iloc[j] + e.se.iloc[j] + 0.04, f"{e.delta_sd.iloc[j]:.2f}" + (f" {mk}" if mk else ""),
                ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.set_xticks(range(7), [SH[k].replace("BabyView ", "BabyView\n") for k in KS], fontsize=6.3)
    for t_, k_ in zip(ax.get_xticklabels(), KS):
        t_.set_color(COL[k_]); t_.set_fontweight("bold")
    ax.set_ylim(0, 1.85); ax.set_yticks([0, .5, 1, 1.5]); ax.tick_params(axis="y", labelsize=6.3, length=2, pad=1)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylabel("clustering (Δ/SD)", fontsize=7, labelpad=2); ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
    fig.text(fx(xC), fy(hy - 0.06), "Grouping by domain, all domains (±1 SE)", fontsize=7.3, color=MUTED, va="bottom")
    ax.text(0.99, 0.99, "* differs from BabyView all (q < .05)", transform=ax.transAxes, ha="right",
            va="top", fontsize=6, color=MUTED)
    if exemplars:
        F.save(fig, "main_fig4_structure_exemplars", private=True); return
    F.save(fig, "main_fig4_structure")
    print(num.round(3)); print(pd.DataFrame(A, index=KS, columns=KS).round(2))


if __name__ == "__main__":
    import sys
    if "--exemplars" in sys.argv:
        main(exemplars=True)
    else:
        main(); main(exemplars=True); si_domain_bars()
