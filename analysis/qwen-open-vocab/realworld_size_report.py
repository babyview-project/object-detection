#!/usr/bin/env python3
"""Figures for the real-world size report (VSS 2027 abstract; results/realworld_size/REPORT.md), 2026-12-05.

Aggregates only (children as anonymous dots, categories, RDMs); no frames or crops. Inputs: realworld_size.py outputs
(private per-box table and DINOv3 sums; results/realworld_size/*.csv).
Figure rules: ±1 SE; units as dots; two-sided bootstrap tests (10,000 draws) with BH within each figure, stars
* q<.05 ** <.01 *** <.001. Size groups use one sequential blue ramp (light = small, dark = big).

  /data/j7yang/anaconda3/envs/vislearnlabpy/bin/python realworld_size_report.py
Output: results/realworld_size/figures/fig*.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import fig_style as FS
import realworld_size as W

FS.apply(10)
OUT = W.RES / "figures"; OUT.mkdir(parents=True, exist_ok=True)
GROUPS = ["small", "medium", "big"]
GC = {"small": "#8FB0DA", "medium": "#4A7BC0", "big": "#1B3D73"}
rng = np.random.default_rng(0)


def save(fig, name):
    FS.text_overlaps(fig, name)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def boot_p_paired(x, y, ratio=True, n=10000):
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    f = (lambda i: np.log(x[i].mean() / y[i].mean())) if ratio else (lambda i: x[i].mean() - y[i].mean())
    bs = np.array([f(rng.integers(0, len(x), len(x))) for _ in range(n)])
    return max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 2 / n)


def group_panel(ax, U, col, ylabel, log=False, pct=True, ylim=None):
    tests = []
    for i, g in enumerate(GROUPS):
        v = U[col][g].to_numpy() * (100 if pct else 1)
        FS.units(ax, i, v, GC[g], s=16, alpha=.6)
        FS.mean_se(ax, i, np.nanmean(v), np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()))
    for a, b in ((0, 1), (1, 2), (0, 2)):
        tests.append((a, b, boot_p_paired(U[col][GROUPS[b]].to_numpy(), U[col][GROUPS[a]].to_numpy(), ratio=True)))
    ax.set_xticks(range(3), [f"{g}" for g in GROUPS]); ax.set_xlim(-.6, 2.6); ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    return tests


def draw_brackets(ax, tests, q, log=False):
    lo, hi = ax.get_ylim()
    for k, ((a, b, _), qq) in enumerate(zip(tests, q)):
        if log:
            y = hi * (1.45 ** (k + 1)); h = y * .05
        else:
            y = hi + (hi - lo) * .09 * (k + 1); h = (hi - lo) * .015
        FS.bracket(ax, a, b, y, FS.stars(qq), h=h)
    ax.set_ylim(lo, (hi * 1.45 ** 4.2) if log else hi + (hi - lo) * .4)


def main():
    R, bx, K, SV = W._load_all()
    real = bx[bx.real].merge(R[["group"]], left_on="cat", right_index=True)
    real["group"] = real.group.astype(str)

    # ---- Fig 1: distance and share of the frame by size group (children) -----------------------------
    U = real.groupby(["unit", "group"]).agg(d=("d", "median"), a=("area", "median"),
                                            n05=("d", lambda s: (s < .5).mean())).unstack()
    nr = real[real.d < .5].groupby(["unit", "group"]).agg(a=("area", "median"), n=("area", "size")).unstack()
    U[("a05", "small")], U[("a05", "medium")], U[("a05", "big")] = (nr["a"][g].where(nr["n"][g] >= 20) for g in GROUPS)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
    t1 = group_panel(axs[0], U, "d", "distance to object (m)\nchild median", pct=False, ylim=(0, 2.4))
    t2 = group_panel(axs[1], U, "a", "share of the frame (%)\nchild median", log=True, ylim=(.5, 20))
    q = FS.bh([p for *_, p in t1 + t2])
    draw_brackets(axs[0], t1, q[:3]); draw_brackets(axs[1], t2, q[3:], log=True)
    axs[0].set_title("Bigger things are farther away…"); axs[1].set_title("…and still fill more of the view")
    for ax in axs:
        ax.set_xlabel("real-world size (THINGSplus thirds)")
    fig.text(.5, -.04, "Dots = 35 children (real objects only); line = mean ± 1 SE. Bootstrap test on the ratio, BH within figure.",
             ha="center", fontsize=8, color=FS.MUTED)
    fig.tight_layout(); save(fig, "fig1_distance_visual_size")

    # ---- Fig 2: near views ------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
    t1 = group_panel(axs[0], U, "n05", "views within 0.5 m (%)", ylim=(0, 45))
    t2 = group_panel(axs[1], U, "a05", "share of the frame (%)\nwhen within 0.5 m", log=True, ylim=(1, 80))
    q = FS.bh([p for *_, p in t1 + t2])
    draw_brackets(axs[0], t1, q[:3]); draw_brackets(axs[1], t2, q[3:], log=True)
    axs[0].set_title("Small things come close more often…"); axs[1].set_title("…but stay small even up close")
    for ax in axs:
        ax.set_xlabel("real-world size (THINGSplus thirds)")
    fig.text(.5, -.04, "Dots = children (right: children with ≥ 20 near views of the group); line = mean ± 1 SE.",
             ha="center", fontsize=8, color=FS.MUTED)
    fig.tight_layout(); save(fig, "fig2_near_views")

    # ---- Fig 3: every category: rated size vs distance and visual size ----------------------------------
    C = pd.read_csv(W.RES / "category_stats_all.csv", index_col=0)
    dep = C.depicted > .5
    lab = ["couch", "bed", "table", "spoon", "cup", "eraser", "bus", "truck", "lion", "cow", "dog"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, col, yl, lg in ((axs[0], "dist_m", "median distance (m)", False), (axs[1], "area_pct", "median share of the frame (%)", True)):
        for g in GROUPS:
            m = (C.group == g)
            ax.scatter(C["size"][m & ~dep], C[col][m & ~dep], s=26, color=GC[g], lw=0, alpha=.85)
            ax.scatter(C["size"][m & dep], C[col][m & dep], s=30, facecolor="white", edgecolor=GC[g], lw=1.4)
        for c in lab:
            if c in C.index:
                ax.annotate(c, (C.at[c, "size"], C.at[c, col]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=FS.MUTED)
        if lg:
            ax.set_yscale("log")
        ax.set_xlabel("real-world size rating (THINGSplus, 0–520)"); ax.set_ylabel(yl)
    S = pd.read_csv(W.RES / "size_correlations.csv")
    r = lambda m: S[(S.boxes == "all formats") & (S.measure == m)].iloc[0]
    for ax, m in ((axs[0], "dist_m"), (axs[1], "area_pct")):
        x = r(m); ax.set_title(f"ρ = {x.rho_size:.2f} [{x.lo:.2f}, {x.hi:.2f}], 150 categories")
    h = [Line2D([], [], marker="o", ls="", color=GC[g], label=f"{g}") for g in GROUPS] + \
        [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=FS.MUTED, label="mostly depicted (> 50%)")]
    axs[1].legend(handles=h, loc="lower right", fontsize=8)
    fig.text(.5, -.03, "Each dot is a category (all formats); open dots are categories seen mostly as toys, pictures or screens.",
             ha="center", fontsize=8, color=FS.MUTED)
    fig.tight_layout(); save(fig, "fig3_categories")

    # ---- Fig 4: depiction of vehicles and animals ---------------------------------------------------------
    V = pd.read_csv(W.RES / "depicted_vehicles_animals.csv", index_col=0).sort_values("depicted")
    fig, ax = plt.subplots(figsize=(6.2, 6))
    y = np.arange(len(V))
    for i, (c, rr) in enumerate(V.iterrows()):
        ax.plot([0, 100 * rr.depicted], [i, i], color=FS.FAINT, lw=1.5, zorder=1)
        ax.scatter(100 * rr.depicted, i, s=40, color=GC[rr.group], zorder=3)
        ax.text(101.5, i, f"{rr.dist_m:.2f} m, {rr.area_pct:.1f}%", va="center", fontsize=7.5, color=FS.MUTED)
    ax.set_yticks(y, [f"{c} ({d})" for c, d in zip(V.index, V.domain)]); ax.set_xlim(0, 125); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("boxes that are depictions (%)\n(toy, picture, drawing, screen, ...)")
    ax.set_title("Vehicles and wild / farm animals are seen as depictions")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GC[g], label=g) for g in GROUPS], title="real-world size",
              loc="upper center", fontsize=8, title_fontsize=8, bbox_to_anchor=(.45, -.13), ncol=3)
    fig.text(.5, -.1, "Text = median distance and share of the frame (all formats). Small-object third: 0.76 m, 1.0%.",
             ha="center", fontsize=8, color=FS.MUTED)
    fig.tight_layout(); save(fig, "fig4_depictions")

    # ---- Fig 5: RDM ordered by size, and embedding distance vs size difference ----------------------------
    cats = sorted(R.index)
    good, M = W._mats(R, bx, K, SV, np.ones(len(K), bool), np.ones(len(bx), bool), cats)
    o = np.argsort(R.loc[good, "size"].to_numpy())
    D = M["D"][np.ix_(o, o)]
    fig = plt.figure(figsize=(10, 4.4))
    ax0 = fig.add_axes([.06, .1, .34, .74]); ax1 = fig.add_axes([.6, .14, .36, .7])
    iu = np.triu_indices(len(D), 1); v = D[iu]
    im = ax0.imshow(D, cmap="Blues_r", vmin=np.percentile(v, 2), vmax=np.percentile(v, 98))
    ax0.set_xticks([]); ax0.set_yticks([]); ax0.set_title("DINOv3 RDM, 150 categories\nordered by real-world size")
    ax0.set_xlabel("small  →  big"); ax0.set_ylabel("small  →  big")
    sz = R.loc[good, "size"].to_numpy()[o]
    cb = fig.colorbar(im, ax=ax0, fraction=.04, pad=.12, location="left"); cb.set_label("embedding distance (dark = similar)", fontsize=8)
    sd = M["SZ"][np.ix_(o, o)][iu]; bins = pd.qcut(sd, 10, labels=False)
    mm = pd.Series(v).groupby(bins).mean(); xm = pd.Series(sd).groupby(bins).mean()
    se = pd.Series(v).groupby(bins).sem()
    ax1.errorbar(xm, mm, yerr=se, fmt="-o", color=FS.DS_COLOR["bv"], ms=6, lw=1.5, capsize=3)
    ax1.set_xlabel("difference in real-world size rating (decile means)"); ax1.set_ylabel("mean embedding distance")
    T = pd.read_csv(W.RES / "rdm_size_controls.csv").set_index("slice")
    a = T.loc["all"]
    ax1.set_title(f"Similar size → similar embeddings\nρ = {a.rho_size:.2f} [{a.lo0:.2f}, {a.hi0:.2f}]; with controls {a.rho_partial_all:.2f} [{a.lo:.2f}, {a.hi:.2f}]")
    fig.text(.5, -.04, f"{len(good)} categories, all formats, mean of L2-normalized DINOv3 vectors; 11,175 category pairs in 10 equal bins (±1 SE over pairs; pairs share categories, so SEs are optimistic).\n"
             "Controls: visual size, distance, animacy, semantic domain.", ha="center", fontsize=8, color=FS.MUTED)
    save(fig, "fig5_rdm_size")

    # ---- Fig 6: robustness: slices and children ----------------------------------------------------------
    order = ["all", "real", "far half", "near half", "small on screen", "large on screen", "younger", "older"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axs[0]
    for i, s in enumerate(order):
        r_ = T.loc[s]
        ax.errorbar(i - .12, r_.rho_size, yerr=(r_.hi0 - r_.lo0) / 3.92, fmt="o", color=FS.MUTED, ms=6, capsize=3)
        ax.errorbar(i + .12, r_.rho_partial_all, yerr=(r_.hi - r_.lo) / 3.92, fmt="o", color=FS.DS_COLOR["bv"], ms=7, capsize=3)
        ax.errorbar(i + .3, r_.rho_within_domain, yerr=(r_.hi_w - r_.lo_w) / 3.92, fmt="o", mfc="white", color=FS.DS_COLOR["bv"], ms=6, capsize=3)
    ax.axhline(0, color=FS.BASELINE, lw=.8)
    ax.set_xticks(range(len(order)), [FS.wrap_label(s, 9) for s in order], fontsize=8)
    ax.set_ylabel("Spearman ρ: RDM ~ size difference")
    ax.set_title("Holds in every slice of the detections")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=FS.MUTED, label="no controls"),
                       Line2D([], [], marker="o", ls="", color=FS.DS_COLOR["bv"], label="controls: visual size, distance, animacy, domain"),
                       Line2D([], [], marker="o", ls="", mfc="white", color=FS.DS_COLOR["bv"], label="pairs within a domain (visual size, distance)")],
              loc="upper right", fontsize=7.5)
    ax.set_ylim(-.08, .55)
    rows = []                                                  # per child (anonymous; same rule as realworld_size.claims)
    for unit in sorted(K.unit.unique()):
        g_, M_ = W._mats(R, bx, K, SV, (K.unit == unit).to_numpy(), (bx.unit == unit).to_numpy(), cats)
        if len(g_) >= 30:
            ix = np.arange(len(g_)); rows.append(dict(rho=W._rho(M_, ix, False), rho_partial=W._rho(M_, ix)))
    pc = pd.DataFrame(rows)
    ax = axs[1]
    for i, (col, lab_) in enumerate((("rho", "no controls"), ("rho_partial", "controls"))):
        FS.units(ax, i, pc[col], FS.DS_COLOR["bv"] if i else FS.MUTED, s=18, alpha=.6)
        FS.mean_se(ax, i, pc[col].mean(), pc[col].sem())
    ax.axhline(0, color=FS.BASELINE, lw=.8); ax.set_xticks([0, 1], ["no controls", "controls"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(-.08, .55)
    ax.set_title(f"Every child ({len(pc)} with ≥ 30 categories)"); ax.set_ylabel("Spearman ρ, one child's RDM")
    fig.text(.5, -.04, "Left: ±1 SE (bootstrap over categories, 2,000 draws; CI / 3.92). Near / far, large / small: within-category median splits; "
             "younger / older: split at 17.3 months.\nFar − near (controls) = .07 [.02, .12]; small − large on screen .03 [−.02, .08]; "
             "older − younger −.01 [−.04, .02]. Right: dots = children, line = mean ± 1 SE.", ha="center", fontsize=8, color=FS.MUTED)
    fig.tight_layout(); save(fig, "fig6_robustness")

    # ---- Fig 7: age ---------------------------------------------------------------------------------------
    real["age_bin"] = (np.floor(real.age_months / 4) * 4 + 2)
    A = real.groupby(["unit", "age_bin", "group"]).agg(d=("d", "median"), a=("area", "median"), n=("d", "size")).reset_index()
    A = A[A.n >= 50]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, col, yl, sc in ((axs[0], "d", "distance (m)", 1), (axs[1], "a", "share of the frame (%)", 100)):
        for g in GROUPS:
            q = A[A.group == g].groupby("age_bin")[col].agg(["mean", "sem", "size"]); q = q[q["size"] >= 5]
            ax.errorbar(q.index, sc * q["mean"], yerr=sc * q["sem"], fmt="-o", color=GC[g], ms=5, lw=1.5, capsize=2, label=g)
        ax.set_xlabel("age (months, 4-month bins)"); ax.set_ylabel(yl)
    axs[1].set_yscale("log"); axs[0].set_ylim(0, 2.5)
    axs[0].legend(title="real-world size", fontsize=8, title_fontsize=8, loc="upper left", ncol=3)
    axs[0].set_title("No change with age in distance…"); axs[1].set_title("…or in visual size")
    Dv = pd.read_csv(W.RES / "claims.csv"); Dv = Dv[Dv.claim.str.startswith("age:")]
    parts = [f"{c.split(': ')[1].replace(', % per year', '')}: {e:+.1f}% [{l:+.1f}, {h:+.1f}]" for c, e, l, h in zip(Dv.claim, Dv.est, Dv.lo, Dv.hi)]
    txt = "; ".join(parts[:3]) + "\n" + "; ".join(parts[3:])
    fig.text(.5, -.12, "Mean over children ± 1 SE (child × bin medians, ≥ 50 boxes; bins with ≥ 5 children). Within-child change per year, mixed model:\n" + txt,
             ha="center", fontsize=7.5, color=FS.MUTED, wrap=True)
    fig.tight_layout(); save(fig, "fig7_age")
    print("figures in", OUT)


if __name__ == "__main__":
    main()
