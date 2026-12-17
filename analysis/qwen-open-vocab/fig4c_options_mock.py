#!/usr/bin/env python3
"""Mock (2026-11-30): two candidate visuals for Fig. 4C (overall domain clustering), at panel size.
 1 dot plot: Delta/SD +-1 SE per dataset, grouped (children's views / adults' views / curated), reference line at
   BabyView all formats.
 2 differences: each BabyView version minus each other dataset, 95% bootstrap CI, zero line.
All formats and real only: structure_150 differences.csv (150 categories). Depicted only: computed here on the 132
categories with >= 30 depicted exemplars, every dataset on those same categories, same 2,000 within-domain bootstrap
draws for all; BH over the four comparisons.
Outputs: results/structure_150/mock_fig4c_options.{pdf,png}, mock_fig4c_depicted_differences.csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fig4_v3_mock as V3
import data_driven_clusters as DD
import domainwise_versions as DV

F, Q, M, INK, MUTED = V3.F, V3.Q, V3.M, V3.INK, V3.MUTED
OUT = V3.OUT; COL, NM = V3.COL, V3.NM
BOT = V3.BOT


def depicted_diffs():
    T = Q.tables()
    z = np.load(M.HERE / f"out/crossdataset_renamed{F._T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    Sa, Sr, na, nr, _ = DV.pooled("open_renamed", DD.CATS)
    Vv = DV.versions(Sa, Sr, na, nr)
    sub = [c for c, a, r in zip(DD.CATS, na, nr) if a - r >= V3.MIN_DEP]
    R = {k: Q.rdm(T[k], sub) for k in BOT}
    R["bv_depicted"] = Q.rdm(pd.DataFrame(Vv["bv_depicted"], index=DD.CATS), sub)
    th = pd.read_csv(M.HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis
    g = th.reindex(sub).fillna("none").values
    rng = np.random.default_rng(0)
    B = [np.concatenate([rng.choice(np.flatnonzero(g == s), (g == s).sum()) for s in np.unique(g)]) for _ in range(10000)]
    pt = {k: DD.dsd(R[k], g) for k in R}; bs = {k: np.array([DD.dsd(R[k], g, ix) for ix in B]) for k in R}
    rows = []
    for o in BOT:
        x = bs["bv_depicted"] - bs[o]
        rows.append(dict(version="bv_depicted", vs=o, n=len(sub), diff=pt["bv_depicted"] - pt[o], lo=np.percentile(x, 2.5),
                         hi=np.percentile(x, 97.5), p=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x)),
                         dsd_dep=pt["bv_depicted"], dsd_other=pt[o]))
    d = pd.DataFrame(rows); d["q"] = DV.bh(d.p)
    d.to_csv(OUT / "mock_fig4c_depicted_differences.csv", index=False)
    return d


def main():
    F.style()
    num = pd.read_csv(OUT / "mock_fig4_v3_numbers.csv", index_col=0)
    Dif = pd.read_csv(OUT / "differences.csv"); Dif = Dif[(Dif.grouping == "THINGS-27 domains") & (Dif.group == "ALL")]
    dd = depicted_diffs(); print(dd.round(3).to_string(index=False))
    Dif = pd.concat([Dif, dd], ignore_index=True)

    fig = plt.figure(figsize=(7.0, 2.6))
    # ---- option 1: dot plot
    ax = fig.add_axes([0.20, 0.17, 0.27, 0.66])
    rows = [("bv_all", "bv"), ("bv_real", "bv_real"), ("bv_depicted", "bv_depicted"), None, ("vedb", "vedb"), None,
            ("lvis", "lvis"), ("things", "things"), ("imagenet", "imagenet")]
    y = 0; ys, labs = [], []
    for r in rows:
        if r is None:
            y += 0.6; continue
        key, ck = r; e = num.loc[key]
        ax.errorbar(e.delta_sd, y, xerr=e.se, fmt="o", ms=5, color=COL[ck], ecolor=COL[ck], elinewidth=1.4, capsize=0)
        ys.append(y); labs.append((NM[ck] + (f" ({int(e.n)})" if key == "bv_depicted" else ""), COL[ck])); y += 1
    ax.axvline(num.loc["bv_all", "delta_sd"], color=COL["bv"], lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_yticks(ys, [l for l, _ in labs], fontsize=6.5); ax.invert_yaxis()
    for t_, (_, c) in zip(ax.get_yticklabels(), labs):
        t_.set_color(c); t_.set_fontweight("bold")
    ax.set_xlim(0.85, 1.6); ax.set_xlabel("clustering (Δ/SD, ±1 SE)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.9", lw=0.5); ax.set_axisbelow(True)
    for yy, t in ((-0.9, "children's views"), (3.1, "adults' views"), (4.7, "curated")):
        pass
    fig.text(0.02, 0.99, "Option 1: values", fontsize=8.5, fontweight="bold", va="top")

    # ---- option 2: differences
    ax2 = fig.add_axes([0.62, 0.17, 0.36, 0.66])
    vers = [("bv_all", "bv", "all formats"), ("bv_real", "bv_real", "real only"), ("bv_depicted", "bv_depicted", "depicted only")]
    off = {"bv_all": -0.22, "bv_real": 0, "bv_depicted": 0.22}
    for i, o in enumerate(BOT):
        for v, ck, _ in vers:
            r = Dif[(Dif.version == v) & (Dif.vs == o)].iloc[0]
            ax2.errorbar(r["diff"], i + off[v], xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=4.2,
                         color=COL[ck], ecolor=COL[ck], elinewidth=1.2, capsize=0,
                         mfc=COL[ck] if r.q < .05 else "white", mew=1.1)
    ax2.axvline(0, color=INK, lw=0.7)
    ax2.set_yticks(range(4), ["vs " + NM[o] for o in BOT], fontsize=6.8); ax2.invert_yaxis()
    for t_, o in zip(ax2.get_yticklabels(), BOT):
        t_.set_color(COL[o]); t_.set_fontweight("bold")
    ax2.tick_params(axis="y", length=0); ax2.tick_params(axis="x", labelsize=6.5)
    ax2.set_xlabel("BabyView − other dataset (Δ/SD, 95% CI)", fontsize=7)
    ax2.grid(axis="x", color="0.9", lw=0.5); ax2.set_axisbelow(True)
    lo, hi = ax2.get_xlim(); m = max(abs(lo), abs(hi)); ax2.set_xlim(-m, m)
    ax2.set_ylim(3.95, -0.45)
    ax2.text(m * 0.97, 3.8, "BabyView groups more →", ha="right", va="center", fontsize=6, color=MUTED)
    ax2.text(-m * 0.97, 3.8, "← less", ha="left", va="center", fontsize=6, color=MUTED)
    h = [plt.Line2D([], [], marker="o", ls="", color=COL[ck], ms=4.5, label=lab) for _, ck, lab in vers]
    ax2.legend(handles=h + [plt.Line2D([], [], marker="o", ls="", color=MUTED, mfc="white", ms=4.5, label="open: n.s.")],
               loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=6, frameon=False, handletextpad=0.1,
               columnspacing=0.8, borderaxespad=0.2)
    fig.text(0.50, 0.99, "Option 2: differences from BabyView", fontsize=8.5, fontweight="bold", va="top")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"mock_fig4c_options.{ext}", dpi=300)


if __name__ == "__main__":
    main()
