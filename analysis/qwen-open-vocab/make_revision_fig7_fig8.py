#!/usr/bin/env python3
"""Revision Figs. 7 and 8 (reduced versions, 2026-11-20).

Fig. 7  RDMs of individual children on the main set (data/included_categories_qwen_core.txt, 152; 2026-11-22): every child
        with >= MIN_N boxes in >= MIN_COVER of the main-set categories. Same categories and order in every RDM (BabyView
        pooled order); a child's categories with fewer boxes are gray and left out of that child's statistics; percentile
        color within each RDM. Stats: pairwise Spearman between children's RDMs (on the categories both have), each
        child vs the pooled BabyView and THINGS RDMs, and each child's Delta/SD vs THINGS on the child's categories
        (within-domain category bootstrap, BH across children).
Fig. 8  Object size with age only: child-month median object size (frame share), each child's frame-weighted trend,
        and the frame-weighted within-child mixed-model slope from scene_within_child_density.py.

  python make_revision_fig7_fig8.py                       # CDI domains
  QOV_DOMAINS=things27 python make_revision_fig7_fig8.py  # THINGS-27 domains
Outputs: figures/manuscript[_things27]/fig7_top_children_rdms.*, fig8_size_with_age.* (+ copies in the private
manuscript draft folder), results/open_renamed[_things27]/top_children_*.csv
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import make_manuscript_figures as M

Q, FS, ts = M.Q, M.FS, M.ts
MIN_N, MIN_COVER, N_BOOT = 5, 0.90, 10000   # >= 5 boxes per category; children with >= 90% of the main set


def fig7_top_children():
    T = Q.tables(); TH = T["things"]; MAIN = list(Q.CORE); order = Q._rdm_order(T)
    z = np.load(M.PRIV / f"open_renamed{M._T}/sums_dinov3.npz", allow_pickle=True)
    subj, cats = list(z["subjects"]), list(z["categories"]); S, N = z["sum_all"], z["n_all"]
    ft = pd.read_csv(M.PRIV / f"open_renamed{M._T}/frames_total.csv").set_index("subject").frames
    cs_all = [c for c in order if c in MAIN]                    # the main set, BabyView pooled order
    have = {s: [c for c in cs_all if N[subj.index(s), cats.index(c)] >= MIN_N] for s in subj}
    kids = sorted([s for s in subj if len(have[s]) >= MIN_COVER * len(cs_all)], key=lambda s_: -ft[s_])
    print(f"{len(kids)} children have >= {MIN_N} boxes in >= {MIN_COVER:.0%} of the {len(cs_all)} main-set categories")

    def child_means(s, cs):
        i = subj.index(s); ix = [cats.index(c) for c in cs]
        return pd.DataFrame(S[i, ix] / N[i, ix, None], index=cs)
    iu = lambda n: np.triu_indices(n, 1)
    R = {s: Q.rdm(child_means(s, have[s]), have[s]) for s in kids}       # each child on the categories they have
    pairs = []
    for k, a in enumerate(kids):
        for b in kids[k + 1:]:
            cs = [c for c in have[a] if c in set(have[b])]
            pairs.append(dict(a=a, b=b, categories=len(cs), spearman=spearmanr(Q.rdm(child_means(a, cs), cs)[iu(len(cs))],
                                                                                Q.rdm(child_means(b, cs), cs)[iu(len(cs))]).statistic))
    pairs = pd.DataFrame(pairs)
    rng = np.random.default_rng(0); rows = []
    for s in kids:
        cs = have[s]; Rc, Rb, Rt = R[s], Q.rdm(T["bv"], cs), Q.rdm(TH, cs)
        i_ = subj.index(s); ix_ = [cats.index(c) for c in cs]                # pooled RDM of the other children (2026-12-18)
        Ro = Q.rdm(pd.DataFrame((S[:, ix_].sum(0) - S[i_, ix_]) / (N[:, ix_].sum(0) - N[i_, ix_])[:, None], index=cs), cs)
        dr = M.strat_draws(cs, N_BOOT, rng)
        bs = np.array([M.domain_stats(Rc, cs, idx=ix) - M.domain_stats(Rt, cs, idx=ix) for ix in dr])
        rows.append(dict(subject=s, frames=int(ft[s]), categories=len(cs),
                         rho_pooled_bv=spearmanr(Rc[iu(len(cs))], Rb[iu(len(cs))]).statistic,
                         rho_others_bv=spearmanr(Rc[iu(len(cs))], Ro[iu(len(cs))]).statistic,
                         rho_things=spearmanr(Rc[iu(len(cs))], Rt[iu(len(cs))]).statistic,
                         child_dsd=M.domain_stats(Rc, cs), things_dsd=M.domain_stats(Rt, cs),
                         diff=M.domain_stats(Rc, cs) - M.domain_stats(Rt, cs), se=bs.std(ddof=1),
                         p_boot=max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 2 / len(bs))))
    r = pd.DataFrame(rows); r["q_bh"] = FS.bh(r.p_boot)
    res = M.RES_ / f"open_renamed{M._T}"
    r.to_csv(res / "top_children_rdm_stats.csv", index=False); pairs.to_csv(res / "top_children_rdm_pairs.csv", index=False)
    pd.DataFrame({"category": cs_all, **{s: [c in set(have[s]) for c in cs_all] for s in kids}}).to_csv(
        res / "top_children_categories.csv", index=False)
    print(r.round(3).to_string())
    print(f"pairs {len(pairs)}: mean rho {pairs.spearman.mean():.3f} (range {pairs.spearman.min():.3f}-{pairs.spearman.max():.3f}); "
          f"child vs pooled BV mean {r.rho_pooled_bv.mean():.3f}; vs the other children's pooled {r.rho_others_bv.mean():.3f}; child vs THINGS mean {r.rho_things.mean():.3f}; "
          f"child > THINGS {(r['diff'] > 0).sum()}/{len(r)}, q<.05 {((r.q_bh < .05) & (r['diff'] > 0)).sum()}; "
          f"child mean {r.child_dsd.mean():.3f} +- {r.child_dsd.std(ddof=1) / np.sqrt(len(r)):.3f}, "
          f"THINGS on the same categories mean {r.things_dsd.mean():.3f}; categories per child {r.categories.min()}-{r.categories.max()}")
    FS.dump("fig7_children_rdm_stats", r, private=True); FS.dump("fig7_children_rdm_pairs", pairs, private=True)
    cs = cs_all
    full = {}
    for s in kids:                                                # child's RDM in the main-set order, missing = NaN
        Dm = np.full((len(cs), len(cs)), np.nan); ix = [cs.index(c) for c in have[s]]
        Dm[np.ix_(ix, ix)] = R[s]; full[s] = Dm
    ncol = 6; nrow = int(np.ceil(len(kids) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(ts.SLIDE_W, ts.SLIDE_W * nrow / ncol * 1.08))
    doms = [Q.DDOM[c] for c in cs]; starts = [0] + [q for q in range(1, len(cs)) if doms[q] != doms[q - 1]]
    for ax in axs.flat:
        ax.axis("off")
    for k, (ax, s) in enumerate(zip(axs.flat, kids), 1):
        D = full[s]; iu_ = np.triu_indices(len(D), 1); v = np.sort(D[iu_][~np.isnan(D[iu_])])
        P = np.where(np.isnan(D), np.nan, np.searchsorted(v, np.nan_to_num(D)) / len(v)); np.fill_diagonal(P, 0)
        cm = plt.get_cmap("viridis").copy(); cm.set_bad("#d9d9d9")             # gray = fewer than MIN_N boxes
        ax.imshow(np.ma.masked_invalid(P), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        Q._blocks(ax, starts, lw=0.5)
        ax.set_title(f"child {k} · {ft[s] / 1000:.0f}k frames", fontsize=9, pad=3)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.08, hspace=0.22)
    M.save(fig, "fig7_top_children_rdms", scale=1.0)
    return r, pairs


def fig8_size_with_age():
    import scene_within_child_density as W
    W.D = M.PRIV / "bv_vedb_renamed"                     # renamed labels; size does not depend on the domain scheme
    W.RES = M.RES_ / "bv_vedb_renamed"
    fr = pd.read_csv(W.D / "frames.csv.gz", dtype={"unit": str})
    fr["dep_share"] = fr.n_depicted / fr.n_obj.clip(lower=1)
    cmo = W.child_months(fr[fr.dataset == "bv"]); m = "median_area"
    vedb = fr[fr.dataset == "vedb"].groupby("unit")[m].mean().mean()
    r = W.fit_measure(cmo, m, "frame weights")
    res = pd.read_csv(W.RES / "scene_statistics_within_child_density.csv")
    q = res[(res.fit == "frame weights") & (res.measure == m)].q_within.iloc[0]   # BH across the scene measures
    fmax = cmo.frames.max()
    FS.dump("fig8_size_with_age", cmo[["unit", "month", m, "frames"]].assign(within_child_slope_per_year=r["within_per_year"],
            model_mean=r["mean"], vedb_mean=vedb, q=q), private=True)
    fig, ax = plt.subplots(figsize=(ts.SLIDE_W * 0.55, ts.SLIDE_H * 0.85))
    tr = W.child_trends(cmo, m)
    ax.scatter(cmo.month, 100 * cmo[m], s=6 + 80 * cmo.frames / fmax, color=W.C_BV, alpha=.28, lw=0)
    for u, x in tr.items():
        b1, b0 = np.polyfit(x.month, x[m], 1, w=np.sqrt(x[m + "__n"]))
        xs = np.array([x.month.min(), x.month.max()])
        ax.plot(xs, 100 * (b0 + b1 * xs), color=W.C_BV, alpha=.45, lw=1)
    xs = np.linspace(cmo.month.min(), cmo.month.max(), 50)
    ax.plot(xs, 100 * (r["mean"] + r["within_per_year"] / 12 * (xs - cmo.month.mean())), color="#0d366b", lw=3)
    ax.axhline(100 * vedb, color=W.C_VEDB, lw=1.8)
    ax.text(xs[-1], 100 * vedb, " adults (VEDB)", color=W.C_VEDB, va="bottom", ha="right", fontsize=10)
    ax.set_xlabel("age (months)"); ax.set_ylabel("median object size (% of frame)")
    ax.set_title(f"within-child slope {100 * r['within_per_year']:+.1f} points / year "
                 f"({r['pct_change_per_year']:+.0%}), {FS.stars(q)}", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    for f in (500, 2500, 10000):
        ax.scatter([], [], s=6 + 80 * f / fmax, color=W.C_BV, alpha=.5, lw=0, label=f"{f:,} frames")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    M.save(fig, "fig8_size_with_age", scale=1.0)
    print(f"size: {cmo.unit.nunique()} children, {len(cmo)} child-months, slope {r['within_per_year']:.4f}/yr "
          f"({r['pct_change_per_year']:+.1%}), q {q:.2g}; children with trend lines {len(tr)}")


if __name__ == "__main__":
    fig7_top_children()
    fig8_size_with_age()
