#!/usr/bin/env python3
"""Main Fig. 4 (2026-11-30; the 150-category comparison is Fig. 5, fig4_structure.py): BabyView RDMs over every
open-vocabulary category with >= 30 depicted exemplars (592): all formats, real only (2026-12-09; categories with >= 30
real exemplars, 507, others gray) and depicted only (toys, pictures, screens), in the same order (THINGS-27 domain; "other" split for display by Qwen's hierarchy; average linkage within blocks on
the all-format RDM). Same measure as Fig. 5. Each THINGS-27 domain's clustering (Delta/SD) in both, with a
label-permutation test (2,000 shuffles, BH within each version); Spearman rho between the two RDMs.
Outputs: main_fig_breadth (make_main_figures.save), results/structure_150/fig_breadth_clustering.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python fig4_breadth.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

import si_rdm_all_categories as SI
import fig4_structure as G
import domainwise_versions as DV
import body_parts as BP
from scipy.stats import spearmanr

F, Q, FS, M, DC, DL, MUTED = SI.F, SI.Q, SI.FS, SI.M, SI.DC, SI.DL, SI.MUTED
OUT = M.HERE / "results" / "structure_150"
OC, OT = SI.OTHER_COL, "#9C8B66"
MIN_REAL = 30
PANELS = ("all", "depicted")   # 2026-12-11: Supplemental Fig A12 (all formats and depicted only); any of ("all", "real", "depicted")


def main():
    F.style()
    s = np.load(M.HERE / "out/private/open_renamed/sums_dinov3.npz", allow_pickle=True)
    cats = list(s["categories"])
    Sa, Sr = s["sum_all"].astype(float).sum(0), s["sum_real"].astype(float).sum(0)
    na, nr = s["n_all"].sum(0), s["n_real"].sum(0); nd = na - nr
    keep = (nd >= 30) & np.array(BP.drop_body_parts(cats))   # both panels on the same categories: >= 30 depicted exemplars; no body parts (2026-12-18)
    cats = [c for c, k in zip(cats, keep) if k]; Sa, Sr, na, nr, nd = Sa[keep], Sr[keep], na[keep], nr[keep], nd[keep]
    Da = Q.rdm(pd.DataFrame(Sa / np.maximum(na, 1)[:, None], index=cats), cats)
    keep = np.ones(len(cats), bool); dc = cats
    Dd_sub = Q.rdm(pd.DataFrame((Sa - Sr)[keep] / nd[keep][:, None], index=dc), dc)
    kr = nr >= MIN_REAL; rc = [c for c, k in zip(cats, kr) if k]           # real only: >= 30 real exemplars (gray otherwise)
    Dr_sub = Q.rdm(pd.DataFrame(Sr[kr] / nr[kr][:, None], index=rc), rc)
    dom = {c: Q.DDOM.get(c, "other") for c in cats}
    qd = pd.read_csv(M.HERE / "out/private/open_renamed/categories.csv", index_col=0).domain
    disp = {c: (dom[c] if dom[c] != "other" else "other:" + SI.OTHER_SUB.get(qd.get(c, ""), "misc.")) for c in cats}
    mains = [d for d in FS.DOMAIN_ORDER if d in set(dom.values()) and d not in ("other", "people")] + ["people"]
    dorder = mains + ["other:" + x for x in SI.OTHER_ORDER if "other:" + x in set(disp.values())]
    order = []
    for d in dorder:
        ix = [i for i, c in enumerate(cats) if disp[c] == d]
        if len(ix) > 2:
            ix = [ix[j] for j in leaves_list(linkage(squareform(Da[np.ix_(ix, ix)], checks=False), "average"))]
        order += ix
    oc = [cats[i] for i in order]; n = len(oc)
    A = Da[np.ix_(order, order)]
    pos = {c: i for i, c in enumerate(dc)}; Dd = np.full((n, n), np.nan)
    have = np.array([c in pos for c in oc]); hi = np.flatnonzero(have); src = [pos[oc[i]] for i in hi]
    Dd[np.ix_(hi, hi)] = Dd_sub[np.ix_(src, src)]
    posr = {c: i for i, c in enumerate(rc)}; Dr = np.full((n, n), np.nan)
    hr = np.flatnonzero([c in posr for c in oc]); srr = [posr[oc[i]] for i in hr]
    Dr[np.ix_(hr, hr)] = Dr_sub[np.ix_(srr, srr)]
    dsp = np.array([disp[c] for c in oc]); nb = na[order]
    starts = [0] + [i for i in range(1, n) if dsp[i] != dsp[i - 1]]; ends = starts[1:] + [n]; uds = [dsp[a] for a in starts]
    col = lambda d: OC if d.startswith("other:") else DC.get(d, OC)  # noqa: E731
    tcol = lambda d: OT if d.startswith("other:") else DC.get(d, OC)  # noqa: E731

    k_ = len(PANELS); LAB, GAP = 1.05, 0.12
    if k_ == 1:
        RL, S = 1.0, 4.1; W = LAB + S + RL
    else:
        W, RL = 7.0, 0.72; S = (W - LAB - RL - (k_ - 1) * GAP) / k_
    Y0 = 0.50; H = Y0 + S + 0.62
    fig = plt.figure(figsize=(W, H)); fx = lambda x: x / W; fy = lambda y: 1 - y / H  # noqa: E731
    vir = plt.get_cmap("viridis").copy(); vir.set_bad("#E6E6E6")
    strip = ListedColormap([col(d) for d in uds]); sid = np.repeat(np.arange(len(uds)), np.diff(starts + [n]))
    pan = {"all": (A, "All formats", F.C["bv"], "toys, pictures, screens, real objects"),
           "real": (Dr, "Real only", "#8DB3E2", f"real objects ({len(hr)}; gray: < {MIN_REAL})"),
           "depicted": (Dd, "Depicted only", "#7B4FA0", "toys, pictures and screens")}
    for j, (Dm, title, tc, sub) in enumerate([pan[k] for k in PANELS]):
        x0 = LAB + j * (S + GAP)
        ax = fig.add_axes([fx(x0), fy(Y0 + S), fx(S), S / H])
        ax.imshow(np.ma.masked_invalid(G.pctn(Dm)), cmap=vir, vmin=0, vmax=1, interpolation="nearest")
        for a in starts[1:]:
            ax.axhline(a - .5, color="white", lw=0.3); ax.axvline(a - .5, color="white", lw=0.3)
        for a, b, d in zip(starts, ends, uds):
            ax.add_patch(plt.Rectangle((a - .5, a - .5), b - a, b - a, fill=False, ec=col(d), lw=0.9 if not d.startswith("other:") else 0.6))
        ax.axis("off")
        st = fig.add_axes([fx(x0), fy(Y0 - 0.02), fx(S), 0.06 / H])
        st.imshow(sid[None, :], cmap=strip, aspect="auto", vmin=-.5, vmax=len(uds) - .5, interpolation="nearest"); st.axis("off")
        fig.text(fx(x0), fy(Y0 - 0.25), f"BabyView, {title.lower()}", fontsize=8, fontweight="bold", color=tc, va="bottom")
        fig.text(fx(x0), fy(Y0 - 0.10), sub, fontsize=6.3, color=MUTED, va="bottom")
    sl = fig.add_axes([fx(LAB - 0.08), fy(Y0 + S), fx(0.06), S / H])
    sl.imshow(sid[:, None], cmap=strip, aspect="auto", vmin=-.5, vmax=len(uds) - .5, interpolation="nearest"); sl.axis("off")
    yl_ = np.array([Y0 + S * ((a + b) / 2) / n for a, b in zip(starts, ends)])
    for _ in range(200):
        mv = False
        for j in range(1, len(yl_)):
            if yl_[j] - yl_[j - 1] < 0.095:
                d_ = (0.095 - (yl_[j] - yl_[j - 1])) / 2; yl_[j - 1] -= d_; yl_[j] += d_; mv = True
        if not mv:
            break
    for (a, b, d), yy in zip(zip(starts, ends, uds), yl_):
        nm = d.split(":", 1)[1] if d.startswith("other:") else DL.get(d, d)
        fig.text(fx(LAB - 0.12), fy(yy), f"{nm} ({b - a})", ha="right", va="center",
                 fontsize=5.6 if d.startswith("other:") else 6.2, color=tcol(d), fontweight="bold",
                 style="italic" if d.startswith("other:") else "normal")
    no = int(sum(x.startswith("other") for x in dsp)); ya = Y0 + S * (n - no) / n; yb = Y0 + S
    fig.add_artist(plt.Line2D([fx(0.13), fx(0.09), fx(0.09), fx(0.13)], [fy(ya + .01), fy(ya + .01), fy(yb - .01), fy(yb - .01)], color=OT, lw=0.6))
    fig.text(fx(0.05), fy((ya + yb) / 2), f"other ({no})", rotation=90, ha="center", va="center", fontsize=6.2, color=OT, fontweight="bold")
    # example categories at the right of the depicted panel
    xr = LAB + k_ * S + (k_ - 1) * GAP; lab = []
    for a, b, d in zip(starts, ends, uds):
        k = max(1, int(round((b - a) / 30)))
        for i in sorted([i for i in range(a, b) if have[i]], key=lambda i: -nd[order][i])[:k]:
            lab.append((i, oc[i], tcol(d)))
    lab.sort(); ys = np.array([Y0 + S * (i + .5) / n for i, _, _ in lab]); gap = 0.078
    for _ in range(300):
        mv = False
        for j in range(1, len(ys)):
            if ys[j] - ys[j - 1] < gap:
                d_ = (gap - (ys[j] - ys[j - 1])) / 2; ys[j - 1] -= d_; ys[j] += d_; mv = True
        ys = np.clip(ys, Y0, Y0 + S)
        if not mv:
            break
    for (i, c, cc), yl in zip(lab, ys):
        y_ = Y0 + S * (i + .5) / n
        fig.add_artist(plt.Line2D([fx(xr + .02), fx(xr + .08), fx(xr + .13)], [fy(y_), fy(y_), fy(yl)], color="0.6", lw=0.4))
        fig.text(fx(xr + .15), fy(yl), c, fontsize=5.3, color=cc, va="center")
    cb_ax = fig.add_axes([fx((LAB + S / 2 if k_ == 1 else LAB + S + GAP / 2) - 0.8), fy(Y0 + S + 0.30), fx(1.6), 0.06 / H])
    cb = fig.colorbar(ScalarMappable(Normalize(0, 100), "viridis"), cax=cb_ax, orientation="horizontal")
    cb.set_ticks([0, 50, 100]); cb.ax.tick_params(labelsize=6, length=2, pad=1); cb.outline.set_visible(False)
    cb.ax.text(-0.03, 0.5, "most similar", transform=cb.ax.transAxes, ha="right", va="center", fontsize=6)
    cb.ax.text(1.03, 0.5, "least similar", transform=cb.ax.transAxes, ha="left", va="center", fontsize=6)
    cb.set_label("distance (percentile)", fontsize=6, color=MUTED, labelpad=1)
    if k_ == 1:
        fig.text(fx(xr), fy(Y0 - 0.10), f"{n} categories with enough exemplars", fontsize=6.3,
                 color=MUTED, va="bottom", ha="right")
    else:
        fig.text(fx(xr), fy(Y0 + S + 0.30), ("both" if k_ == 2 else f"all {k_}") + f": the same {n} categories,\nsame order",
                 fontsize=5.8, color=MUTED, va="center", ha="right")
    # statistics (on the 592 categories, THINGS-27 domains; "other" not scored)
    g = np.array([dom[c] for c in oc]); grp = [d for d in mains if (g == d).sum() >= 3]
    rng = np.random.default_rng(0); rows = []
    for ver, Dm in (("all formats", A), ("depicted only", Dd)):
        obs = DV.gdelta(Dm, g, grp); null = np.array([DV.gdelta(Dm, rng.permutation(g), grp) for _ in range(2000)])
        p = np.array([(1 + (null[:, j] >= obs[j]).sum()) / 2001 for j in range(len(grp))]); q = DV.bh(p)
        rows += [dict(version=ver, domain=d, n=int((g == d).sum()), delta_sd=obs[j], null_975=np.percentile(null[:, j], 97.5),
                      p=p[j], q=q[j]) for j, d in enumerate(grp)]
    # real only (added 2026-12-09, after the two above so their permutations are unchanged): on its categories
    gr, Drs = g[hr], Dr[np.ix_(hr, hr)]; grp_r = [d for d in mains if (gr == d).sum() >= 3]
    obs = DV.gdelta(Drs, gr, grp_r); null = np.array([DV.gdelta(Drs, rng.permutation(gr), grp_r) for _ in range(2000)])
    p = np.array([(1 + (null[:, j] >= obs[j]).sum()) / 2001 for j in range(len(grp_r))]); q = DV.bh(p)
    rows += [dict(version="real only", domain=d, n=int((gr == d).sum()), delta_sd=obs[j], null_975=np.percentile(null[:, j], 97.5),
                  p=p[j], q=q[j]) for j, d in enumerate(grp_r)]
    iu = np.triu_indices(n, 1); rho = spearmanr(A[iu], Dd[iu]).statistic
    def rho_(X, Y):
        x, y = X[iu], Y[iu]; ok = np.isfinite(x) & np.isfinite(y); return spearmanr(x[ok], y[ok]).statistic
    st = pd.DataFrame(rows); st["rho_all_vs_depicted"] = rho
    st["rho_all_vs_real"] = rho_(A, Dr); st["rho_real_vs_depicted"] = rho_(Dr, Dd); st["n_real_categories"] = len(hr)
    st.to_csv(OUT / "fig_breadth_clustering.csv", index=False); FS.dump("main_fig_breadth", st)
    F.save(fig, "main_fig_breadth")
    print(n, "categories; rho all-depicted", round(rho, 3), "all-real", round(rho_(A, Dr), 3), "real-depicted",
          round(rho_(Dr, Dd), 3), "; real-only categories", len(hr)); print(st.pivot(index="domain", columns="version", values="delta_sd").round(2))
    print("max q", st.q.max())


if __name__ == "__main__":
    main()
