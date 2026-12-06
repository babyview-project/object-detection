#!/usr/bin/env python3
"""Does data quantity explain the domain-wise differences? (2026-11-23)

domainwise_versions.py compares BabyView category means (often thousands of detections) with means of far fewer
exemplars (THINGS median 22 images). Here every BabyView mean is recomputed, per comparison dataset X, from as many
randomly drawn BabyView detections as X has exemplars of that category (capped at what was sampled, 600; and at what
the BabyView exemplar set has, which limits depicted-only), using sample_exemplars.py. N_DRAW draws x N_BOOT
within-group category bootstraps (shared across draws and datasets) give 95% CIs and two-sided p; BH as in
domainwise_versions.py. Same categories, groupings and measure as domainwise_versions.py (groups.csv). Clusters from
BabyView come from the pooled BabyView RDM (all children), so they favor BabyView by construction.

Outputs: results/domainwise_versions/{matched_differences.csv, matched_summary.{pdf,png},
domainwise_matched_<grouping>.{pdf,png}}
  QOV_LABELS=renamed python domainwise_matched.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import data_driven_clusters as DD
import domainwise_versions as DV
import fig_style as FS

HERE = DD.HERE; OUT = DV.OUT
N_DRAW, N_BOOT, CAP = 20, 500, 600
STREAM = {"bv_all": "all", "bv_real": "real", "bv_depicted": "depicted"}


def main():
    grp = pd.read_csv(OUT / "groups.csv"); unm = pd.read_csv(OUT / "differences.csv")
    cats = list(dict.fromkeys(grp.category))
    z = np.load(HERE / "out" / "private" / "exemplar_sample" / "bv.npz", allow_pickle=True)
    zc = list(z["categories"]); st = list(z["streams"])
    s = np.load(HERE / "out" / "private" / "open_renamed" / "sums_dinov3.npz", allow_pickle=True)
    subjects = list(s["subjects"]); nsub = len(subjects)
    perm = np.random.default_rng(0).permutation(nsub); h2 = set(np.array(subjects)[np.sort(perm[nsub // 2:])])
    pools, units = {}, {}
    for s_i, sname in enumerate(st):
        m = z["stream"] == s_i
        for c in cats:
            k = m & (z["cat"] == zc.index(c)); pools[(sname, c)] = z["emb"][k].astype(np.float32); units[(sname, c)] = z["unit"][k]
    tz = np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    cnt = {k: pd.Series(tz[f"{k}__counts"], index=list(tz[f"{k}__categories"])) for k in ("vedb", "things", "lvis", "imagenet")}
    va, vr, vna, vnr, _ = DV.pooled("open_vedb_renamed", cats)
    M = {"vedb": va / np.maximum(vna, 1)[:, None]}
    for k in ("things", "lvis", "imagenet"):
        M[k] = pd.DataFrame(tz[f"{k}__means"], index=list(tz[f"{k}__categories"])).loc[cats].values.astype(float)
    DX = {k: DD.rdm(v) for k, v in M.items()}
    rng = np.random.default_rng(1)
    G = {gn: d.set_index("category").loc[cats].group.values for gn, d in grp.groupby("grouping", sort=False)}
    rows = []
    for gn, g in G.items():
        vc = pd.Series(g).value_counts(); groups = [k for k in sorted(vc.index) if vc[k] >= DV.MIN_G and not str(k).startswith("other:")]
        B = [np.concatenate([rng.choice(np.flatnonzero(g == q), (g == q).sum()) for q in np.unique(g)]) for _ in range(N_BOOT)]
        held = False                                             # pooled BabyView clusters: all children
        bx = {X: np.array([DV.gdelta(DX[X], g, groups, ix) for ix in B]) for X in DX}
        px = {X: DV.gdelta(DX[X], g, groups) for X in DX}
        for v, sname in STREAM.items():
            part = []
            for X in DX:
                avail = {c: (pools[(sname, c)][np.isin(units[(sname, c)], list(h2))] if held else pools[(sname, c)]) for c in cats}
                n = np.array([max(1, min(int(cnt[X][c]), CAP, len(avail[c]))) for c in cats])
                pts, bss = [], []
                for _ in range(N_DRAW):
                    Mb = np.stack([avail[c][rng.choice(len(avail[c]), k, replace=False)].mean(0) for c, k in zip(cats, n)])
                    Db = DD.rdm(Mb); pts.append(DV.gdelta(Db, g, groups))
                    bss.append(np.array([DV.gdelta(Db, g, groups, ix) for ix in B]) - bx[X])
                pt = np.nanmean(pts, 0) - px[X]; bs = np.concatenate(bss)
                xn = np.array([cnt[X][c] for c in cats])
                bn = np.array([len(units[(sname, c)]) for c in cats])
                for k_, gr in enumerate(groups):
                    xk = bs[:, k_][~np.isnan(bs[:, k_])]; inn = g == gr
                    part.append(dict(grouping=gn, version=v, vs=X, group=gr, n=int(vc[gr]), diff_matched=pt[k_],
                                     lo=np.percentile(xk, 2.5), hi=np.percentile(xk, 97.5),
                                     p=max(2 * min((xk <= 0).mean(), (xk >= 0).mean()), 2 / len(xk)),
                                     x_median_n=float(np.median(xn[inn])), matched_median_n=float(np.median(n[inn]))))
            q = DV.bh([r["p"] for r in part])
            for r, q_ in zip(part, q):
                r["q"] = q_
            rows += part
        print("done", gn, flush=True)
    md = pd.DataFrame(rows)
    full_n = _full_counts(cats)
    md = md.merge(unm[["grouping", "version", "vs", "group", "diff", "q"]].rename(columns={"diff": "diff_unmatched", "q": "q_unmatched"}),
                  on=["grouping", "version", "vs", "group"], how="left")
    md["bv_median_n_full"] = [np.median([full_n[v][c] for c in grp[(grp.grouping == r.grouping) & (grp.group == r.group)].category])
                              for r in md.itertuples() for v in [r.version]]
    md["log10_n_ratio"] = np.log10(md.bv_median_n_full / md.x_median_n)
    md["shrink"] = md.diff_unmatched - md.diff_matched
    md.to_csv(OUT / "matched_differences.csv", index=False)
    plots(md, len(cats))
    rep(md)


def _full_counts(cats):
    Sa, Sr, na, nr, _ = DV.pooled("open_renamed", cats)
    return {"bv_all": dict(zip(cats, na)), "bv_real": dict(zip(cats, nr)), "bv_depicted": dict(zip(cats, na - nr))}


def rep(md):
    r = spearmanr(md.log10_n_ratio, md.shrink)
    print(f"shrink (unmatched - matched) vs log10(BabyView n / dataset n): Spearman rho = {r.statistic:.2f}, p = {r.pvalue:.2g}")
    for v, d in md.groupby("version"):
        print(v, "significant unmatched:", int((d.q_unmatched < .05).sum()), "| matched:", int((d.q < .05).sum()),
              "| both:", int(((d.q_unmatched < .05) & (d.q < .05)).sum()))
    a = md[md.group.astype(str).str.match(r"^(animal$|c\d+: animal)")]
    print(a.assign(c=[f"{u:+.2f}->{m:+.2f}{'*' if q < .05 else ''}" for u, m, q in zip(a.diff_unmatched, a.diff_matched, a.q)])
          .pivot_table(index=["grouping"], columns=["version", "vs"], values="c", aggfunc="first").to_string())


def plots(md, ncat):
    d = md.rename(columns={"diff_matched": "diff"})
    DV.plot_to(d, ncat, prefix="domainwise_matched_", note="BabyView means from as many detections per category as the dataset has (matched)")
    FS.apply(); plt.rcParams.update({"font.size": 7.5})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
    mk = {"bv_all": "o", "bv_real": "s", "bv_depicted": "^"}
    for (v, X), e in md.groupby(["version", "vs"]):
        axs[0].scatter(e.diff_unmatched, e.diff_matched, s=12, marker=mk[v], color=FS.DS_COLOR[X], alpha=.7, lw=0)
        axs[1].scatter(e.log10_n_ratio, e.shrink, s=12, marker=mk[v], color=FS.DS_COLOR[X], alpha=.7, lw=0)
    lim = [md[["diff_unmatched", "diff_matched"]].min().min() - .1, md[["diff_unmatched", "diff_matched"]].max().max() + .1]
    axs[0].plot(lim, lim, color="0.5", lw=0.7, ls="--"); axs[0].axhline(0, color="0.8", lw=0.6); axs[0].axvline(0, color="0.8", lw=0.6)
    axs[0].set_xlabel("BabyView − dataset, all data (Δ/SD)"); axs[0].set_ylabel("BabyView − dataset, matched data (Δ/SD)")
    axs[0].set_title("A   Each group's difference, before vs after matching", loc="left", fontsize=8)
    r = spearmanr(md.log10_n_ratio, md.shrink)
    axs[1].axhline(0, color="0.5", lw=0.7, ls="--")
    axs[1].set_xlabel("log10 (BabyView detections / dataset exemplars), group median")
    axs[1].set_ylabel("shrinkage after matching (Δ/SD)")
    axs[1].set_title(f"B   Shrinkage vs BabyView's data advantage (ρ = {r.statistic:.2f})", loc="left", fontsize=8)
    hs = [plt.Line2D([], [], marker="o", ls="", ms=4, color=FS.DS_COLOR[X]) for X in ("vedb", "things", "lvis", "imagenet")] + \
         [plt.Line2D([], [], marker=mk[v], ls="", ms=4, color="0.4") for v in mk]
    fig.legend(hs, [FS.label(X) for X in ("vedb", "things", "lvis", "imagenet")] + ["all formats", "real only", "depicted only"],
               loc="lower center", ncol=7, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=0.8)
    for ax in axs:
        ax.xaxis.label.set_size(7.5); ax.yaxis.label.set_size(7.5); ax.tick_params(labelsize=7)
    axs[1].set_xlabel("log10 (BabyView detections / dataset exemplars)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"matched_summary.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        md_ = pd.read_csv(OUT / "matched_differences.csv"); plots(md_, pd.read_csv(OUT / "groups.csv").category.nunique()); rep(md_)
    else:
        main()
