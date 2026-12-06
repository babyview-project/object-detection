#!/usr/bin/env python3
"""Domain-wise clustering strength, BabyView minus each dataset, for every grouping and BabyView exemplar set
(2026-11-23).

Categories: main-set categories with >= 30 real AND >= 30 depicted BabyView detections (126; 14 animals), so that
BabyView all formats, real only and depicted only are compared on the same categories (the real-object set of the
main analyses needs real exemplars in every dataset and keeps only 7 animals).
Per group g: Delta_g / SD = (mean distance from g's categories to all other categories - mean distance within g) / SD of
all distances (as Fig. 6B / Supplemental Figure si_clustering_domains). 95% CIs and two-sided p from 2,000 bootstrap
resamples of categories within groups (the same draws for every dataset); BH across groups x datasets within each
grouping and BabyView version. Groups with >= 3 categories.
Groupings: THINGS-27 domains, CDI domains, and k = 9 average-linkage clusters from the RDM of: BabyView (pooled over
children, all formats; scored on the same data, so these groups favor BabyView by construction), VEDB, THINGS, LVIS,
ImageNet. Clusters are named by their most
common THINGS-27 domain.
Outputs: results/domainwise_versions/{differences.csv, groups.csv, domainwise_<grouping>.{pdf,png}, domainwise_all.pdf}
  QOV_LABELS=renamed python domainwise_versions.py
"""
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import data_driven_clusters as DD  # noqa: E402
import fig_style as FS  # noqa: E402

HERE = DD.HERE
OUT = HERE / "results" / "domainwise_versions"
MIN_N, K, N_BOOT, MIN_G = 30, 9, 2000, 3
VERS = ["bv_all", "bv_real", "bv_depicted"]
OTHERS = ["vedb", "things", "lvis", "imagenet"]
VLAB = {"bv_all": "BabyView: all formats", "bv_real": "BabyView: real only", "bv_depicted": "BabyView: depicted only"}


def pooled(name, cats, subjects=None):
    s = np.load(HERE / "out" / "private" / name / "sums_dinov3.npz", allow_pickle=True)
    ci = [list(s["categories"]).index(c) for c in cats]
    sel = slice(None) if subjects is None else subjects
    Sa, Sr = s["sum_all"][sel][:, ci, :].astype(float).sum(0), s["sum_real"][sel][:, ci, :].astype(float).sum(0)
    na, nr = s["n_all"][sel][:, ci].astype(float).sum(0), s["n_real"][sel][:, ci].astype(float).sum(0)
    return Sa, Sr, na, nr, len(s["subjects"])


def versions(Sa, Sr, na, nr):
    return {"bv_all": Sa / np.maximum(na, 1)[:, None], "bv_real": Sr / np.maximum(nr, 1)[:, None],
            "bv_depicted": (Sa - Sr) / np.maximum(na - nr, 1)[:, None]}


def gdelta(D, g, groups, ix=None):
    n = len(g); ix = np.arange(n) if ix is None else ix
    Dm = D[np.ix_(ix, ix)]; gg = g[ix]
    valid = np.triu(np.ones((n, n), bool), 1) & (ix[:, None] != ix[None, :])
    sd = Dm[valid | valid.T].std(); out = []
    for k in groups:
        a = gg == k; w = valid & a[:, None] & a[None, :]; b = a[:, None] & ~a[None, :]
        out.append((Dm[b].mean() - Dm[w].mean()) / sd if w.any() and b.any() else np.nan)
    return np.array(out)


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Sa, Sr, na, nr, nsub = pooled("open_renamed", DD.CATS)
    keep = ((na - nr) >= MIN_N) & (nr >= MIN_N)
    cats = [c for c, k in zip(DD.CATS, keep) if k]
    rng = np.random.default_rng(0)
    perm = rng.permutation(nsub); h1, h2 = np.sort(perm[: nsub // 2]), np.sort(perm[nsub // 2:])
    full = versions(*pooled("open_renamed", cats)[:4])
    half2 = versions(*pooled("open_renamed", cats, h2)[:4])
    half1_all = versions(*pooled("open_renamed", cats, h1)[:4])["bv_all"]
    va, vr, vna, vnr, _ = pooled("open_vedb_renamed", cats)
    M = dict(full); M["vedb"] = va / np.maximum(vna, 1)[:, None]
    z = np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    for k in ("things", "lvis", "imagenet"):
        M[k] = pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])).loc[cats].values.astype(float)
    D = {k: DD.rdm(v) for k, v in M.items()}
    Dh2 = {k: DD.rdm(v) for k, v in half2.items()}
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats).fillna("none")
    cdi = pd.read_csv(HERE / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain.reindex(cats).fillna("other")
    th_main = th.where(~th.str.startswith("other:"), "other")
    G = {"THINGS-27 domains": th.values, "CDI domains": cdi.values}
    for src, Dsrc in (("BabyView (pooled)", D["bv_all"]), ("VEDB", D["vedb"]), ("THINGS", D["things"]),
                      ("LVIS", D["lvis"]), ("ImageNet", D["imagenet"])):
        cl = DD.groups(Dsrc, K); names = {}
        for k in np.unique(cl):
            m = th_main[cl == k].value_counts(); names[k] = f"{m.index[0]} {m.iloc[0]}/{(cl == k).sum()}"
        G[f"clusters from {src}"] = np.array([f"c{k}: {names[k]}" for k in cl])
    grp_rows = [dict(grouping=gn, category=c, group=v) for gn, g in G.items() for c, v in zip(cats, g)]
    pd.DataFrame(grp_rows).to_csv(OUT / "groups.csv", index=False)
    rows = []
    for gn, g in G.items():
        vc = pd.Series(g).value_counts(); groups = [k for k in sorted(vc.index) if vc[k] >= MIN_G and not str(k).startswith("other:")]
        B = [np.concatenate([rng.choice(np.flatnonzero(g == s), (g == s).sum()) for s in np.unique(g)]) for _ in range(N_BOOT)]
        bvD = {v: D[v] for v in VERS}           # clusters from the pooled BabyView RDM are scored on the same data (favors BabyView)
        pt = {d: gdelta(bvD[d] if d in VERS else D[d], g, groups) for d in VERS + OTHERS}
        bs = {d: np.array([gdelta(bvD[d] if d in VERS else D[d], g, groups, ix) for ix in B]) for d in VERS + OTHERS}
        for v in VERS:
            part = []
            for o in OTHERS:
                x = bs[v] - bs[o]
                for k_, grp in enumerate(groups):
                    xk = x[:, k_][~np.isnan(x[:, k_])]
                    part.append(dict(grouping=gn, version=v, vs=o, group=grp, n=int(vc[grp]), diff=pt[v][k_] - pt[o][k_],
                                     lo=np.percentile(xk, 2.5), hi=np.percentile(xk, 97.5), bv=pt[v][k_], other=pt[o][k_],
                                     p=max(2 * min((xk <= 0).mean(), (xk >= 0).mean()), 2 / len(xk))))
            q = bh([r["p"] for r in part])
            for r, q_ in zip(part, q):
                r["q"] = q_
            rows += part
    df = pd.DataFrame(rows); df.to_csv(OUT / "differences.csv", index=False)
    plot(df, len(cats))
    a = df[(df.group.astype(str).str.startswith("animal")) | (df.group.astype(str).str.contains(": animal"))]
    pd.set_option("display.width", 220)
    print(f"{len(cats)} categories; animals: {(th == 'animal').sum()}")
    print(a.assign(cell=[f"{d:+.2f}{'*' if q < .05 else ''}" for d, q in zip(a["diff"], a.q)])
          .pivot_table(index=["grouping", "group"], columns=["version", "vs"], values="cell", aggfunc="first").to_string())


def glabel(g, n):
    """'animal' -> 'animal (14)'; 'c5: animal 14/23' or 'c5: animal (14/23)' -> 'c5: animal 14 of 23'."""
    m = re.match(r"(c\d+): (.+?) \(?(\d+)/(\d+)\)?$", str(g))
    return f"{m[1]}: {m[2]} {m[3]} of {m[4]}" if m else f"{g} ({n})"


def plot(df, ncat):
    plot_to(df, ncat)


def plot_to(df, ncat, prefix="domainwise_", note=""):
    FS.apply(); plt.rcParams.update({"font.size": 7.5})
    col = {o: FS.DS_COLOR[o] for o in OTHERS}; off = {o: (i - 1.5) * 0.18 for i, o in enumerate(OTHERS)}
    figs = []
    for gn, d0 in df.groupby("grouping", sort=False):
        groups = list(dict.fromkeys(d0.sort_values("group").group))
        nlab = d0.drop_duplicates("group").set_index("group").n.to_dict()
        ylab = [glabel(g_, nlab[g_]) for g_ in groups]
        lw = max(len(str(g_)) for g_ in ylab) * 0.055 + 0.15              # label column, inches
        H = 0.34 * len(groups) + (1.55 if gn.startswith("clusters from BabyView") else 1.35)
        fig = plt.figure(figsize=(7.0, H)); pw = (7.0 - lw - 0.25) / 3
        axs = [fig.add_axes([(lw + i * pw + 0.08) / 7.0, 0.55 / H, (pw - 0.16) / 7.0, (0.34 * len(groups) + 0.0) / H]) for i in range(3)]
        xl = np.nanmax(np.abs(d0[["lo", "hi"]].values)); xl = min(max(xl, 1.0), 4.0)
        for i, (ax, v) in enumerate(zip(axs, VERS)):
            d = d0[d0.version == v]
            for o in OTHERS:
                e = d[d.vs == o].set_index("group").reindex(groups); y = np.arange(len(groups)) + off[o]
                ax.errorbar(e["diff"], y, xerr=[e["diff"] - e.lo, e.hi - e["diff"]], fmt="none", lw=0.8, color=col[o])
                sig = (e.q < .05).values
                ax.plot(e["diff"][sig], y[sig], "o", ms=3.4, color=col[o], label=FS.label(o))
                ax.plot(e["diff"][~sig], y[~sig], "o", ms=3.4, mfc="white", mec=col[o], mew=0.9)
            ax.axvline(0, color="0.5", lw=0.7, ls="--"); ax.set_title(VLAB[v], fontsize=8, loc="left", pad=3)
            ax.set_yticks(range(len(groups)), ylab if i == 0 else [""] * len(groups), fontsize=7.5)
            ax.set_ylim(len(groups) - 0.5, -0.5); ax.set_xlim(-xl, xl)
            ax.tick_params(axis="x", labelsize=7); ax.set_xlabel("BabyView − dataset (Δ/SD)", fontsize=7.5)
        hs = [plt.Line2D([], [], marker="o", ls="", ms=4, color=col[o]) for o in OTHERS]
        fig.legend(hs, [FS.label(o) for o in OTHERS], loc="upper right", bbox_to_anchor=(0.995, 1 - 0.08 / H), ncol=4,
                   frameon=False, fontsize=7, handletextpad=0.2, columnspacing=0.8)
        fig.text(0.01, 1 - 0.12 / H, gn, fontsize=9, fontweight="bold", va="top")
        sub = (f"Each group's clustering, BabyView minus each dataset ({ncat} categories; group label: number of categories, "
               f"or 'k of n' = k of the cluster's n categories in its most common THINGS-27 domain; 95% CI; filled: BH q < .05)."
               + (f"\n{note}." if note else "")
               + ("\nClusters come from the pooled BabyView RDM (all formats) and BabyView is scored on the same data, so these "
                  "groups favor BabyView by construction." if gn.startswith("clusters from BabyView") else ""))
        fig.text(0.01, 1 - 0.34 / H, "\n".join(textwrap.wrap(sub.split("\n")[0], 150) + sub.split("\n")[1:]),
                 fontsize=7, color="0.35", va="top", linespacing=1.3)
        slug = gn.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{prefix}{slug}.{ext}", dpi=200)
        figs.append(fig)
    with PdfPages(OUT / f"{prefix}all.pdf") as pdf:
        for f in figs:
            pdf.savefig(f)
    plt.close("all")


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        d_ = pd.read_csv(OUT / "differences.csv")
        plot(d_, pd.read_csv(OUT / "groups.csv").category.nunique())
    else:
        main()
