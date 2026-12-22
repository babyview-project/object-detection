#!/usr/bin/env python3
"""Numbers printed in Part 3 / SI 1.6-1.7 of the revision that had no saved table (2026-12-02), recomputed from the same
inputs and functions as the scripts that made the figures, and saved as small aggregate tables so text_numbers.py can
check them (spec: results/numbers/text_numbers_spec/part3.csv). Nothing here is new analysis; no GPU, no images.

  breadth.*        open-list categories with >= 30 depicted BabyView exemplars (fig4_breadth.py: 592) and main-set
                   categories with fewer (fig4_structure.py, Fig. 5A gray: 150 - 132)
  fig5b.*          Fig. 5B (fig4_structure.py) RDM correlations on the 150 categories vs. every RDM recomputed (z-scored)
                   on the 132 categories with >= 30 depicted exemplars: largest absolute change over the 21 pairs
  rho136.*         BabyView vs VEDB RDM Spearman on the 136 categories both have as real objects
                   (build_crossdataset_nb.py's list and rdm(); all formats, and real-only for reference)
  mds.*            Kruskal stress-1 of each dataset's 2-D map (mock_depiction_panels.smacof2 on structure_150.data())
  pairs.*          darkest-5% pairs of the pooled BabyView RDM (offdomain_dark_pairs.py): same-domain pairs (327; 322 with
                   SAM 3 masks for both categories), how many became much less similar after masking (masked percentile
                   >= 15 points lighter), and the shares of the between-domain pairs among VEDB's / THINGS's most similar
                   10%. Also the same-domain count when pairs are instead selected in the SAM 3 sample's own original-box
                   BabyView RDM (130 categories; 295, the number first printed)  -> also text_checks_pairs.csv
  depicted_age.*   within-child change in the share of depicted objects with age (copied from the saved mixed model,
                   results/bv_vedb_renamed_things27_core/scene_statistics_within_child.csv, dep_share)
  fill.*           SAM 3 mask fill (background_shift.geometry()) of the boxes in background_shift.py's sample (DINOv3):
                   median per dataset; category mean fill correlated across datasets (background_fill_confound
                   .category_tables); drop in Delta/SD from partialling fill (background_fill_partial.csv, DINOv3)
  shift.*          background shift (1 - cos(SAM 3 box, masked), DINOv3) by mask fill decile, all three datasets pooled
                   -> also text_checks_fill_bins.csv (boxes per bin and mean shift; per dataset and pooled)

Outputs (aggregates only): results/structure_150/text_checks.csv (name, value, n, note),
  text_checks_pairs.csv, text_checks_fill_bins.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 /data/j7yang/anaconda3/bin/python structure_text_checks.py
"""
import os

for k, v in (("QOV_LABELS", "renamed"), ("QOV_CATS", "core"), ("QOV_DOMAINS", "things27")):
    os.environ.setdefault(k, v)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import data_driven_clusters as DD  # noqa: E402
import domainwise_versions as DV  # noqa: E402
import structure_150 as S150  # noqa: E402
import body_parts as BP  # noqa: E402

HERE = DD.HERE
OUT = HERE / "results" / "structure_150"
ROWS = []


def put(name, value, n=None, note=""):
    ROWS.append(dict(name=name, value=float(value), n=n, note=note))
    print(f"{name:32s} {value:10.4f}  n={n}  {note}")


def breadth():
    s = np.load(HERE / "out/private/open_renamed/sums_dinov3.npz", allow_pickle=True)
    nd = s["n_all"].sum(0) - s["n_real"].sum(0); nb = np.array(BP.drop_body_parts(list(s["categories"])))   # no body parts (2026-12-18)
    put("breadth.n_cats_depicted30", ((nd >= 30) & nb).sum(), int(nb.sum()), "open-list categories with >= 30 depicted exemplars, no body parts (fig4_breadth.py)")
    _, _, na, nr, _ = DV.pooled("open_renamed", DD.CATS)
    nd = na - nr
    put("breadth.n_main_depicted30", (nd >= 30).sum(), len(DD.CATS), "main-set categories with >= 30 depicted exemplars")
    put("breadth.n_main_lt30_depicted", (nd < 30).sum(), len(DD.CATS), "main-set categories with < 30 depicted exemplars (Fig. 5A gray)")


def fig5b():
    import make_main_figures as F
    Q, M = F.Q, F.M
    T = Q.tables()
    z = np.load(M.HERE / f"out/crossdataset_renamed{F._T}/tables_dinov3.npz", allow_pickle=True)
    T["lvis"] = pd.DataFrame(z["lvis__means"], index=list(z["lvis__categories"]))
    Sa, Sr, na, nr, _ = DV.pooled("open_renamed", DD.CATS)
    V = DV.versions(Sa, Sr, na, nr)
    T["bv_real"] = pd.DataFrame(V["bv_real"], index=DD.CATS); T["bv_depicted"] = pd.DataFrame(V["bv_depicted"], index=DD.CATS)
    ndep = pd.Series(na - nr, index=DD.CATS)
    order = Q._rdm_order(T); sub = [c for c in order if ndep[c] >= 30]
    KS = ["bv", "bv_real", "bv_depicted", "vedb", "lvis", "things", "imagenet"]
    ix = [order.index(c) for c in sub]

    def agree(cs):
        R = {k: Q.rdm(T[k], cs) for k in KS if k != "bv_depicted"}
        Dd = Q.rdm(T["bv_depicted"], sub); P = np.full((len(cs), len(cs)), np.nan)
        pos = [cs.index(c) for c in sub]; P[np.ix_(pos, pos)] = Dd; R["bv_depicted"] = P
        iu = np.triu_indices(len(cs), 1); out = {}
        for i, a in enumerate(KS):
            for b in KS[i + 1:]:
                x, y = R[a][iu], R[b][iu]; ok = np.isfinite(x) & np.isfinite(y)
                out[a, b] = stats.spearmanr(x[ok], y[ok]).statistic
        return out
    A150, A132 = agree(order), agree(sub)
    saved = pd.read_csv(OUT / "fig4_agreement.csv", index_col=0)
    chk = max(abs(A150[a, b] - saved.loc[b, a]) for a, b in A150)
    d = {k: A132[k] - A150[k] for k in A150}
    worst = max(d, key=lambda k: abs(d[k]))
    put("fig5b.max_abs_change_132", abs(d[worst]), len(sub),
        f"largest |rho(132) - rho(150)| over 21 dataset pairs: {worst[0]}-{worst[1]} {A150[worst]:.3f} -> {A132[worst]:.3f}; "
        f"rho(150) reproduces fig4_agreement.csv to {chk:.1e}")
    assert len(ix) == len(sub)


def rho136():
    import variant as V
    XD = V.out_dir(HERE / "out" / "crossdataset")
    z = np.load(XD / "tables_dinov3.npz", allow_pickle=True)
    T = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in ("bv", "bv_real", "vedb", "vedb_real")}
    real = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core_real.txt") if l.strip()]
    cs = [c for c in real if all(c in set(T[k].index) for k in T)]

    def rdm(df):
        X = df.loc[cs].values.astype(float); X = (X - X.mean(0)) / (X.std(0) + 1e-10)
        from scipy.spatial.distance import pdist
        return pdist(X, "cosine")
    for a, b, nm in (("bv", "vedb", "rho136.bv_vedb_all_formats"), ("bv_real", "vedb_real", "rho136.bv_real_vedb_real"),
                     ("bv", "bv_real", "rho136.bv_all_bv_real")):
        put(nm, stats.spearmanr(rdm(T[a]), rdm(T[b])).statistic, len(cs), f"{a} vs {b}, DINOv3, {XD.name}")


def mds():
    import mock_depiction_panels as MP
    cats, D = S150.data()
    st = {k: MP.smacof2(D[k])[1] for k in ("bv_all", "bv_real", "vedb", "lvis", "things", "imagenet")}
    for k, v in st.items():
        put(f"mds.stress.{k}", v, len(cats), "Kruskal stress-1, non-metric 2-D MDS (smacof2 default)")
    put("mds.stress_min", min(st.values()), len(st), "lowest over the six maps")
    put("mds.stress_max", max(st.values()), len(st), "highest over the six maps")


def pairs():
    from offdomain_dark_pairs import pct
    cats, D = S150.data()
    P = pct(D["bv_all"])
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats).fillna("none").values
    z = np.load(HERE / "results" / "bv_vedb_renamed_things27_core" / "background_rdms.npz", allow_pickle=True)
    mc = list(z["categories"]); Po, Pm = pct(z["original__bv"]), pct(z["masked__bv"])
    rows = []
    for i, j in zip(*np.triu_indices(len(cats), 1)):
        if P[i, j] > 5:
            continue
        r = dict(same=th[i] == th[j], sam=cats[i] in mc and cats[j] in mc)
        if r["sam"]:
            a, b = mc.index(cats[i]), mc.index(cats[j]); r["lighter"] = Pm[a, b] - Po[a, b] >= 15
        rows.append(r)
    X = pd.DataFrame(rows)
    # alternative selection: darkest 5% of the SAM 3 sample's own (original-box) BabyView RDM, 130 categories
    ths = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(mc).fillna("none").values
    i_, j_ = np.triu_indices(len(mc), 1); dk = Po[i_, j_] <= 5; sm = ths[i_] == ths[j_]; lt = Pm[i_, j_] - Po[i_, j_] >= 15
    sd = X[X.same]
    T = pd.read_csv(OUT / "offdomain_dark_pairs.csv")
    S = [dict(what="darkest 5% pairs, all", n=len(X), n_total=len(X)),
         dict(what="between-domain pairs (offdomain_dark_pairs.csv)", n=len(T), n_total=len(X)),
         dict(what="same-domain pairs (THINGS-27; every main-set category has a domain or its own other:)", n=len(sd), n_total=len(X)),
         dict(what="same-domain pairs with SAM 3 masks", n=int(sd.sam.sum()), n_total=len(sd)),
         dict(what="same-domain pairs >= 15 points lighter after masking", n=int(sd.lighter.fillna(False).sum()), n_total=int(sd.sam.sum())),
         dict(what="SAM 3 sample RDM (130 categories): same-domain pairs in its own darkest 5%", n=int((dk & sm).sum()), n_total=int(dk.sum())),
         dict(what="SAM 3 sample RDM: those >= 15 points lighter after masking", n=int((dk & sm & lt).sum()), n_total=int((dk & sm).sum())),
         dict(what="between-domain pairs >= 15 points lighter after masking (label background)", n=int((T.label == "background").sum()), n_total=len(T)),
         dict(what="between-domain pairs in VEDB's most similar 10%", n=int((T.pct_vedb < 10).sum()), n_total=len(T)),
         dict(what="between-domain pairs in THINGS's most similar 10%", n=int((T.pct_things < 10).sum()), n_total=len(T))]
    S = pd.DataFrame(S); S["share"] = S.n / S.n_total
    S.to_csv(OUT / "text_checks_pairs.csv", index=False)
    print(S.to_string(index=False))
    for nm, w in (("pairs.same_domain_n", 2), ("pairs.same_domain_n_sam", 3), ("pairs.same_domain_lighter", 4),
                  ("pairs.sam_rdm_same_domain_n", 5), ("pairs.sam_rdm_same_domain_lighter", 6),
                  ("pairs.in_vedb10_share", 8), ("pairs.in_things10_share", 9)):
        put(nm, S.share[w] if nm.endswith("share") else S.n[w], int(S.n_total[w]), S.what[w])


def depicted_age():
    W = pd.read_csv(HERE / "results" / "bv_vedb_renamed_things27_core" / "scene_statistics_within_child.csv").set_index("measure").loc["dep_share"]
    note = "development_within_child-style mixed model, dep_share (scene_statistics_within_child.csv)"
    put("depicted_age.slope_per_year", W.mixed_within_per_year, int(W.children), note)
    put("depicted_age.p_mixed", W.p_mixed, int(W.children), note)
    put("depicted_age.p_fe", W.p_fe, int(W.children), "child fixed-effects OLS slope, clustered SE (check)")
    put("depicted_age.q_fe", W.q_fe, int(W.children), "BH q of the fixed-effects slope")


def fill():
    import background_fill_confound as BFC
    from background_shift import geometry
    P = pd.read_csv(HERE / "out" / "private" / "patch_similarity" / "background_shift_boxes.csv.gz",
                    usecols=["model", "dataset", "category", "sam_idx", "lvis_src", "shift_bg"])
    P = P[P.model == "dinov3"].merge(geometry(), left_on=["lvis_src", "sam_idx"], right_on=["lvis", "sam_idx"], how="left")
    for d in ("bv", "vedb", "lvis"):
        g = P[P.dataset == d]
        put(f"fill.median_{d}", g.fill.median(), int(g.fill.notna().sum()), "median SAM 3 mask fill of the box, background_shift.py boxes (DINOv3)")
    cs, _, Fm = BFC.category_tables("dinov3")
    for d in ("vedb", "lvis"):
        put(f"fill.r_bv_{d}", stats.pearsonr(Fm["bv"], Fm[d])[0], len(cs), "Pearson r of category mean fill (background_fill_confound)")
    B = pd.read_csv(HERE / "results" / "crossdataset_renamed_things27_core" / "background_fill_partial.csv")
    B = B[(B.model == "dinov3") & (B.what == "delta_sd")]; drop = B.raw - B.fill_partialled
    put("fill.partial_drop_min", drop.min(), len(drop), "raw - fill_partialled Delta/SD, DINOv3, 3 datasets x 3 versions")
    put("fill.partial_drop_max", drop.max(), len(drop), "raw - fill_partialled Delta/SD, DINOv3, 3 datasets x 3 versions")
    # shift by fill decile (bins as background_shift.adjusted's figure)
    bins = np.linspace(0, 1, 11); P["bin"] = pd.cut(P.fill, bins, include_lowest=True)
    rows = []
    for d, g in list(P.groupby("dataset")) + [("all", P)]:
        s = g.groupby("bin", observed=True).shift_bg.agg(["mean", "sem", "count"]).reset_index()
        s["dataset"] = d; s["fill_lo"] = [iv.left for iv in s.bin]; s["fill_hi"] = [iv.right for iv in s.bin]
        rows.append(s.drop(columns="bin"))
    Fb = pd.concat(rows)[["dataset", "fill_lo", "fill_hi", "count", "mean", "sem"]].rename(columns={"count": "n_boxes", "mean": "shift_bg", "sem": "se"})
    Fb["fill_lo"] = Fb.fill_lo.clip(lower=0).round(2); Fb["fill_hi"] = Fb.fill_hi.round(2)
    Fb.round(4).to_csv(OUT / "text_checks_fill_bins.csv", index=False)
    print(Fb.round(3).to_string(index=False))
    a = Fb[Fb.dataset == "all"]
    lo, hi = a.iloc[0], a.iloc[-1]
    put("shift.low_fill", lo.shift_bg, int(lo.n_boxes), "mean shift_bg, fill <= .10, BV+VEDB+LVIS boxes pooled (DINOv3)")
    put("shift.high_fill", hi.shift_bg, int(hi.n_boxes), "mean shift_bg, fill > .90, pooled (DINOv3)")


def main():
    breadth(); fig5b(); rho136(); depicted_age(); pairs(); fill(); mds()
    pd.DataFrame(ROWS).to_csv(OUT / "text_checks.csv", index=False)
    print("wrote", OUT / "text_checks.csv")


if __name__ == "__main__":
    main()
