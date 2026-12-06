#!/usr/bin/env python3
"""Where do the dark patches outside the domain boxes come from? (2026-11-24)

Every between-domain pair (THINGS-27; singleton categories count as their own domain) among the darkest 5% of the
pooled BabyView RDM (150 categories, all formats, DINOv3; as Fig. 5A), with three tests per pair:
  depiction   percentile of the pair in BabyView's real-only RDM, and each category's share of depicted detections
  background  percentile in the SAM 3 sample before vs after masking the background (background_rdm_structure.py;
              130 of the 150 categories), plus frame co-occurrence (NPMI, results/cooccurrence_renamed)
  appearance  stays dark with real objects only AND after masking
Percentiles are within each RDM's own off-diagonal distances (0 = most similar). Labels (first rule that applies):
  depiction  real-only percentile >= 15 points lighter and the pair's mean depicted share >= .5
  background masked percentile >= 15 points lighter
  appearance real-only and masked percentiles both still <= 10 (masked: if available)
  mixed      otherwise
Also the pair's percentile in VEDB, THINGS, LVIS and ImageNet (is it particular to children?).
Output: results/structure_150/offdomain_dark_pairs.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python offdomain_dark_pairs.py
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import data_driven_clusters as DD
import domainwise_versions as DV
import structure_150 as S

HERE = DD.HERE; TOP = 0.05


def pct(D):
    i = np.triu_indices(len(D), 1); P = np.full(D.shape, np.nan); r = 100 * (rankdata(D[i]) - 1) / (len(D[i]) - 1)
    P[i] = r; P[(i[1], i[0])] = r; return P


def main():
    cats, D = S.data(); ix = {c: i for i, c in enumerate(cats)}
    P = {k: pct(v) for k, v in D.items()}
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats).fillna("none").values
    _, _, na, nr, _ = DV.pooled("open_renamed", cats); dep = (na - nr) / np.maximum(na, 1)
    z = np.load(HERE / "results" / "bv_vedb_renamed_things27_core" / "background_rdms.npz", allow_pickle=True)
    mc = list(z["categories"]); Po, Pm = pct(z["original__bv"]), pct(z["masked__bv"])
    co = pd.read_csv(HERE / "results" / "cooccurrence_renamed" / "pairs_pooled.csv.gz")
    co = {frozenset((a, b)): v for a, b, v in zip(co.a, co.b, co.npmi_bv)}
    rows = []
    for i, j in zip(*np.triu_indices(len(cats), 1)):
        if th[i] == th[j] or P["bv_all"][i, j] > 100 * TOP:
            continue
        a, b = cats[i], cats[j]
        r = dict(a=a, b=b, domain_a=th[i], domain_b=th[j], pct_all=P["bv_all"][i, j], pct_real=P["bv_real"][i, j],
                 depicted_a=dep[i], depicted_b=dep[j], npmi=co.get(frozenset((a, b)), np.nan))
        if a in mc and b in mc:
            r.update(pct_sam_original=Po[mc.index(a), mc.index(b)], pct_masked=Pm[mc.index(a), mc.index(b)])
        for k in ("vedb", "things", "lvis", "imagenet"):
            r[f"pct_{k}"] = P[k][i, j]
        rows.append(r)
    T = pd.DataFrame(rows).sort_values("pct_all")
    dreal = T.pct_real - T.pct_all; dmask = T.pct_masked - T.pct_sam_original
    T["label"] = np.select([(dreal >= 15) & ((T.depicted_a + T.depicted_b) / 2 >= .5), dmask >= 15,
                            (T.pct_real <= 10) & (T.pct_masked.isna() | (T.pct_masked <= 10))],
                           ["depiction", "background", "appearance"], "mixed")
    T.to_csv(S.OUT / "offdomain_dark_pairs.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(len(T), "between-domain pairs in the darkest 5%:", T.label.value_counts().to_dict())
    show = T.assign(dep=((T.depicted_a + T.depicted_b) / 2).round(2))[["a", "b", "domain_a", "domain_b", "pct_all", "pct_real",
            "dep", "pct_sam_original", "pct_masked", "npmi", "pct_vedb", "pct_things", "label"]]
    print(show.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
