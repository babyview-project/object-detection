#!/usr/bin/env python3
"""Why is children's food grouping tight? (2026-11-23; THINGS-27 food = CDI food and drink, 9 categories)

T1 co-occurrence: food items appear in the same frames (meals). Regress each egocentric RDM's distances on the pairs'
   co-occurrence (NPMI across frames, results/cooccurrence_renamed/pairs_pooled.csv.gz; missing pairs = 0) and
   recompute each domain's clustering on the residuals.
T2 labels: shared or confused labels would make food categories look alike. Crowd precision of food vs other
   categories; food clustering without the food categories of lowest precision / generic names.
T3 exemplar consistency: are children's food exemplars visually more alike (home-prepared food, the same few foods)?
   Mean cosine distance of a category's detections to its own mean, 100 real detections per category
   (sample_exemplars.py), BabyView vs VEDB, food vs other domains.
T4 ImageNet heterogeneity: number of ImageNet classes pooled into each category, food vs other domains.
T5 individual children: food clustering within each of the 18 densest children's RDMs vs THINGS on the same
   categories (as Fig. 6 / top_children_rdm_stats).
Domain clustering: Delta_g/SD as in Fig. 6B. Outputs: results/structure_150/food_tests_*.csv
  QOV_LABELS=renamed QOV_DOMAINS=things27 python food_tests.py
"""
import numpy as np
import pandas as pd

import data_driven_clusters as DD
import domainwise_versions as DV
import structure_150 as S

HERE = DD.HERE; OUT = S.OUT
CROWD = HERE.parents[1] / "annotation" / "crowd_core182" / "out" / "private" / "crowd" / "keep_tiers.csv"


def doms(cats):
    th = pd.read_csv(HERE.parents[1] / "data" / "category_domains_things27.csv", index_col=0).domain_analysis.reindex(cats).fillna("none")
    return th.values


def gd(D, g, groups):
    return dict(zip(groups, DV.gdelta(D, g, groups)))


def main():
    cats, D = S.data(); g = doms(cats)
    groups = [d for d in pd.Series(g).value_counts().index if (g == d).sum() >= 3 and not d.startswith("other:") and d != "none"]
    ix = {c: i for i, c in enumerate(cats)}
    out = {}
    # T1 co-occurrence
    P = pd.read_csv(HERE / "results" / "cooccurrence_renamed" / "pairs_pooled.csv.gz")
    P = P[P.a.isin(ix) & P.b.isin(ix)]
    rows = []
    for ds, col in (("bv_all", "npmi_bv"), ("bv_real", "npmi_bv"), ("vedb", "npmi_vedb")):
        C = np.zeros((len(cats), len(cats)))
        for a, b, v in zip(P.a, P.b, P[col].fillna(0)):
            C[ix[a], ix[b]] = C[ix[b], ix[a]] = v
        iu = np.triu_indices(len(cats), 1); x, y = C[iu], D[ds][iu]
        beta = np.polyfit(x, y, 1); R = np.zeros_like(D[ds]); r = y - np.polyval(beta, x) + y.mean(); R[iu] = r; R = R + R.T
        before, after = gd(D[ds], g, groups), gd(R, g, groups)
        fd = g == "food"; within = C[np.ix_(fd, fd)][np.triu_indices(fd.sum(), 1)].mean()
        others = np.mean([C[np.ix_(g == d, g == d)][np.triu_indices((g == d).sum(), 1)].mean() for d in groups if d != "food"])
        for d in groups:
            rows.append(dict(dataset=ds, domain=d, clustering=before[d], clustering_cooc_removed=after[d]))
        out.setdefault("npmi", []).append(dict(dataset=ds, food_within_npmi=within, other_domains_within_npmi=others,
                                               slope=beta[0], r=np.corrcoef(x, y)[0, 1]))
    t1 = pd.DataFrame(rows); t1.to_csv(OUT / "food_tests_cooccurrence.csv", index=False)
    # T2 labels
    kt = pd.read_csv(CROWD).set_index("category").precision.reindex(cats)
    t2a = pd.DataFrame({"category": cats, "domain": g, "precision": kt.values})
    food = t2a[t2a.domain == "food"].sort_values("precision")
    drop = list(food.head(3).category)
    keep = np.array([c not in drop for c in cats]); g2 = g[keep]
    D2 = {k: v[np.ix_(keep, keep)] for k, v in D.items()}
    t2 = pd.DataFrame([dict(dataset=k, food_all9=gd(D[k], g, ["food"])["food"], food_without_3_lowest_precision=gd(D2[k], g2, ["food"])["food"])
                       for k in D])
    t2.to_csv(OUT / "food_tests_labels.csv", index=False); food.to_csv(OUT / "food_tests_food_precision.csv", index=False)
    # T3 exemplar consistency
    rows = []
    rng = np.random.default_rng(0)
    for ds in ("bv", "vedb"):
        z = np.load(HERE / "out" / "private" / "exemplar_sample" / f"{ds}.npz", allow_pickle=True)
        zc = list(z["categories"]); real = list(z["streams"]).index("real")
        for c in cats:
            m = (z["stream"] == real) & (z["cat"] == zc.index(c))
            if m.sum() < 100:
                continue
            X = z["emb"][m].astype(np.float32); X = X[rng.choice(len(X), 100, replace=False)]
            mu = X.mean(0); mu /= np.linalg.norm(mu)
            rows.append(dict(dataset=ds, category=c, domain=g[ix[c]], dispersion=float(1 - (X @ mu).mean())))
    t3 = pd.DataFrame(rows); t3.to_csv(OUT / "food_tests_dispersion.csv", index=False)
    # T4 ImageNet classes per category
    m = pd.read_csv(HERE / "mapping" / "map_imagenet.csv")
    t4 = m[m.category.isin(cats)].groupby("category").id.nunique().rename("imagenet_classes").reset_index()
    t4["domain"] = [g[ix[c]] for c in t4.category]; t4.to_csv(OUT / "food_tests_imagenet_classes.csv", index=False)
    # T5 individual children
    st = pd.read_csv(HERE / "results" / "open_renamed_things27" / "top_children_rdm_stats.csv")
    s = np.load(HERE / "out" / "private" / "open_renamed" / "sums_dinov3.npz", allow_pickle=True)
    ci = [list(s["categories"]).index(c) for c in cats]; subj = list(s["subjects"])
    rows = []
    for sb in st.subject:
        k = subj.index(sb); n = s["n_all"][k, ci]; ok = n >= 5
        if (ok & (g == "food")).sum() < 3:
            continue
        Mc = s["sum_all"][k, ci][ok] / n[ok][:, None]; gg = g[ok]
        Dc = DD.rdm(Mc); Dt = DD.rdm(pd.DataFrame(np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)["things__means"],
                                                  index=list(np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)["things__categories"])
                                                  ).loc[np.array(cats)[ok]].values.astype(float))
        rows.append(dict(subject=sb, food_categories=int((gg == "food").sum()), child_food=DV.gdelta(Dc, gg, ["food"])[0],
                         things_food=DV.gdelta(Dt, gg, ["food"])[0]))
    t5 = pd.DataFrame(rows); t5.to_csv(OUT / "food_tests_children.csv", index=False)
    # report
    pd.set_option("display.width", 200)
    print("T1 co-occurrence:"); print(pd.DataFrame(out["npmi"]).round(3).to_string(index=False))
    print(t1[t1.domain == "food"].round(2).to_string(index=False))
    print("\nT2 crowd precision, food:", food[["category", "precision"]].round(2).values.tolist(),
          "| other domains median:", round(t2a[t2a.domain != "food"].precision.median(), 2))
    print(t2.round(2).to_string(index=False))
    print("\nT3 dispersion (lower = exemplars more alike), median by domain:")
    print(t3.groupby(["dataset", "domain"]).dispersion.median().unstack(0).round(3))
    print("\nT4 ImageNet classes per category, median by domain:"); print(t4.groupby("domain").imagenet_classes.median())
    print("\nT5 children:", len(t5), "children; food clustering child > THINGS in", int((t5.child_food > t5.things_food).sum()),
          "| mean child", round(t5.child_food.mean(), 2), "vs THINGS", round(t5.things_food.mean(), 2))


if __name__ == "__main__":
    main()
