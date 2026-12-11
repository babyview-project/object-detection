#!/usr/bin/env python3
"""Frequency and similarity results on the main set (2026-11-22).

Every main-text result uses one category set: data/included_categories_qwen_core.txt (152 categories: the cross-dataset
core, restricted to the categories that pass the crowd validity study). The RDM, clustering and control analyses read
that list under QOV_CATS=core; this script computes the remaining main-text numbers on the same set:

1. Long tail: frame prevalence of each main-set category in BabyView and VEDB (share of all frames with the category),
   power-law fits (make_subject_figures.fit, as before), all formats and real objects, overall and per domain (>= 5).
2. Category-wise similarity of BabyView to THINGS, LVIS, ImageNet and VEDB: cosine between the category's BabyView and
   other-dataset DINOv3 means, each dataset z-scored within the main set (the RDMs' preprocessing); per domain the median
   with a 95% bootstrap CI over categories (10,000 draws); Spearman between similarity to LVIS and to THINGS.

  QOV_LABELS=renamed [QOV_DOMAINS=things27] python main_set.py
Outputs: results/main_set[_things27]/{prevalence,long_tail_powerlaw,similarity_categorywise,similarity_by_domain,
similarity_summary}.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from make_subject_figures import fit

HERE = Path(__file__).resolve().parent
T = "_things27" if os.environ.get("QOV_DOMAINS", "cdi") == "things27" else ""
PRIV = HERE / "out" / "private"
OUT = HERE / "results" / f"main_set{T}"
MAIN = [l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()]
DOM = pd.read_csv(PRIV / f"open_renamed{T}" / "categories.csv", index_col=0).domain.to_dict()
DOM = {c: ("other" if str(d).startswith("other") else d) for c, d in DOM.items()}   # THINGS-27 singletons pooled for display
OTHERS = ("things", "lvis", "imagenet", "vedb")
N_BOOT, SEED = 10_000, 0


def prevalence(root, p):
    f = pd.read_csv(root / "frames_by_child.csv"); n = pd.read_csv(root / "frames_total.csv").frames.sum()
    return (f.groupby("cat")[f"frames_{p}"].sum() / n).reindex(MAIN).fillna(0)


def zrows(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-10)


def median_ci(v, rng):
    bs = np.median(rng.choice(v, (N_BOOT, len(v))), axis=1)
    return np.median(v), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    roots = {"bv": PRIV / f"open_renamed{T}", "vedb": PRIV / f"open_vedb_renamed{T}"}
    P = pd.DataFrame({f"{k}_{p}": prevalence(r, p) for k, r in roots.items() for p in ("all", "real")})
    P["domain"] = [DOM.get(c, "other") for c in P.index]
    P.to_csv(OUT / "prevalence.csv", index_label="category")
    fits = []
    for k in roots:
        for p in ("all", "real"):
            v = P[f"{k}_{p}"]
            for d, vv in [("all", v)] + [(d, v[P.domain == d]) for d in sorted(P.domain.unique())]:
                vv = vv[vv > 0]
                if len(vv) >= 5:
                    _, a, _, r2 = fit(vv.values)
                    fits.append(dict(dataset=k, formats=p, domain=d, n=len(vv), alpha=a, r2_log=r2))
    fits = pd.DataFrame(fits); fits.to_csv(OUT / "long_tail_powerlaw.csv", index=False)
    print(fits[fits.domain == "all"].round(3).to_string(index=False))

    z = np.load(HERE / "out" / f"crossdataset_renamed{T}" / "tables_dinov3.npz", allow_pickle=True)
    TB = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in ("bv",) + OTHERS}
    missing = {k: sorted(set(MAIN) - set(t.index)) for k, t in TB.items() if set(MAIN) - set(t.index)}
    assert not missing, missing
    Zb = zrows(TB["bv"].loc[MAIN].values.astype(float))
    rows = []
    for o in OTHERS:
        Zo = zrows(TB[o].loc[MAIN].values.astype(float))
        cos = (Zb * Zo).sum(1) / (np.linalg.norm(Zb, axis=1) * np.linalg.norm(Zo, axis=1))
        rows.append(pd.DataFrame({"category": MAIN, "other": o, "cosine": cos, "domain": [DOM.get(c, "other") for c in MAIN]}))
    cw = pd.concat(rows, ignore_index=True); cw.to_csv(OUT / "similarity_categorywise.csv", index=False)
    rng = np.random.default_rng(SEED); rows = []
    for o, g0 in cw.groupby("other"):
        for d, g in [("ALL", g0)] + list(g0.groupby("domain")):
            m, lo, hi = median_ci(g.cosine.values, rng)
            rows.append(dict(other=o, domain=d, categories=len(g), median=m, ci_low=lo, ci_high=hi))
    S = pd.DataFrame(rows); S.to_csv(OUT / "similarity_by_domain.csv", index=False)
    w = cw.pivot(index="category", columns="other", values="cosine")
    summ = [dict(measure=f"spearman similarity to {a} vs to {b}", value=stats.spearmanr(w[a], w[b]).statistic, n=len(w))
            for a, b in (("lvis", "things"), ("imagenet", "things"), ("vedb", "things"), ("vedb", "lvis"))]
    top = w[list(OTHERS)].idxmax(axis=1)                    # which dataset is most similar to BabyView, per category
    summ += [dict(measure=f"share of categories most similar in {o}", value=(top == o).mean(), n=len(w)) for o in OTHERS]
    summ += [dict(measure="share of categories more similar in vedb than lvis", value=(w.vedb > w.lvis).mean(), n=len(w))]
    low = w[list(OTHERS)].idxmin(axis=1)                    # least similar dataset, per category (Fig. 4 text)
    summ += [dict(measure=f"share of categories least similar in {o}", value=(low == o).mean(), n=len(w)) for o in OTHERS]
    summ += [dict(measure="median range across datasets", value=(w.max(axis=1) - w.min(axis=1)).median(), n=len(w))]
    mean4 = w[list(OTHERS)].mean(axis=1)                    # mean over the four datasets, its range within each domain
    for d, g in mean4.groupby(cw.drop_duplicates("category").set_index("category").domain.reindex(mean4.index)):
        summ += [dict(measure=f"min mean similarity over datasets, {d}", value=g.min(), n=len(g)),
                 dict(measure=f"max mean similarity over datasets, {d}", value=g.max(), n=len(g))]
    pd.DataFrame(summ).to_csv(OUT / "similarity_summary.csv", index=False)
    print(S.round(3).to_string(index=False)); print(pd.DataFrame(summ).round(3).to_string(index=False))
    for o in ("things", "lvis"):
        c = cw[cw.other == o].sort_values("cosine")
        print(o, "least:", ", ".join(f"{r.category} {r.cosine:.2f}" for r in c.head(8).itertuples()))
        print(o, "most: ", ", ".join(f"{r.category} {r.cosine:.2f}" for r in c.tail(8)[::-1].itertuples()))


if __name__ == "__main__":
    main()
