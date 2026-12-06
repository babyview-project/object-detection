#!/usr/bin/env python3
"""Check of the WordNet mapping (THINGS, LVIS, ImageNet) on the 182 core categories: a review sheet and a sensitivity check.

Review sheet (mapping/review_core.{xlsx,csv}): one row per matched dataset item (category x dataset x item), with the
item's WordNet definition, hypernym distance, exemplars and share of the category's exemplars, and an automatic flag:
  broad      the category is a broad (superordinate) name whose matches are different kinds of thing (BROAD below);
             every item of it is flagged
  loose      a hand-listed poor fit (LOOSE below: the item is not what a person would call by the category name)
  distant    hypernym distance >= 3 and not an animal (WordNet chains for artifacts this long usually leave the
             everyday meaning: container <- motorcycle; animal species chains are long but correct: fish <- tench)
  no_exact   THINGS / LVIS only: the category has no same-meaning item there and this item is not distance 1
suggested = keep (no flag) / drop (loose) / check (broad, distant, no_exact); reviewer columns are left blank.

Sensitivity (results/crossdataset_renamed[_things27]_core/mapping_sensitivity*.csv), DINOv3, Fig 6A's measure
(between - within domain distance / SD of all distances; SE from 10,000 within-domain bootstrap draws; BH across the
four BabyView comparisons):
  full              the 182 core categories, tables as built (reproduces Fig 6A)
  drop_flagged      without the broad categories and the categories with a loose match in any dataset
  clean_items       comparison-dataset means rebuilt from the unflagged items only; categories left with no item drop

  QOV_LABELS=renamed [QOV_DOMAINS=things27] /data/j7yang/anaconda3/bin/python mapping_review.py [--sheet] [--sens]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
MAP = HERE / "mapping"
CD = HERE.parents[1] / "analysis" / "comparison-datasets" / "outputs" / "mapping"
THINGS = Path("/data2/dataset/babyview/related_data/things/embeddings")
_T = "_things27" if os.environ.get("QOV_DOMAINS", "cdi") == "things27" else ""
RES = HERE / "results" / f"crossdataset_renamed{_T}_core"
DSETS = ["bv", "vedb", "things", "lvis", "imagenet"]
COMP = ["things", "lvis", "imagenet"]
N_BOOT, SEED = 10000, 0

# broad names: WordNet pools different kinds of thing under them (decided from the 2026-11-17 inspection of every match)
BROAD = {"appliance", "board", "building", "cloth", "container", "decoration", "fruit", "garment", "utensil",
         "vegetable", "stick", "post"}
# poor single fits: (category, dataset, item name as in map_*.csv)
LOOSE = {("screw", "lvis", "bolt"), ("bubble", "lvis", "shaving_cream"), ("plant", "lvis", "carnation"),
         ("plant", "imagenet", "daisy"), ("plant", "imagenet", "yellow lady's slipper"),
         ("potato", "imagenet", "mashed potato"), ("cracker", "imagenet", "pretzel"),
         ("sandwich", "imagenet", "cheeseburger"), ("sandwich", "imagenet", "hotdog"), ("jar", "imagenet", "beaker"),
         ("pot", "imagenet", "caldron"), ("oven", "imagenet", "rotisserie"), ("post", "imagenet", "maypole"),
         ("clip", "imagenet", "hair slide"), ("mirror", "imagenet", "car mirror"), ("rug", "imagenet", "prayer rug"),
         ("rug", "lvis", "runner_(carpet)"), ("tent", "lvis", "cabana"), ("cap", "things", "shower cap"),
         ("cap", "imagenet", "shower cap"), ("cap", "imagenet", "mortarboard"), ("cap", "imagenet", "bathing cap"),
         ("belt", "imagenet", "seat belt"), ("box", "imagenet", "mailbox"), ("box", "imagenet", "safe"),
         ("can", "imagenet", "milk can"), ("controller", "things", "valve"), ("glove", "imagenet", "mitten"),
         ("goat", "imagenet", "ibex"), ("knife", "imagenet", "letter opener"), ("light", "imagenet", "torch"),
         ("scarf", "imagenet", "feather boa"), ("soup", "imagenet", "consomme"), ("wheel", "imagenet", "potter's wheel"),
         ("wheel", "imagenet", "paddlewheel"), ("bag", "lvis", "nosebag_(for_animals)"), ("bag", "lvis", "saddlebag"),
         ("bag", "lvis", "beanbag"), ("bag", "lvis", "sleeping_bag"), ("bag", "imagenet", "sleeping bag"),
         ("bag", "imagenet", "mailbag"), ("hat", "imagenet", "bearskin"), ("gun", "imagenet", "cannon"),
         ("building", "lvis", "kennel")}


def core():
    return [l.strip() for l in open(DATA / "included_categories_qwen_core.txt") if l.strip()]


def items():
    from nltk.corpus import wordnet as wn
    CORE = set(core())
    dom = pd.read_csv(HERE / "out" / "private" / "open_renamed" / "categories.csv", index_col=0).domain
    rows = []
    for ds in COMP:
        m = pd.read_csv(MAP / f"map_{ds}.csv")
        m = m[m.category.isin(CORE)].copy()
        m["dataset"] = ds
        m["share"] = m.n_exemplars / m.groupby("category").n_exemplars.transform("sum")
        exact = m.groupby("category").hypernym_distance.transform("min") == 0
        lex = m.synset.map(lambda s: wn.synset(s).lexname() if isinstance(s, str) else "")
        m["definition"] = m.synset.map(lambda s: wn.synset(s).definition() if isinstance(s, str) else "")
        flag = []
        for r, ex, lx in zip(m.itertuples(), exact, lex):
            f = []
            if r.category in BROAD:
                f.append("broad")
            if (r.category, ds, str(r.name)) in LOOSE:
                f.append("loose")
            if r.hypernym_distance >= 3 and lx != "noun.animal":
                f.append("distant")
            if ds != "imagenet" and not ex and r.hypernym_distance >= 2:
                f.append("no_exact")
            flag.append(" ".join(f))
        m["flag"] = flag
        m["domain"] = m.category.map(dom)
        rows.append(m)
    A = pd.concat(rows, ignore_index=True)
    A["suggested"] = np.where(A.flag == "", "keep", np.where(A.flag.str.contains("loose"), "drop", "check"))
    return A


def sheet():
    A = items()
    A["reviewer_keep"] = ""; A["reviewer_note"] = ""
    A = A.assign(o=(A.suggested == "keep").astype(int)).sort_values(["o", "category", "dataset", "n_exemplars"],
                                                                    ascending=[True, True, True, False]).drop(columns="o")
    cols = ["category", "domain", "dataset", "name", "definition", "hypernym_distance", "n_exemplars", "share", "flag",
            "suggested", "reviewer_keep", "reviewer_note", "synset", "anchor", "id"]
    A = A[cols]; A["share"] = A.share.round(3)
    A.to_csv(MAP / "review_core.csv", index=False)
    with pd.ExcelWriter(MAP / "review_core.xlsx", engine="openpyxl") as w:
        A.to_excel(w, sheet_name="items", index=False)
        s = A.groupby(["category", "dataset"]).agg(items=("name", "size"), flagged=("flag", lambda x: (x != "").sum()),
                                                   exemplars=("n_exemplars", "sum")).unstack("dataset").fillna(0).astype(int)
        s.columns = [f"{b}_{a}" for a, b in s.columns]
        s.to_excel(w, sheet_name="by_category")
        ws = w.sheets["items"]; ws.freeze_panes = "B2"
        from openpyxl.worksheet.datavalidation import DataValidation
        dv = DataValidation(type="list", formula1='"yes,no,unsure"', allow_blank=True); ws.add_data_validation(dv)
        dv.add(f"K2:K{len(A) + 1}")
        for col, wd in zip("ABCDEFGHIJKL", (14, 16, 9, 24, 60, 8, 10, 7, 16, 10, 12, 30)):
            ws.column_dimensions[col].width = wd
    print(f"review sheet: {len(A)} items; suggested {A.suggested.value_counts().to_dict()}; "
          f"flags {A.flag[A.flag != ''].str.split().explode().value_counts().to_dict()}")
    return A


def comp_tables(keep_ids):
    """DINOv3 means for THINGS / LVIS / ImageNet from the kept items only (keep_ids: dataset -> set of item ids)."""
    out = {}
    th = pd.read_csv(THINGS / "things_dinov3_concept_mean_raw.csv").set_index("concept"); n = th.pop("n_images")
    src = {"things": ({c: v * n[c] for c, v in zip(th.index, th.values)}, n.to_dict())}
    z = np.load(CD / "imagenet_class_embeddings_dinov3.npz", allow_pickle=True)
    src["imagenet"] = (dict(zip(z["wnids"], z["sums"])), dict(zip(z["wnids"], z["counts"])))
    z = np.load(CD / "lvis_category_embeddings_dinov3.npz", allow_pickle=True)
    s, c = dict(zip(z["category_ids"].tolist(), z["sums"])), dict(zip(z["category_ids"].tolist(), z["counts"]))
    e = HERE / "out" / "crossdataset" / "lvis_extra_category_embeddings_dinov3.npz"
    if e.exists():
        e = np.load(e, allow_pickle=True); s.update(zip(e["category_ids"].tolist(), e["sums"])); c.update(zip(e["category_ids"].tolist(), e["counts"]))
    src["lvis"] = (s, c)
    for ds in COMP:
        m = pd.read_csv(MAP / f"map_{ds}.csv")
        if ds == "lvis":
            m["id"] = m.id.astype(int)
        sums, counts = src[ds]; S, N = {}, {}
        for r in m.itertuples():
            key = str(r.id) if ds != "lvis" else int(r.id)
            if key not in keep_ids[ds] or r.id not in sums or counts.get(r.id, 0) <= 0:
                continue
            S[r.category] = S.get(r.category, 0) + sums[r.id]; N[r.category] = N.get(r.category, 0) + counts[r.id]
        out[ds] = pd.DataFrame({k: S[k] / N[k] for k in S}).T
    return out


def measure(T, cs, dom, label):
    zr = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-10)
    D = {d: squareform(pdist(zr(T[d].loc[cs].values.astype(float)), "cosine")) for d in DSETS}
    sem = np.array([dom.get(c, "other") for c in cs])
    rng = np.random.default_rng(SEED); by = {s: np.flatnonzero(sem == s) for s in sorted(set(sem))}
    B = [np.concatenate([rng.choice(v, len(v)) for v in by.values()]) for _ in range(N_BOOT)]

    def cl(Dm, ix):
        i, j = np.triu_indices(len(ix), 1); a, b = ix[i], ix[j]; ok = a != b
        same = sem[a][ok] == sem[b][ok]; x = Dm[a[ok], b[ok]]
        return (x[~same].mean() - x[same].mean()) / x.std()
    full = np.arange(len(cs))
    pt = {d: cl(D[d], full) for d in DSETS}
    bs = {d: np.array([cl(D[d], ix) for ix in B]) for d in DSETS}
    up = np.triu_indices(len(cs), 1)
    rows = [dict(variant=label, dataset=d, categories=len(cs), delta_sd=pt[d], se=bs[d].std(ddof=1),
                 rho_with_bv=stats.spearmanr(D[d][up], D["bv"][up]).statistic) for d in DSETS]
    diffs = []
    for d in DSETS[1:]:
        x = bs["bv"] - bs[d]
        diffs.append(dict(variant=label, pair=f"bv - {d}", diff=pt["bv"] - pt[d], se=x.std(ddof=1),
                          p_boot=max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))))
    df = pd.DataFrame(diffs); p = df.p_boot.values; o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; qq = np.empty_like(q); qq[o] = np.minimum(q, 1); df["q_bh"] = qq
    return pd.DataFrame(rows), df


def sens():
    A = items()
    dom = pd.read_csv(HERE / "out" / "private" / f"open_renamed{_T}" / "categories.csv", index_col=0).domain.to_dict()
    z = np.load(HERE / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    T = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in DSETS}
    CORE = core()
    out, dif = [], []
    r, d = measure(T, CORE, dom, "full"); out.append(r); dif.append(d)
    bad = set(A[A.flag.str.contains("broad|loose")].category)
    cs = [c for c in CORE if c not in bad]
    r, d = measure(T, cs, dom, "drop_flagged"); out.append(r); dif.append(d)
    keep = {ds: set(A[(A.dataset == ds) & (A.flag == "")].id.astype(int if ds == "lvis" else str)) for ds in COMP}
    T2 = dict(T); T2.update(comp_tables(keep))
    cs = [c for c in CORE if all(c in T2[ds].index for ds in COMP)]
    r, d = measure(T2, cs, dom, "clean_items"); out.append(r); dif.append(d)
    R, Dd = pd.concat(out), pd.concat(dif)
    R.to_csv(RES / "mapping_sensitivity.csv", index=False); Dd.to_csv(RES / "mapping_sensitivity_differences.csv", index=False)
    print(f"dropped categories ({len(bad)}): {sorted(bad)}")
    print(R.pivot(index="dataset", columns="variant", values="delta_sd").loc[DSETS, ["full", "drop_flagged", "clean_items"]].round(3))
    print(R.groupby("variant").categories.first().to_dict())
    print(Dd.round(3).to_string(index=False))
    print(R.pivot(index="dataset", columns="variant", values="rho_with_bv").loc[DSETS[1:]].round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", action="store_true"); ap.add_argument("--sens", action="store_true")
    a = ap.parse_args()
    if a.sheet:
        sheet()
    if a.sens:
        sens()
