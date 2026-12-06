#!/usr/bin/env python3
"""Crowd study ratings -> per-crop and per-category validity, rater quality, agreement and reliability.

Inputs: out/private/responses/*.json  (DB dumps: {"W": worker_index_assignments, "R": prolific_responses}; one per
        study version: bv_objects_core182 = 182-page pilot, bv_objects_core182_parts = 4-part run)
        out/private/manifest.csv       (task crop -> category, bucket, Qwen format)
A rating: a crop shown on a saved page (trial_type 'page', field shown) is invalid (1) if the rater marked it
(trial_type 'invalid_drawing'), else valid (0). Check and practice crops are not ratings.
Outputs (out/private/crowd/):  ratings.csv (worker x crop), raters.csv, categories.csv, reliability.csv
  /data/j7yang/anaconda3/bin/python analyze_crowd.py [--complete-only] [--version bv_objects_core182_parts]

CATEGORY PRECISION RULE (fixed 2026-11-17, before the main data collection; 4 raters per crop):
  crop score    = share of the crop's raters who left it unmarked (valid): 0, .25, .5, .75, 1. A 2-2 tie scores .5.
  precision     = mean crop score over the category's crops (point estimate; 95% CI by bootstrap over crops).
  KEEP          = precision > THRESHOLD (.50): Qwen's label is right more often than wrong.
  tie check     = precision with every tie counted invalid (conservative) and valid (lenient); categories whose
                  keep/drop decision differs between the two are 'tie_sensitive' (resolve with rater-weighted scores
                  or an extra in-house rating).
  borderline    = |precision - THRESHOLD| <= BORDER (.15): candidates for a targeted second round with more crops.
  robustness    = main results rerun with precision >= STRICT (.70) and with categories weighted by precision.
  Raters: completed sessions only, excluded raters (missed checks) dropped. Toys, pictures and screens count as the
  object (as instructed).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "private"
DST = OUT / "crowd"
THRESHOLD, STRICT, BORDER, NBOOT = 0.50, 0.70, 0.15, 10_000
# 2026-11-18: bathtub withdrawn (a participant reported a crop of a naked child; crops quarantined, see screen_nudity.py)
DROP_CATEGORIES = {"bathtub"}


def load():
    rows, workers = [], []
    for f in sorted((OUT / "responses").glob("*.json")):
        d = json.loads(f.read_text())
        W = pd.DataFrame(d["W"]); W["version"] = f.stem; workers.append(W)
        R = pd.DataFrame(d["R"])
        R = R[~R.worker_id.str.match(r"^(preview|TEST|\{\{)")]
        P = R[R.trial_type == "page"].drop_duplicates(["worker_id", "class"], keep="last")
        inv = set(zip(R.loc[R.trial_type == "invalid_drawing", "worker_id"], R.loc[R.trial_type == "invalid_drawing", "filename"]))
        for p in P.to_dict("records"):
            for fn in p["shown"]:
                if fn.startswith("task/"):
                    rows.append(dict(version=f.stem, worker_id=p["worker_id"], category=p["class"], filename=fn,
                                     invalid=int((p["worker_id"], fn) in inv), rt_s=(p.get("reaction_time") or 0) / 1000,
                                     page=p["order_index"]))
    return pd.DataFrame(rows), pd.concat(workers, ignore_index=True)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(a, b):
    po = (a == b).mean(); pa, pb = a.mean(), b.mean(); pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--complete-only", action="store_true", help="only raters whose session is complete")
    ap.add_argument("--version", default="", help="only this study version (DB name), e.g. bv_objects_core182_parts")
    a = ap.parse_args()
    DST.mkdir(exist_ok=True)
    X, W = load()
    M = pd.read_csv(OUT / "manifest.csv"); M["filename"] = "task/" + M.category + "/" + M.item_id + ".jpg"
    X = X.drop(columns="category").merge(M[["filename", "category", "bucket", "qwen_format"]], on="filename", how="left")
    assert X.category.notna().all()
    X = X[~X.category.isin(DROP_CATEGORIES)]
    W = W.drop_duplicates("worker_id", keep="last").set_index("worker_id")
    X["status"] = X.worker_id.map(W.status)
    if a.complete_only:
        X = X[X.status == "complete"]
    if a.version:
        X = X[X.version == a.version]
    X["rater"] = X.worker_id.str[:6]
    X.to_csv(DST / "ratings.csv", index=False)

    # raters
    pg = X.groupby(["rater", "category"]).agg(rt=("rt_s", "first"), inv=("invalid", "sum")).reset_index()
    R = X.groupby("rater").agg(version=("version", "first"), status=("status", "first"), pages=("category", "nunique"),
                               crops=("invalid", "size"), invalid_share=("invalid", "mean")).join(
        pg.groupby("rater").rt.median().rename("median_s_page"))
    R["depicted_invalid"] = X[X.qwen_format != "real"].groupby("rater").invalid.mean()
    R["real_invalid"] = X[X.qwen_format == "real"].groupby("rater").invalid.mean()
    R.to_csv(DST / "raters.csv")
    print("RATERS\n", R.round(2).to_string())

    # coverage
    n = X.groupby("filename").size()
    print(f"\nCOVERAGE: {X.filename.nunique():,} of {len(M):,} crops rated; ratings per crop {n.value_counts().sort_index().to_dict()}")

    # pairwise agreement on shared crops
    piv = X.pivot_table(index="filename", columns="rater", values="invalid")
    out = []
    for r1, r2 in itertools.combinations(piv.columns, 2):
        s = piv[[r1, r2]].dropna()
        if len(s) >= 100:
            out.append(dict(r1=r1, r2=r2, n=len(s), agree=(s[r1] == s[r2]).mean(), kappa=kappa(s[r1].values, s[r2].values)))
    A = pd.DataFrame(out)
    print("\nPAIRWISE AGREEMENT (>= 100 shared crops)\n", A.round(2).to_string(index=False))

    # category-level reliability: per rater, each category's invalid share on the crops two raters share; correlate
    # across categories, then Spearman-Brown to k raters (rater noise only: same crops for both)
    rel = []
    for r1, r2 in itertools.combinations(piv.columns, 2):
        s = piv[[r1, r2]].dropna()
        if len(s) < 100:
            continue
        c = s.join(M.set_index("filename").category).groupby("category").mean()
        c = c[s.join(M.set_index("filename").category).groupby("category").size() >= 10]
        if len(c) >= 15:
            rel.append(dict(r1=r1, r2=r2, categories=len(c), r=c[r1].corr(c[r2])))
    REL = pd.DataFrame(rel)
    if len(REL):
        r1 = REL.r.mean()
        sb = {k: k * r1 / (1 + (k - 1) * r1) for k in (1, 2, 3, 4, 5)}
        REL.to_csv(DST / "reliability.csv", index=False)
        print("\nCATEGORY-LEVEL RELIABILITY (correlation across categories of two raters' invalid share, same crops)\n",
              REL.round(2).to_string(index=False))
        print(" mean single-rater r = %.2f; Spearman-Brown for k raters: %s" % (r1, {k: round(v, 2) for k, v in sb.items()}))

    # categories: the precision rule in the docstring. Decisions use completed, non-excluded raters only.
    D = X[X.status == "complete"]
    crop = D.groupby(["category", "filename"]).agg(p_inv=("invalid", "mean"), n=("invalid", "size")).reset_index()
    crop["score"] = 1 - crop.p_inv                                  # share valid; a 2-2 tie = .5
    crop["tie"] = crop.score == .5
    crop["score_cons"] = np.where(crop.tie, 0.0, (crop.score > .5).astype(float))   # majority, ties invalid
    crop["score_len"] = np.where(crop.tie, 1.0, (crop.score > .5).astype(float))    # majority, ties valid
    C = crop.groupby("category").agg(crops=("filename", "size"), ratings=("n", "sum"), min_raters=("n", "min"),
                                    precision=("score", "mean"), ties=("tie", "sum"),
                                    precision_ties_invalid=("score_cons", "mean"), precision_ties_valid=("score_len", "mean"))
    rng = np.random.default_rng(0)
    ci = {}
    for c, g in crop.groupby("category"):
        v = g.score.values; b = v[rng.integers(0, len(v), (NBOOT, len(v)))].mean(1)
        ci[c] = np.percentile(b, [2.5, 97.5])
    C["ci_lo"] = [ci[c][0] for c in C.index]; C["ci_hi"] = [ci[c][1] for c in C.index]
    C["keep"] = C.precision > THRESHOLD
    C["tie_sensitive"] = (C.precision_ties_invalid > THRESHOLD) != (C.precision_ties_valid > THRESHOLD)
    C["borderline"] = (C.precision - THRESHOLD).abs() <= BORDER
    C["keep_strict"] = C.precision >= STRICT
    C["invalid_share"] = crop.groupby("category").p_inv.mean()
    C["depicted_share"] = M[M.qwen_format != "real"].groupby("category").size().reindex(C.index, fill_value=0) / \
        M.groupby("category").size().reindex(C.index)
    C.sort_values("precision").to_csv(DST / "categories.csv")
    print(f"\nCATEGORIES ({len(D.rater.unique())} completed raters): {len(C)}; raters per crop {crop.n.value_counts().sort_index().to_dict()}; "
          f"median precision {C.precision.median():.2f}")
    print(f" keep (> {THRESHOLD}): {C.keep.sum()}; drop: {(~C.keep).sum()}; tie-sensitive: {C.tie_sensitive.sum()}; "
          f"borderline (±{BORDER}): {C.borderline.sum()}; keep at >= {STRICT}: {C.keep_strict.sum()}")
    print(" lowest:", C.precision.sort_values().head(12).round(2).to_dict())
    print(" corr(category invalid share, Qwen depicted share) = %.2f" % C.invalid_share.corr(C.depicted_share))
    F = X.groupby(["version", "qwen_format"]).invalid.mean().unstack().round(2)
    print("\nINVALID SHARE BY QWEN FORMAT (toys/pictures should count as valid)\n", F.to_string())


if __name__ == "__main__":
    main()
