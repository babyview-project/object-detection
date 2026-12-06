#!/usr/bin/env python3
"""Qwen vs YOLOE replication on the original 129 categories, current measures, DINOv3 only (2026-11-24).

Rebuilds results/replication_129_qwen_vs_yoloe.csv (kept as the old record; its inputs were removed 2026-11-15) with the
revision's definitions. Output: results/replication_129_qwen_vs_yoloe_v2.csv (aggregate numbers only).

Rows
  YOLOE + CLIP (first submission)  868-hour release, YOLOE boxes with CLIP image-text cosine > .27. Category means:
      analysis/manuscript-2026/exemplar_set_embeddings/valid129/bv_dinov3_exemplar_avg_raw_within_valid129.csv (mean of
      L2-normalized DINOv3 ViT-B/16 crop vectors; its z-scored twin is the shared data_manuscript file). Prevalence:
      data/shared_data_manuscript_2026/inputs/long_tailed_dist_prop_included_categories_filtered-0.27_valid129.csv
      (frames with >= 1 CLIP-passing detection of the category / 1,715,977 frames with >= 1 CLIP-passing YOLOE detection
      of any class).
  YOLOE + CLIP (2025.2, 1 frame / 5 s)  extra row: the YOLOE run behind the old table (same frames as Qwen), so the old
      raw-delta numbers can be checked. Means: exemplar_set_embeddings/2025.2_5s/valid129/; prevalence:
      main_results_valid129s_2025.2_5s/results/long_tailed_dist_prop_included_categories_filtered-0.27_valid129.csv
      (denominator 282,985 frames with >= 1 CLIP-passing detection).
  Qwen, all formats / Qwen, real only  2025.2 Qwen3.8-27B run, renamed labels. Means: pooled per-child sums
      out/private/open_renamed/sums_dinov3.npz (sum_all/n_all, sum_real/n_real over the 35 children; as
      domainwise_versions.pooled). Prevalence: out/private/open_renamed/frames_by_child.csv (frames_all / frames_real,
      binary per frame) / frames_total.csv (ALL 1,030,672 sampled frames, build_frames_total.py).
  THINGS (every row): THINGS concept means by exact concept name (the first submission's THINGS table,
      exemplar_set_embeddings/valid129/things_dinov3_exemplar_avg_raw_within_valid129.csv; equal to the current
      /data2/.../things/embeddings concept means, cosine >= .9996). The revision's WordNet-pooled THINGS table is not
      used: it folds bowl, carrot and lamp into container / vegetable / light, so it has no row for them.

Categories: data/shared_data_manuscript_2026/category_lists/included_categories_valid129.txt, CDI domains from
data/vocabulary_lists/included_categories_valid129_with_semantic.csv. Matched to Qwen's renamed open-set categories by
exact name, plus one hand match (HAND: vacuum -> vacuum cleaner). Dropped from every row (so all rows use one set):
categories with no Qwen open-set category (ankle, chips, coffee, gum, hamburger, mitten, motorcycle, nail, pickle,
shower, sprinkler, tooth, toy -- below the open-set floor of 300 boxes / 10 children, or the generic "toy"), and
categories with < 30 Qwen real-format crops (the minimum of build_crossdataset_tables.bv_tables: alligator, 29).

Measures (DINOv3 only)
  alpha_long_tail   power-law exponent of BabyView frame prevalence over the n categories: OLS of log prevalence on log
                    rank, alpha = -slope (make_subject_figures.fit, as results/main_set*/long_tail_powerlaw.csv).
                    The denominator only shifts the intercept, so alpha does not depend on it.
  rdm_spearman      Spearman between the upper triangles of BabyView's and THINGS's RDMs (cosine distance between
                    category means z-scored across the n categories; data_driven_clusters.rdm).
  dsd_*             domain clustering Delta/SD = (mean between-domain - mean within-domain distance) / SD of all
                    distances (data_driven_clusters.dsd), BabyView, THINGS and BabyView - THINGS; 95% percentile CI,
                    SE and two-sided p from 2,000 resamples of categories within domains (self-pairs dropped), the same
                    resample for both datasets and (seed 0, same n) the same draws for every row.
  raw_delta_*       the old measure (mean between - mean within distance, not divided by SD), same bootstrap.
The script also prints the old-table check: the 2025.2-5s YOLOE row on all 129 categories (raw delta and Spearman).

  cd analysis/qwen-open-vocab && /data/j7yang/anaconda3/envs/vislearnlabpy/bin/python replication_129_v2.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import squareform

from data_driven_clusters import dsd, rdm
from make_subject_figures import fit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = ROOT / "data" / "shared_data_manuscript_2026"
EMB = ROOT / "analysis" / "manuscript-2026" / "exemplar_set_embeddings"
MS5 = ROOT / "analysis" / "manuscript-2026" / "main_results_valid129s_2025.2_5s" / "results"
OPEN = HERE / "out" / "private" / "open_renamed"
OUT = HERE / "results" / "replication_129_qwen_vs_yoloe_v2.csv"
HAND = {"vacuum": "vacuum cleaner"}
MIN_N, N_BOOT, SEED = 30, 2000, 0


def means_csv(path):
    d = pd.read_csv(path)
    d["category"] = d.category.astype(str).str.strip().str.lower()
    return d.set_index("category").filter(like="dim_").astype(float)


def raw_delta(D, g, ix=None):
    ix = np.arange(len(g)) if ix is None else ix
    i, j = np.triu_indices(len(ix), 1); a, b = ix[i], ix[j]; ok = a != b
    same = g[a][ok] == g[b][ok]; x = D[a[ok], b[ok]]
    return x[~same].mean() - x[same].mean()


def boots(g, rng):
    by = [np.flatnonzero(g == s) for s in np.unique(g)]
    return [np.concatenate([rng.choice(v, len(v)) for v in by]) for _ in range(N_BOOT)]


def spearman(D1, D2):
    return stats.spearmanr(squareform(D1, checks=False), squareform(D2, checks=False))[0]


def main():
    c129 = [l.strip().lower() for l in open(SHARED / "category_lists" / "included_categories_valid129.txt") if l.strip()]
    dom = pd.read_csv(ROOT / "data" / "vocabulary_lists" / "included_categories_valid129_with_semantic.csv")
    dom = dict(zip(dom.category.str.strip().str.lower(), dom.cdi_semantic))
    s = np.load(OPEN / "sums_dinov3.npz", allow_pickle=True)
    qcats = list(s["categories"])
    Sa, Sr = s["sum_all"].astype(float).sum(0), s["sum_real"].astype(float).sum(0)
    na, nr = s["n_all"].astype(float).sum(0), s["n_real"].astype(float).sum(0)
    qname = {c: HAND.get(c, c) for c in c129}
    unmatched = [c for c in c129 if qname[c] not in qcats]
    low = [c for c in c129 if c not in unmatched and min(na[qcats.index(qname[c])], nr[qcats.index(qname[c])]) < MIN_N]
    cats = [c for c in c129 if c not in unmatched and c not in low]
    print(f"{len(cats)} of {len(c129)} categories; no Qwen category: {unmatched}; < {MIN_N} Qwen crops: {low}; "
          f"hand-matched: {HAND}")
    g = np.array([dom[c] for c in cats])
    qi = [qcats.index(qname[c]) for c in cats]

    # THINGS (exact concept names), one table for every row
    things = means_csv(EMB / "valid129" / "things_dinov3_exemplar_avg_raw_within_valid129.csv")
    Dt = rdm(things.loc[cats].values)

    # prevalence
    fbc = pd.read_csv(OPEN / "frames_by_child.csv"); ntot = pd.read_csv(OPEN / "frames_total.csv").frames.sum()
    qprev = {p: fbc.groupby("cat")[f"frames_{p}"].sum().reindex([qname[c] for c in cats]).values / ntot
             for p in ("all", "real")}
    y1 = pd.read_csv(SHARED / "inputs" / "long_tailed_dist_prop_included_categories_filtered-0.27_valid129.csv")
    y5 = pd.read_csv(MS5 / "long_tailed_dist_prop_included_categories_filtered-0.27_valid129.csv")

    rows_in = [
        ("YOLOE + CLIP (first submission)", "868-hour release, YOLOE + CLIP > .27",
         means_csv(EMB / "valid129" / "bv_dinov3_exemplar_avg_raw_within_valid129.csv").loc[cats].values,
         y1.set_index("category").proportion.reindex(cats).values, int(y1.total_frames.iloc[0]),
         "frames with >= 1 CLIP-passing YOLOE detection (any class)"),
        ("YOLOE + CLIP (2025.2, 1 frame / 5 s)", "2025.2 release at 1 frame / 5 s, YOLOE + CLIP > .27 (old-table run)",
         means_csv(EMB / "2025.2_5s" / "valid129" / "bv_dinov3_exemplar_avg_raw_within_valid129.csv").loc[cats].values,
         y5.set_index("category").proportion.reindex(cats).values, int(y5.total_frames.iloc[0]),
         "frames with >= 1 CLIP-passing YOLOE detection (any class)"),
        ("Qwen, all formats", "2025.2 release at 1 frame / 5 s, Qwen3.8-27B, renamed labels",
         Sa[qi] / na[qi, None], qprev["all"], int(ntot), "all sampled frames"),
        ("Qwen, real only", "2025.2 release at 1 frame / 5 s, Qwen3.8-27B, renamed labels, format real",
         Sr[qi] / nr[qi, None], qprev["real"], int(ntot), "all sampled frames"),
    ]
    rows = []
    for name, source, M, prev, denom, denom_def in rows_in:
        assert np.isfinite(M).all() and (prev > 0).all(), name
        Db = rdm(M)
        _, alpha, _, r2 = fit(np.asarray(prev, float))
        B = boots(g, np.random.default_rng(SEED))
        r = dict(row=name, source=source, n_categories=len(cats), n_domains=len(set(g)),
                 prevalence_denominator=denom, prevalence_denominator_def=denom_def,
                 alpha_long_tail=alpha, alpha_r2_log=r2, rdm_spearman_bv_things=spearman(Db, Dt))
        for meas, f in (("dsd", dsd), ("raw_delta", raw_delta)):
            bb = np.array([f(Db, g, ix) for ix in B]); bt = np.array([f(Dt, g, ix) for ix in B]); x = bb - bt
            r.update({f"{meas}_bv": f(Db, g), f"{meas}_things": f(Dt, g), f"{meas}_bv_minus_things": f(Db, g) - f(Dt, g),
                      f"{meas}_diff_se": x.std(ddof=1), f"{meas}_diff_ci_low": np.percentile(x, 2.5),
                      f"{meas}_diff_ci_high": np.percentile(x, 97.5),
                      f"{meas}_diff_p": max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x)),
                      f"{meas}_bv_se": bb.std(ddof=1), f"{meas}_things_se": bt.std(ddof=1)})
        rows.append(r)
    out = pd.DataFrame(rows)
    out["dropped_categories"] = "; ".join(unmatched + low)
    out["hand_matched"] = "; ".join(f"{k} -> {v}" for k, v in HAND.items())
    out.to_csv(OUT, index=False)
    show = ["row", "alpha_long_tail", "rdm_spearman_bv_things", "dsd_bv", "dsd_things", "dsd_bv_minus_things",
            "dsd_diff_ci_low", "dsd_diff_ci_high", "raw_delta_bv", "raw_delta_things", "raw_delta_bv_minus_things"]
    print(out[show].round(4).to_string(index=False))
    print(f"-> {OUT}")

    # old-table check: 2025.2-5s YOLOE on all 129 categories, raw delta (old table: .1831, .0688, .1143; rho .4019)
    g129 = np.array([dom[c] for c in c129])
    t129 = rdm(things.loc[c129].values)
    for tag in ("valid129", "2025.2_5s/valid129"):
        b129 = rdm(means_csv(EMB / tag / "bv_dinov3_exemplar_avg_raw_within_valid129.csv").loc[c129].values)
        print(f"check {tag}, 129 categories: raw delta BV {raw_delta(b129, g129):.4f}, THINGS {raw_delta(t129, g129):.4f}, "
              f"rho {spearman(b129, t129):.4f}; Delta/SD BV {dsd(b129, g129):.4f}, THINGS {dsd(t129, g129):.4f}")


if __name__ == "__main__":
    main()
