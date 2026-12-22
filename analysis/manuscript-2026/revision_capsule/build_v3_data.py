#!/usr/bin/env python3
"""Build the capsule's data/ folder (original-submission style) from the de-identified capsule snapshot.

The input is the already de-identified capsule (export_revision_capsule.py + curate_capsule.py), so nothing new about
families enters: files are renamed into plain folders, duplicates are dropped, and the per-month embedding sums keep
only the arrays and categories the age analysis reads.

  python build_v3_data.py SNAPSHOT OUT       # SNAPSHOT = a checkout of the curated capsule; OUT/data is written
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC, OUT = (Path(sys.argv[1]) / "data", Path(sys.argv[2]) / "data") if len(sys.argv) > 2 else (None, None)
O, R, A = "analysis/objects/out", "analysis/objects/results", "annotation"

# (new path, source path): read by the notebooks
INPUTS = {
    "categories/main_set_150.txt": "data/included_categories_qwen_core.txt",
    "categories/main_set_real_136.txt": "data/included_categories_qwen_core_real.txt",
    "categories/category_domains_things27.csv": "data/category_domains_things27.csv",
    "validation/gold_set_by_category.csv": f"{A}/gold_set/out/ra_scores/by_name.csv",
    "validation/crowd_precision_by_category.csv": f"{A}/crowd_study/out/crowd/keep_tiers.csv",
    "counts/bv_frames_by_child.csv": f"{O}/open_renamed_things27/frames_by_child.csv",
    "counts/bv_frames_total.csv": f"{O}/open_renamed_things27/frames_total.csv",
    "counts/vedb_frames_by_session.csv": f"{O}/open_vedb_renamed_things27/frames_by_child.csv",
    "counts/vedb_frames_total.csv": f"{O}/open_vedb_renamed_things27/frames_total.csv",
    "embeddings/bv_sums_by_child.npz": f"{O}/open_renamed/sums_dinov3.npz",
    "embeddings/vedb_sums.npz": f"{O}/open_vedb_renamed/sums_dinov3.npz",
}
# precomputed/: result tables from the restricted pipeline (per-box or per-frame data), cited by the number check or
# drawn in a figure. (new path, source path, script that wrote it, what it is)
PRE = [
    ("numbers/numbers_other.csv", f"{R}/numbers/numbers_other.csv", "pipeline/analysis/objects/numbers_table.py",
     "dataset sizes, frame and box counts, validation summaries and other single numbers, each with its source"),
    ("numbers/results_fill_bv828.csv", f"{R}/numbers/results_fill_2026_12_04_bv828.csv", "pipeline/analysis/objects/numbers_children_crowd.py",
     "open-vocabulary (828-category) counts"),
    ("numbers/results_fill_children_domains.csv", f"{R}/numbers/results_fill_2026_12_04_children_domains.csv",
     "pipeline/analysis/objects/numbers_children_crowd.py", "per-child domain clustering summaries"),
    ("numbers/results_fill_crowd_threshold.csv", f"{R}/numbers/results_fill_2026_12_04_crowd_threshold.csv",
     "pipeline/analysis/objects/numbers_children_crowd.py", "main results under the stricter crowd rule (.70)"),
    ("data/data_text_checks.csv", f"{R}/data/data_text_checks.csv", "pipeline/analysis/objects/numbers_methods.py",
     "counts quoted in Methods (frames, boxes, categories)"),
    ("data/external_dataset_sizes.csv", f"{R}/data/external_dataset_sizes.csv", "pipeline/analysis/objects/numbers_methods.py",
     "images and categories of THINGS, ImageNet, LVIS"),
    ("data/bodypart_boxes.csv", f"{R}/data/bodypart_boxes.csv", "pipeline/analysis/objects/numbers_methods.py", "body-part boxes left out"),
    ("data/bv_age_range_by_child.csv", f"{R}/data/bv_age_range_by_child.csv", "pipeline/analysis/objects/numbers_methods.py",
     "age range per child (months, rounded)"),
    ("data/crowd_raters_per_group.csv", f"{R}/data/crowd_raters_per_group.csv", "pipeline/analysis/objects/numbers_methods.py",
     "crowd raters per rating group"),
    ("data/domain_changes_things27_main.csv", f"{R}/data/domain_changes_things27_main.csv", "pipeline/analysis/objects/numbers_methods.py",
     "THINGS-27 domain decisions on the main set"),
    ("data/things_toy_concepts_main.csv", f"{R}/data/things_toy_concepts_main.csv", "pipeline/analysis/objects/numbers_methods.py",
     "THINGS concepts that are toys"),
    ("validation/gold_set_scorecard.csv", f"{A}/gold_set/out/ra_scores/scorecard_uncertainty.csv",
     "pipeline/annotation/gold_set/scorecard_uncertainty.py", "gold-set precision, recall, name and format agreement (+-1 SE)"),
    ("validation/gold_set_frames.csv", f"{A}/gold_set/out/frames_qwen_t1.csv", "pipeline/annotation/gold_set/sample_frames.py",
     "the gold-set frames (coded child and video IDs)"),
    ("validation/crowd_categories.csv", f"{A}/crowd_study/out/crowd/categories.csv", "pipeline/annotation/crowd_study/score_ratings.py",
     "crowd ratings per category"),
    ("validation/detection_temperature.csv", f"{A}/detection/results/temperature_compare.csv",
     "pipeline/annotation/detection/sampling_temperature.py", "Qwen at two temperatures"),
    ("validation/format_classifier_bv.csv", f"{R}/format_classifier_validation_bv.csv", "pipeline/analysis/objects/format_classifier.py",
     "Qwen's format labels against people's"),
    ("validation/domain_decisions.csv", f"{A}/domain_review/domain_decisions.csv", "pipeline/annotation/domain_review/make_domain_decisions.py",
     "coders' THINGS-27 domain decisions"),
    ("frequency/prevalence_spearman.csv", f"{R}/controls_renamed_things27_core/prevalence_spearman.csv",
     "pipeline/analysis/objects/controls.py", "rank correlation of prevalence between datasets"),
    ("formats/format_prevalence.csv", f"{R}/crossdataset_renamed_things27_core/format_prevalence.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "share of real, toy, picture, screen per dataset"),
    ("formats/format_depicted_by_domain.csv", f"{R}/crossdataset_renamed_things27_core/format_depicted_by_domain.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "depicted share per domain"),
    ("formats/depiction_gap_bv_vs_vedb.csv", f"{R}/crossdataset_renamed_things27_core/depiction_gap_bv_vs_vedb.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "depicted share per category, BabyView and VEDB"),
    ("formats/most_depicted_categories.csv", f"{R}/figure_data_things27/figS_most_depicted_categories.csv",
     "pipeline/analysis/objects/detection_panels.py", "the most-depicted categories (Supplemental Fig. A6)"),
    ("similarity/similarity_count_matched.csv", f"{R}/main_set_things27/similarity_frequency_recomputed.csv",
     "pipeline/analysis/objects/similarity_frequency_check.py", "similarity with exemplar counts matched across datasets"),
    ("similarity/background_shift_summary.csv", f"{R}/crossdataset_renamed_core/background_shift_summary.csv",
     "pipeline/analysis/objects/background_shift.py", "similarity after background removal"),
    ("similarity/background_shift_adjusted.csv", f"{R}/crossdataset_renamed_core/background_shift_adjusted.csv",
     "pipeline/analysis/objects/background_shift.py", "the same, adjusted"),
    ("similarity/blur_control.csv", f"{R}/bv_vedb_renamed_things27_core/blur_control.csv", "pipeline/analysis/objects/blur_control.py",
     "similarity and clustering after blurring the comparison images"),
    ("similarity/blur_control_differences.csv", f"{R}/bv_vedb_renamed_things27_core/blur_control_differences.csv",
     "pipeline/analysis/objects/blur_control.py", "the same, differences"),
    ("structure/pairwise_rdm_correlations.csv", f"{R}/crossdataset_renamed_things27_core/pairwise_rdm_correlations.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "RDM agreement between every pair of datasets"),
    ("structure/perm_rdm_null.csv", f"{R}/controls_renamed_things27_core/perm_rdm_null.csv", "pipeline/analysis/objects/controls.py",
     "RDM agreement under shuffled category labels"),
    ("structure/cluster_strength.csv", f"{R}/crossdataset_renamed_things27_core/cluster_strength_core.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "domain clustering per dataset (THINGS-27 domains)"),
    ("structure/cluster_strength_differences.csv", f"{R}/crossdataset_renamed_things27_core/cluster_strength_differences_core.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "the same, BabyView minus each dataset"),
    ("structure/cluster_strength_by_domain.csv", f"{R}/crossdataset_renamed_things27_core/cluster_strength_by_domain_core.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "domain clustering per domain"),
    ("structure/cluster_strength_by_domain_differences.csv",
     f"{R}/crossdataset_renamed_things27_core/cluster_strength_by_domain_differences_core.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "the same, BabyView minus each dataset"),
    ("structure/cluster_strength_by_domain_real.csv", f"{R}/crossdataset_renamed_things27_core/cluster_strength_by_domain_real.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "per-domain clustering, real objects only (Supplemental Fig. A13b)"),
    ("structure/cluster_strength_by_domain_real_differences.csv",
     f"{R}/crossdataset_renamed_things27_core/cluster_strength_by_domain_real_differences.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "the same, differences"),
    ("structure/background_removed_clustering.csv", f"{R}/crossdataset_renamed_things27_core/background_removed_clustering.csv",
     "pipeline/analysis/objects/background_removed_structure.py", "domain clustering after background removal"),
    ("structure/background_removed_differences.csv", f"{R}/crossdataset_renamed_things27_core/background_removed_differences.csv",
     "pipeline/analysis/objects/background_removed_structure.py", "the same, differences"),
    ("structure/cluster_strength_cdi.csv", f"{R}/crossdataset_renamed_core/cluster_strength_core.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "domain clustering per dataset (CDI domains)"),
    ("structure/cluster_strength_cdi_differences.csv", f"{R}/crossdataset_renamed_core/cluster_strength_differences_core.csv",
     "pipeline/analysis/objects/crossdataset_notebook.py", "the same, differences"),
    ("structure/text_checks.csv", f"{R}/structure_150/text_checks.csv", "pipeline/analysis/objects/numbers_structure.py",
     "category counts and correlations quoted in the structure section"),
]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for new, old in INPUTS.items():
        (OUT / new).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(SRC / old, OUT / new)
    for new, old, *_ in PRE:
        p = OUT / "precomputed" / new; p.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(SRC / old, p)
    # one category table: THINGS-27 display domain, Qwen's hierarchy domain, and the open-vocabulary exclusions
    c = pd.read_csv(SRC / O / "open_renamed_things27/categories.csv", index_col=0)
    q = pd.read_csv(SRC / O / "open_renamed/categories.csv", index_col=0).domain
    c.insert(c.columns.get_loc("domain") + 1, "qwen_domain", q.reindex(c.index))
    body = {"arm", "beard", "ear", "eye", "eyes", "face", "feet", "finger", "fingers", "foot", "hair", "hair bun", "hand", "hands",
            "head", "knee", "leg", "legs", "lip", "lips", "mouth", "nose", "skeleton", "skull", "tattoo", "teeth", "toe", "toes",
            "thumb", "tongue", "wrist", "elbow", "shoulder", "neck", "chin", "cheek", "eyebrow", "forehead", "belly", "body"}
    ex = pd.Series("", index=c.index)
    ex[c.index.isin(body) | (c.qwen_domain == "body_parts")] = "body part"
    ex[(c.domain == "people") | (c.index == "person")] = "person"
    c["excluded"] = ex
    c.index.name = "category"
    assert (ex == "").sum() == 795, (ex == "").sum()
    c.to_csv(OUT / "categories/open_vocabulary_categories.csv")
    # per child x month sums: the 150 main-set categories, all formats (what age_within_child reads)
    z = np.load(SRC / O / "dev_within_child_renamed_things27/sums_dinov3.npz")
    main = [l.strip() for l in open(OUT / "categories/main_set_150.txt") if l.strip()]
    cats = list(z["categories"]); ix = [cats.index(m) for m in main]
    np.savez_compressed(OUT / "embeddings/bv_sums_by_child_month.npz", keys=z["keys"], categories=np.array(main),
                        sum_all=z["sum_all"][:, ix], n_all=z["n_all"][:, ix])
    # category means and format shares: the 150 main-set categories (every analysis that reads them uses no others)
    z = np.load(SRC / O / "crossdataset_renamed/tables_dinov3.npz", allow_pickle=True)
    main = [l.strip() for l in open(OUT / "categories/main_set_150.txt") if l.strip()]
    arr = {}
    for k in ("bv", "bv_real", "vedb", "vedb_real", "things", "imagenet", "lvis"):
        cats = list(z[f"{k}__categories"]); keep = [c for c in main if c in cats]; ix = [cats.index(c) for c in keep]
        arr[f"{k}__categories"] = np.array(keep); arr[f"{k}__means"] = z[f"{k}__means"][ix]; arr[f"{k}__counts"] = z[f"{k}__counts"][ix]
    np.savez_compressed(OUT / "embeddings/dataset_means.npz", **arr)
    f = pd.read_csv(SRC / O / "crossdataset_renamed_things27/format_by_category.csv")
    f[f.category.isin(main)].to_csv(OUT / "counts/format_by_category.csv", index=False)
    # frames per child and month of age, with their mean age (the age analysis needs no more than this)
    fr = pd.read_parquet(SRC / O / "dev_within_child_renamed_things27/frames.parquet", columns=["unit", "month", "age_months"])
    fm = fr.groupby(["unit", "month"]).age_months.agg(frames="size", age_months="mean").reset_index()
    fm.rename(columns={"unit": "subject"}).to_csv(OUT / "counts/bv_frames_by_child_month.csv", index=False)
    pd.DataFrame([dict(file=f"precomputed/{n}", source_script=s, description=d) for n, _, s, d in PRE]).to_csv(
        OUT / "precomputed/PROVENANCE.csv", index=False)
    for t in (Path(__file__).resolve().parent / "v3_templates" / "data").iterdir():   # README.md, LICENSE
        shutil.copy2(t, OUT / t.name)
    man = {str(p.relative_to(OUT)): dict(bytes=p.stat().st_size, sha256=sha256(p))
           for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    tot = sum(v["bytes"] for v in man.values())
    print(f"{len(man)} files, {tot / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
