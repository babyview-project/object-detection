"""Old spec source (curated capsule) -> new source (original-submission-style capsule)."""
import re
R, A = "analysis/objects/results/", "annotation/"
T = "results/tables/"
RECOMPUTED = {
    R + "main_set_things27/long_tail_powerlaw.csv": T + "02_frequency/long_tail_powerlaw.csv",
    R + "open_renamed_things27/open_long_tail_powerlaw_795.csv": T + "02_frequency/long_tail_795_categories.csv",
    R + "main_set_things27/similarity_by_domain.csv": T + "03_exemplars/similarity_by_domain.csv",
    R + "main_set_things27/similarity_everyday_vs_curated.csv": T + "03_exemplars/similarity_everyday_vs_curated.csv",
    R + "crossdataset_renamed_things27_core/depiction_similarity_vs_rdm.csv": T + "03_exemplars/depiction_similarity_vs_rdm.csv",
    R + "structure_150/differences.csv": T + "04_structure/clustering_differences.csv",
    R + "structure_150/fig4_bv_version_differences.csv": T + "04_structure/clustering_by_format.csv",
    R + "structure_150/fig4_depicted_differences.csv": T + "04_structure/clustering_depicted_vs_datasets.csv",
    R + "structure_150/fig4_numbers.csv": T + "04_structure/fig5_clustering.csv",
    R + "crossdataset_renamed_things27_core/rdm_rho_differences.csv": T + "04_structure/rdm_agreement_differences.csv",
    R + "structure_150/rdm_all_bv_clustering.csv": T + "04_structure/clustering_795_categories.csv",
    R + "structure_150/fig_breadth_clustering.csv": T + "04_structure/clustering_by_format_564_categories.csv",
    R + "open_renamed_things27/top_children_rdm_stats.csv": T + "05_children_and_age/children_rdm_stats.csv",
    R + "open_renamed_things27/top_children_rdm_pairs.csv": T + "05_children_and_age/children_rdm_pairs.csv",
    R + "development/age_rdm_slopes.csv": T + "05_children_and_age/age_slopes.csv",
    R + "development/age_rdm_windows.csv": T + "05_children_and_age/age_windows.csv",
    R + "development/age_rdm_slopes_mincats75.csv": T + "05_children_and_age/age_slopes_min75_categories.csv",
    R + "development/age_rdm_windows_mincats75.csv": T + "05_children_and_age/age_windows_min75_categories.csv",
    R + "figure_data_things27/figS_crowd_precision.csv": T + "01_validation/crowd_precision.csv",
    "data/category_domains_things27.csv": "data/categories/category_domains_things27.csv",
}


def remap(src, pre_map):
    if src in RECOMPUTED:
        return RECOMPUTED[src]
    if src in pre_map:
        return "data/precomputed/" + pre_map[src]
    raise KeyError(src)
