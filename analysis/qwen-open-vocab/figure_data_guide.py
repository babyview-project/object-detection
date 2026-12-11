#!/usr/bin/env python3
"""Write FIGURE_DATA.md: for every manuscript panel, what one data point is (unit of analysis), what is plotted, the
error bar, every filter and constraint, the axis limits and baseline, the code, and one row of the exact table plotted
(written by the figure code itself through fig_style.dump; results/figure_data[_things27]/ or, for rows that are
children / sessions / boxes, out/private/figure_data[_things27]/; ids in the example rows here are masked).

  python figure_data_guide.py            # after the figure scripts have run (both schemes)
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN_N = sum(1 for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip())
REAL_N = sum(1 for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core_real.txt") if l.strip())

# panel: (files, question, unit, value, error bar / uncertainty, filters and constraints, axes and baseline, code)
SPEC = [
 ("Fig. 1A", [], "Illustration: what each dataset's images look like, with the datasets table in short (full table in the SI).",
  "Tile = one example image; the first LVIS / VEDB / BabyView tile shows boxes (LVIS human; BabyView and VEDB Qwen, dashed, name · format).",
  "Not a measurement; annotated frames and their boxes are listed in picks.json (\"annotated\").",
  "None.", "BabyView / VEDB frames chosen for privacy (review pending); body-part boxes never drawn.", "-",
  "make_fig1.py (panel A: manuscript-2026/scripts/make_dataset_overview_figure.py)"),
 ("Fig. 1B", [], "Schematic of the pipeline with images of what steps produce (Qwen boxes on Fig. 1A's BabyView book-reading frame, zoomed; LVIS box crops, crowd-valid BabyView crops); analyses labeled Part 1-3 in the order of the Results; private output only.", "-", "Category counts read from the list files.", "None.", "-", "-",
  "make_fig1.py (panel B: make_pipeline_figure.py)"),
 ("Fig. 2A", ["main_fig2a_long_tail", "main_fig2a_domain_long_tails"],
  "How skewed is children's exposure to object categories?",
  f"Top: one bar = one of the 50 most frequent main-set categories (of {MAIN_N}), ranked by prevalence (all {MAIN_N} in the dump). Below: one panel per domain, its 10 most frequent categories (n = the domain's categories; α = the domain's power-law exponent).",
  "Frame prevalence: % of all sampled BabyView frames (pooled over the 35 children) with at least one box of the category.",
  "None (a pooled proportion over ~1M frames). Power-law exponent in the text: OLS of log prevalence on log rank (results/main_set/long_tail_powerlaw.csv).",
  "Main set only; color = domain; three most frequent labeled.", "y linear from 0.", "make_main_figures.py fig2_frequency"),
 ("Fig. 2B", ["main_fig2b_bv_vs_vedb"],
  "Do children and adults see the same categories equally often?",
  "One point = one main-set category.", "x = VEDB frame prevalence, y = BabyView frame prevalence (%).",
  "Title: Spearman ρ (95% CI in the text, 2,000 category resamples; controls_analysis.py sec_prev).",
  "Main set, > 0 in both; three labeled examples.", "log-log axes; dashed diagonal = equal prevalence (the baseline).",
  "make_main_figures.py fig2_frequency"),
 ("Not in the manuscript (was Fig. 3A; numbers in the text)", ["main_fig3a_depicted"],
  "Which domains are seen as depictions, by children, adults and in THINGS?",
  "Point = one domain x dataset: mean over children (BabyView) or sessions (VEDB) with >= 20 main-set objects in the domain; THINGS = pooled images.",
  "Share of the domain's objects labeled toy / picture / screen (THINGS: classifier estimate).",
  "±1 SE across children or sessions; none for THINGS.",
  "Main set; categories that are depictions by definition left out.", "x 0-100%.", "make_main_figures.py fig3a_depicted"),
 ("Not in the manuscript (was Fig. S_validation A; numbers in the text)", ["fig1b_validation_pooled", "fig1b_validation_by_child"],
  "How accurate are Qwen's boxes, names and formats?",
  "Gray dot = one child of the gold set (17 children; dot size = the child's frames). Black diamond = all gold-set frames pooled.",
  "Proportion: precision (Qwen boxes the annotators kept), recall (annotators' objects Qwen found), name and format kept, box F1 Qwen vs annotators, and F1 between the two annotators on the 100 shared frames.",
  "±1 SE of the pooled value from 10,000 bootstrap resamples of children (annotation/gold_set/validation_uncertainty.py). No error bar on single children.",
  "1,000 frames (800 random, 200 enriched for reading / TV / devices / drawing), frame inclusion weights; 'without body parts' drops body-part boxes.",
  "x from 0.5 to 1.0 (not from 0: every value lies above .5); no baseline line.",
  "talk-figures/unr-2026/fig_annotation_talk.py a01_scorecard"),
 ("Not in the manuscript (was Fig. S_validation; numbers in the text)", ["fig1c_format_validation"],
  "Does Qwen recognize toys, pictures and screens?",
  "One cell = one (Qwen format, annotator format) combination, pooled over matched boxes of the gold set.",
  "Share of the row's boxes (row = Qwen's format); the diagonal of share_of_ra_format is the recall quoted in the text.",
  "None (counts in the 'boxes' column).",
  "Matched boxes only (unchanged or IoU-matched).", "Color 0-1.", "fig_annotation_talk.py a03_format_confusion"),
 ("SI: long tail by domain; VEDB", ["fig2a_long_tail", "figS_long_tail_vedb"],
  "How skewed is children's exposure to object categories?",
  f"One bar = one main-set category ({MAIN_N}).",
  "Frame prevalence: share of all sampled BabyView frames (pooled over the 35 children) with at least one box of the category.",
  "None (a pooled proportion over ~1M frames; per-child variation is in open_long_tail_by_child.csv).",
  "Main set only; top panel = the 60 most frequent; domain panels = the 10 most frequent of each domain.",
  "y linear from 0.", "make_manuscript_figures.py long_tail"),
 ("Not in the manuscript (was Fig. S_frequency A)", ["fig2b_rank_frequency_bv_vedb"],
  "Is the long tail the same in adults' views?",
  "One point on a line = one category; each dataset ranked in its own order.",
  "Frame prevalence by rank. The power-law exponent in the text is an OLS fit of log prevalence on log rank (results/main_set/long_tail_powerlaw.csv); the line itself is the data, not the fit.",
  "None.", "Main-set categories present in both datasets.", "log-log axes.",
  "fig_qwen_talk.py q03_rank_frequency"),
 ("Not in the manuscript (was Fig. S_frequency B; ρ in the text)", ["fig2c_frequency_imagenet"],
  "Do curated datasets reflect how often children see a category?",
  "One point = one main-set category with ImageNet images.",
  "x = BabyView frame prevalence; y = the category's share of mapped ImageNet images.",
  "Title: Spearman ρ with 95% CI from 2,000 bootstrap resamples of categories (controls_analysis.py sec_prev). No per-point error.",
  "Main set; categories with > 0 in both. Labels: the five most over-represented on each side.", "log-log axes.",
  "fig_qwen_talk.py q16_frequency_imagenet"),
 ("SI: frequency vs VEDB (talk version of Fig. 2B)", ["fig2d_frequency_vedb"],
  "Do children and adults see the same categories equally often?",
  "One point = one main-set category.", "x = VEDB prevalence, y = BabyView prevalence.",
  "Title: Spearman ρ (95% CI in the text, 2,000 category resamples).",
  "Main set, > 0 in both. Labeled examples are hand-picked to span the range (child-heavy, similar, adult-heavy).",
  "log-log axes; dashed diagonal = equal prevalence (the baseline).", "fig_qwen_talk.py q04_scatter"),
 ("Not in the manuscript (was Fig. S_frequency C; domain ratios in the text)", ["fig2e_frequency_ratio_all", "fig2e_frequency_ratio_home"],
  "Which categories are over-represented for children vs adults?",
  "One point = one main-set category (the 15 most child-heavy and 15 most adult-heavy).",
  "log2(BabyView prevalence / VEDB prevalence).",
  "±1 SE from 1,000 joint bootstrap resamples of children (BabyView) and sessions (VEDB) (uncertainty_bv_vedb.py).",
  "Main set; categories in >= 50 frames in each dataset; right panel = home-scene frames only.",
  "Dashed line at 0 = equal prevalence.", "make_manuscript_figures.py fig2e_frequency_ratio"),
 ("Not in the manuscript (was Fig. S_depictions A; numbers in the text)", ["fig3a_formats_by_domain"],
  "Which domains are seen as depictions?",
  "Dot = one child (with >= 20 main-set objects in the domain).",
  "Share of the child's objects in the domain that Qwen labeled toy / picture / screen.",
  "Line = mean over children, whisker = ±1 SE across children (SD / sqrt(n)).",
  "Main set; categories that are depictions by definition (toy, doll, picture, ...) left out; domains shown when >= 10 children qualify.",
  "x from 0.", "make_manuscript_figures.py fig3a_formats_by_domain (unit_shares.py)"),
 ("SI: formats overall (numbers in the text)", ["fig3c_depictions_overall", "fig3c_depictions_by_domain"],
  "How much of children's input is depicted, compared with adults'?",
  "Dot = one child (BabyView, 35) or one recording session (VEDB, 709) with >= 20 main-set objects (in the domain, right).",
  "Left: share of the unit's objects in each format. Right: share depicted (toy + picture + screen) per domain.",
  "Line = mean over units, whisker = ±1 SE across units.",
  "Main set; right panel leaves out categories that are depictions by definition.", "y from 0 (right: 0-100%).",
  "fig_qwen_talk.py q05_formats"),
 ("Fig. 3 and SI montages", [],
  "Illustration: what depicted exemplars look like.",
  "Tile = one hand-picked BabyView crop (or VEDB box).",
  "Not a measurement. Every BabyView tile is a crop the crowd judged valid; the error rate the picks hide is the category's crowd precision (share of a random sample of its detections judged valid, 95% CI), given in the SI crowd-precision figure.",
  "None.", "Picks from the crowd-valid crops (make_montage_candidates.py); crops flagged by the privacy screens never shown.", "-",
  "talk-figures/unr-2026/make_picked_montages.py"),
 ("Not in the manuscript (was Fig. S_similarity; numbers in the text)", ["fig4a_similarity_to_things"],
  "Do children's exemplars look like canonical images?",
  f"Dot = one main-set category ({MAIN_N}).",
  "Cosine between the category's BabyView and THINGS mean DINOv3 embeddings, each dataset z-scored across the main set.",
  "Line = domain median. No error bar on the plot; 95% CIs of the medians (10,000 category resamples) are in the text and results/main_set/similarity_by_domain.csv.",
  "Main set. Domains ordered by median.", "y = cosine (can be negative; no baseline line).",
  "fig_qwen_talk.py q13_similarity (main_set.py)"),
 ("Fig. 4", [],
  "Illustration: categories most and least similar to LVIS.", "Tile = hand-picked crop.",
  "Cosine printed per category; crowd precision in the SI figure.", "None.",
  "Picks: crowd-valid BabyView crops; LVIS crops >= 48 px.", "-", "make_picked_montages.py"),
 ("Fig. 5A", ["fig5a_rdms"],
  "What is the category structure in each dataset?",
  f"Cell = one pair of main-set categories ({MAIN_N}·{MAIN_N - 1}/2 = {MAIN_N * (MAIN_N - 1) // 2:,} pairs per dataset).",
  "Cosine distance between the two categories' mean embeddings (z-scored across the main set within each dataset). Color = the pair's percentile within that dataset's RDM (0 = most similar), so colors compare ranks across datasets.",
  "None on the matrix; ρ with BabyView printed above each.",
  "Same categories, same order in every RDM: grouped by domain, within domain by average-linkage clustering of BabyView.",
  "Percentile color 0-100.", "make_manuscript_figures.py fig5a_rdms"),
 ("SI: RDM agreement (Fig. S_rdm_agreement)", ["fig5b_rdm_agreement"],
  "How similar are the datasets' structures?",
  "Cell = one pair of datasets.",
  "Spearman correlation between the two RDMs' upper triangles.",
  "None on the plot; 95% CIs (category bootstrap) and permutation p in pairwise_rdm_correlations.csv / perm_rdm_null.csv.",
  f"Main set ({MAIN_N}); pairs with a real-objects-only dataset on the real-object set ({REAL_N}).", "Color 0-1.",
  "make_dinov3_manuscript_figures.py"),
 ("Fig. 5B", ["main_fig5b_clustering"],
  "Are categories grouped by superordinate domain more strongly in children's views than in each other dataset?",
  "Point = one dataset.",
  "Δ/SD: (mean between-domain distance - mean within-domain distance) / SD of all pair distances, over the main set.",
  "±1 SE from 10,000 bootstrap draws resampling categories within each domain (same draws for all datasets). Numbers: BabyView minus each dataset, BH-corrected bootstrap tests (cluster_strength_differences_core.csv). No pooling of datasets.",
  "Main set; domains with >= 3 categories form groups.",
  "y zoomed to the data (does not start at 0); dashed line = BabyView.", "make_main_figures.py fig5b_clustering"),
 ("SI: clustering by domain (Fig. S_clustering_domains A)", ["fig6b_cluster_by_domain"],
  "Which domains carry the difference?",
  "Point = one (domain, comparison dataset).",
  "BabyView Δ/SD - the dataset's Δ/SD within the domain (Δ_d / SD).",
  "±1 SE of the difference (same within-domain bootstrap); stars = BH q across domains x datasets.",
  "Main set; domains with >= 3 categories.", "Dashed line at 0 = no difference.", "fig_qwen_talk.py q09b_bv_vs_each_by_domain"),
 ("SI: real objects only (Fig. S_clustering_domains B)", ["fig6c_real_only_by_domain"],
  "How much of the structure comes from depictions?",
  "Bar = one (domain, dataset).",
  "Δ_d / SD per domain; BabyView and VEDB restricted to real objects (hatched = BabyView all formats).",
  "±1 SE (within-domain bootstrap); stars = BH q.",
  f"Real-object set ({REAL_N} main-set categories present as real objects in every dataset).", "y from 0 to 5.2 (bars).",
  "make_manuscript_figures.py fig6c_real_only"),
 ("Fig. 6 (6 children; all 18 in SI)", ["fig7_children_rdm_stats", "fig7_children_rdm_pairs"],
  "Is the structure present in each child's own input?",
  "Matrix = one child (children with >= 5 boxes in >= 90% of the main set: 18). Cell = one category pair in that child's data.",
  "Cosine distance between the child's category means (z-scored across the categories the child has); percentile color within the child.",
  "None on the matrices; per-child Δ/SD vs THINGS on the same categories with a within-domain bootstrap SE and BH across children (stats table).",
  "Gray cells = categories with < 5 of the child's boxes (left out of that child's statistics). Same category order as Fig. 5A.",
  "Percentile color.", "make_main_figures.py fig6_children; SI: make_revision_fig7_fig8.py fig7_top_children"),
 ("SI: object size with age (Fig. S_development)", ["fig8_size_with_age"],
  "Do objects in view get smaller as children grow?",
  "Point = one child-month (child-months with >= 200 frames; point size = frames).",
  "Mean over the child-month's frames of the frame's median box area (% of the frame); all detections in the frame except body parts (a frame-level measure, not restricted to the main set).",
  "No error bars. Thin lines = each child's frame-weighted linear trend (children with >= 3 child-months); thick line = within-child slope of a frame-weighted mixed model (random intercept and age slope per child; q from BH across the scene measures).",
  "BabyView only; orange line = VEDB mean of session means (the adult baseline).", "y from the data range.",
  "make_revision_fig7_fig8.py fig8_size_with_age (scene_within_child_density.py)"),
 ("SI: crowd precision", ["figS_crowd_precision"],
  "How often is each category's label wrong?",
  "Row = one rated core category (181).",
  "Crowd precision = mean over 30 random crops of the share of raters (4 per crop) who judged it valid (2-2 tie = .5).",
  "95% CI from bootstrap resampling of crops.", "Filled = kept in the main set (> .50); dashed .50 rule, dotted .70 robustness rule.",
  "x 0-1.", "crowd_precision_figure.py"),
 ("SI: background and structure beyond domains", [],
  "Does structure outside the superordinate domains survive removing the background?",
  "RDM cell = category pair (main-set categories with >= 20 SAM 3 sample boxes in both datasets). Only the six RDMs are plotted; the agreement, co-occurrence and mixed-cluster results are in the text and the tables.",
  "Residual = RDM minus its domain-block means; ρ between residual RDMs; ρ of residuals with co-occurrence distance; cluster cohesion Δ/SD.",
  "95% CI from 2,000 within-domain category resamples; cluster cohesion p from 2,000 random category groups of the same size.",
  "Clusters = average linkage of the original BabyView RDM, 20 clusters; mixed = no domain >= 75% of members.",
  "ρ axis 0-1; cohesion from 0.", "background_rdm_structure.py (tables in results/bv_vedb_renamed_core/background_rdm_*.csv)"),
 ("Not in the manuscript (was SI size and truncation; numbers in the text)", ["figS_size_truncation_size", "figS_size_truncation_edge"],
  "Are objects in children's view smaller / more often cut off than in adults'?",
  "Dot = one child or session.", "Median object size (% of frame); share of the domain's boxes within 1% of a frame edge.",
  "Mean ± 1 SE across units.", "Truncation: main set, units with >= 20 boxes in the domain.", "y from 0.",
  "fig_qwen_talk.py q06_size"),
 ("Not in the manuscript (was SI most depicted categories)", ["figS_most_depicted_categories"],
  "Which categories are almost always depicted for children?",
  "Bar = one main-set category with >= 1,000 BabyView boxes.", "% of the category's boxes labeled toy / picture / screen; VEDB dot where VEDB has >= 30 boxes.",
  "None.", "Main set; top 30 by BabyView share.", "y 0-105%.", "fig_qwen_talk.py q14_depicted_categories"),
]


def example(name, t):
    for root, priv in ((HERE / "results" / f"figure_data{t}", False), (HERE / "out" / "private" / f"figure_data{t}", True)):
        p = root / f"{name}.csv"
        if p.exists():
            d = pd.read_csv(p)
            r = d.iloc[0].copy()
            for c in d.columns:                                    # mask pseudonymous ids in the shown row
                if c in ("unit", "subject", "subject_id", "a", "b", "s") and isinstance(r[c], str):
                    r[c] = "session_01" if not re.match(r"S\d{8}", r[c]) else "child_01"
            return p, priv, len(d), list(d.columns), r
    return None


def main():
    L = ["# Figure data: unit of analysis, error bars, constraints, and one row of each plotted table", "",
         "Generated by `figure_data_guide.py`. Every table below is written by the figure code itself (`fig_style.dump`) at the moment",
         "it plots, so it is exactly what the panel shows. Aggregate tables: `results/figure_data[_things27]/`; tables whose",
         "rows are children, sessions or boxes: `out/private/figure_data[_things27]/` (git-ignored; ids masked in the rows shown here).",
         f"All category-level results use one set, the main set: {MAIN_N} categories (`data/included_categories_qwen_core.txt`;",
         f"real objects: {REAL_N}). CDI-domain versions shown; THINGS-27 tables have the same columns.", ""]
    for panel, files, q, unit, value, err, filt, axes, code in sorted(SPEC, key=lambda x: (0 if x[0].startswith("Fig.") else 2 if x[0].startswith("Not") else 1, x[0] if x[0].startswith("Fig.") else "")):
        L += [f"## {panel}", "", f"- **Question:** {q}", f"- **Unit of analysis (one data point):** {unit}", f"- **Value plotted:** {value}",
              f"- **Error bars / uncertainty:** {err}", f"- **Filters and constraints:** {filt}", f"- **Axes and baseline:** {axes}",
              f"- **Code:** `{code}`", ""]
        for f in files:
            ex = example(f, "")
            if ex is None:
                L += [f"`{f}.csv`: not written yet (rerun the figure script).", ""]; continue
            p, priv, n, cols, r = ex
            L += [f"`{p.relative_to(HERE)}` ({n:,} rows{', private' if priv else ''}). Example row:", "",
                  "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols),
                  "| " + " | ".join((f"{v:.4g}" if isinstance(v, float) else str(v)) for v in r.values) + " |", ""]
    (HERE / "FIGURE_DATA.md").write_text("\n".join(L) + "\n")
    print("wrote FIGURE_DATA.md")


if __name__ == "__main__":
    main()
