# Figure guide: how each figure is made and what it shows

A guide to every figure for the author (not caption text). For each figure:
- **Question**: what the figure answers.
- **Made by**: the function and input table, and the step of `make_manuscript_figures.py` that draws it.
- **Shows**: what is drawn.
- **Result**: the main numbers, with their `results/numbers/numbers_other.csv` keys. They use CDI domains and the 182 core categories unless stated.
- **Read with care**: anything that is easy to misread.

`FIGURE_MEASURES.md` gives the exact definition of every point and interval, the SE types (A–E), the significance rule and
the colours. This file does not repeat them. Written 2026-11-16 from the code and tables at commit `c018e1d`.

## 0. How the figures are built

```
Qwen boxes (BabyView 35 children, VEDB 709 adult sessions)
  -> DINOv3 crop embeddings -> category means (+ THINGS, ImageNet, LVIS)        build_open_means.py, build_crossdataset_tables.py
  -> result tables  results/<variant>/*.csv                                     notebooks + controls / uncertainty scripts
  -> figures        figures/manuscript[_things27]/                               make_manuscript_figures.py (+ talk-figure functions)
  -> numbers        results/numbers/numbers_other.csv                              build_numbers_table.py
```

```bash
cd analysis/qwen-open-vocab
export QOV_LABELS=renamed                              # QOV_DOMAINS=things27 for the THINGS-27 set of every figure
python make_manuscript_figures.py                      # all steps; or name steps:
python make_manuscript_figures.py validation long_tail formats similarity rdms clustering children age copy montages resp
python make_dinov3_manuscript_figures.py               # Fig. 8C, R1a, R1e, by-domain SI panels
/data/j7yang/anaconda3/bin/python background_response_figures.py   # R1d, R1j (needs pyarrow)
```

- **Shared figure code.** Many panels are drawn by the talk-figure functions in `analysis/talk-figures/unr-2026/`:
  `fig_qwen_talk.py` (`Q.q*`), `fig_annotation_talk.py` (`A.a*`) and `make_talk_montages.py`.
  `make_manuscript_figures.py` renames them through `NAMES` and saves them with the manuscript style.
- **Checks on every save.** Each save runs the label-overlap check (`OVERLAP` lines in the log). Each figure is written as
  PNG and PDF (the PDF keeps text editable).
- **Private panels.** Montages and anything else showing frames of family homes are copied only into the git-ignored
  `manuscript-2026/revision_private/` folders (step `montages`).
- **Both domain schemes.** Every figure exists in CDI (`figures/manuscript/`) and THINGS-27 (`figures/manuscript_things27/`).

---

## Fig. 1: Can Qwen's boxes be trusted?

**1A, example pipeline** (montage `pipeline_crop_embed_average`, private)
- Question: how a frame becomes a category vector.
- Shows: one frame, its boxes, the crops and the average.
- Result: none; this panel has no data.

**1B, validation scorecard** (`fig1b_validation`; `A.a01_scorecard`; `annotation/gold_set/validation_uncertainty.py`)
- Question: how often Qwen's boxes and labels match human corrections on the 1,000-frame gold set.
- Shows: one row per measure. Dots are the 17 gold-set children (size = frames); the diamond is the pooled rate ± 1 SE
  (resampled over children).
- Result (`validation.scorecard.*`):

  | Measure | Rate |
  |---|---|
  | precision | .888 ± .006 |
  | recall | .736 ± .008 (.807 without body parts) |
  | name kept | .861 |
  | format kept | .989 |
  | inter-rater box F1 | .805 ± .012 (100 shared frames) |

- Read with care: the gold set is BabyView only. The VEDB check is the category audit (pending; see `annotation/category_audit/`).

**1C, format confusion** (`fig1c_format_validation`; `A.a03_format_confusion`)
- Question: is Qwen's real / toy / picture / screen label right?
- Shows: confusion of Qwen's format against the gold label.
- Result (recall, `validation.format.recall.*`): real .994, toy .967, picture .942, screen 1.00 (only 101 screen boxes).

**S category PR** (`figS_category_pr`; `A.a02_category_pr`)
- Shows: precision and recall per category (dots).
- Result: the weak categories found here (cat, teddy bear, coat, fish, pig, car) were added to the category audit.

## Fig. 2: What do children see, and how often?

**2A, long tail** (`fig2a_long_tail`; `long_tail("bv")`; S: `long_tail("vedb")`)
- Question: how frequency is spread across categories.
- Shows: bars of frame prevalence for the 60 most frequent Tier-1 categories, then the top 10 per domain; colour = domain.
- Result: a few categories dominate. Across the 828 Tier-1 categories the power-law exponent is 1.62 (R² .94;
  `long_tail.alpha.all.all`).
- Read with care: no intervals. Each bar is a single pooled prevalence, so this is one of the few bar charts left; the
  bars are the data, not summaries.

**2B, rank–frequency** (`fig2b_rank_frequency_bv_vedb`; `Q.q03_rank_frequency`)
- Question: do children and adults have the same frequency curve?
- Shows: each dataset's prevalences sorted in its own order, log–log.

**2C, frequency vs ImageNet** (`fig2c_frequency_imagenet`; `Q.q16_frequency_imagenet`)
- Question: does how often children see a category predict how often ImageNet shows it?
- Shows: one dot per shared category.
- Result: barely, ρ = .16 [.04, .28], 263 categories (`frequency.prevalence_rho.imagenet`). Against LVIS, ρ = .39.

**2D, frequency vs VEDB** (`fig2d_frequency_vedb`; `Q.q04_scatter`)
- Shows: one dot per shared category; the dashed line marks equal prevalence.
- Result: ρ = .68 [.63, .72], 783 categories (`frequency.prevalence_rho.vedb`). Children and adults see broadly the
  same objects, in different amounts.

**2E, child-heavy and adult-heavy categories** (`fig2e_frequency_ratio`; `uncertainty_bv_vedb.py`)
- Question: which categories are over-represented for children?
- Shows: log2(BabyView / VEDB prevalence) for the 15 most child-heavy and 15 most adult-heavy categories, in all frames
  and in home-scene frames; ± 1 SE.
- Result at domain level (`frequency.domain_log2_ratio.*`):
  - child-heavy: animals +2.2, toys +1.6, food & drink +0.6, furniture +0.4;
  - adult-heavy: outside −2.1, clothing −0.3.
- Read with care: the home-scene panel is the check that the gap is not only about where adults go.

## Fig. 3: In what format do children see objects?

**3A, formats by domain** (`fig3a_formats_by_domain`; `unit_shares.py`)
- Question: within each domain, how often is the object a toy, a picture or a screen rather than the real thing?
- Shows: one panel per format; dots = children; line = mean ± 1 SE.
- Result: see 3C (same unit means, `formats.unit_mean.*`).
- Read with care: categories that are depictions by definition (toy, doll, picture…) are left out, so the shares are about
  ordinary categories.

**3B, most-depicted categories** (montage `most_depicted`, private; S bar version `figS_most_depicted_categories`)
- Question: what the depicted objects actually look like.
- Shows: 8 categories that are at least 95% depicted in BabyView and have the largest BabyView − VEDB gap. Each row has
  6 BabyView depicted crops and 3 VEDB crops; the row text gives the % depicted in each dataset.
- Read with care: the tiles need your privacy and quality review (`manifest_most_depicted.csv`) before any use.

**3C, depictions in BabyView vs VEDB** (`fig3c_depictions_bv_vedb`; `Q.q05_formats`)
- Shows: left, % of each child's or session's objects that are depicted; right, % depicted per domain. Dots = units;
  line = mean ± 1 SE.
- Result (`formats.unit_mean.*`):

  | Share of objects | BabyView (per child) | VEDB (per session) |
  |---|---|---|
  | depicted | 14.3% ± 0.9 | 2.2% ± 0.2 |
  | toys | 9.7% | 0.6% |
  | pictures | 4.1% | 0.8% |
  | screens | 0.6% | 0.9% |

  By domain, BabyView animals are 84% depicted (VEDB 55%), vehicles 81% (5%) and toys 68% (19%).
- Read with care: these are means over children and sessions. Pooled shares (every box once) differ; both are in
  `numbers_other.csv`.

**3D, 3E** (montages `var_format`, `grid_duck_bird`, private): examples of one category in different formats, and
child vs adult exemplars.

## Fig. 4: Do children's exemplars look like THINGS images?

**4A, similarity to THINGS** (`fig4a_similarity_to_things`; `Q.q13_similarity`)
- Question: for each category, how close is the child's average exemplar to the THINGS average, and does that depend on
  the domain?
- Shows: one dot per category (≥ 30 BabyView boxes); line = domain median; domains sorted by median.
- Read with care: no intervals; the dots are the spread. Values are cosine similarity after z-scoring across the shared
  set, so only relative positions are meaningful.

**4B** (montage `strategy_similar_dissimilar`, private; S versions for ImageNet, VEDB and LVIS): the most and least
THINGS-like categories.

## Fig. 5: Is the similarity structure shared across datasets?

**5A, RDMs** (`fig5a_rdms`)
- Question: what each dataset's category-by-category distance structure looks like.
- Shows: five RDMs on the 182 core categories, in the same domain-then-cluster order. Colour = percentile within each
  RDM; titles give ρ with BabyView.

**5B, RDM agreement** (`fig5b_rdm_agreement`, copied from `figures/manuscript_dinov3/fig4a_rdm_agreement.png`)
- Shows: Spearman ρ between every pair of RDMs.
- Result (`rdm.rho.*`):
  - BabyView vs VEDB .68, LVIS .51, THINGS .38, ImageNet .36;
  - THINGS vs ImageNet .59;
  - BabyView vs BabyView real-only .95.

  Children's structure is closest to adults' egocentric structure and furthest from the curated photo sets.
- Read with care: SEs and CIs (300 draws) are in `pairwise_rdm_correlations.csv` and not drawn. Every ρ is above a
  permutation null (p = .0002, `rdm.perm_null.*`).

## Fig. 6: How strongly do categories cluster by domain?

**6A, overall clustering** (`fig6a_cluster_strength`; `Q.q08e_ego_vs_curated`; `ego_vs_curated.py`)
- Question: do first-person datasets group categories by domain more strongly than curated datasets?
- Shows: one dot per dataset (Δ/SD ± 1 SE); dashed group means; a bracket for first-person − curated.
- Result (`clustering.dsd.*`):

  | Dataset | Δ/SD |
  |---|---|
  | BabyView | .73 ± .06 |
  | VEDB | .67 ± .06 |
  | LVIS | .52 ± .06 |
  | THINGS | .50 ± .05 |
  | ImageNet | .45 ± .05 |

  First-person − curated = .21 [.13, .29], p = .0002 (`clustering.ego_vs_curated.dsd.ego_minus_curated`). BabyView − VEDB
  = .06, p = .16, n.s.
- Read with care: the y-axis is zoomed (dot plot, not bars).

**6B, BabyView vs each dataset by domain** (`fig6b_cluster_by_domain`; `Q.q09b_bv_vs_each_by_domain`; notebook §4b)
- Question: in which domains does BabyView cluster more, or less, than each other dataset?
- Shows: per domain, BabyView − THINGS / ImageNet / LVIS / VEDB in Δ/SD ± 1 SE. Above 0 means BabyView clusters the
  domain more.
- Result (`results/crossdataset_renamed_core/cluster_strength_by_domain_differences_core.csv`):
  - BabyView > all four datasets: animals (+1.0 to +1.8) and food & drink (+0.6 to +1.2; vs VEDB q = .049).
  - Vehicles (+1.1 to +1.9): BabyView > THINGS, LVIS and VEDB; vs ImageNet q = .089, n.s.
  - BabyView < VEDB in clothing (−0.49, q = .012).
  - Household: small positive differences vs LVIS and ImageNet (+0.12 to +0.15, q ≈ .03–.04).
  - Toys: n.s. throughout. Furniture: n.s. except vs ImageNet (+0.63, q = .037).
- Read with care: the BH family is all 32 tests (8 domains × 4 datasets), including "outside", which is computed but
  not plotted (outside BabyView − VEDB = −1.03, q = .001). Dropping "outside" from the family would change the q values
  slightly. Say if you want the family to be only the plotted 28.

**6C, real objects only** (`fig6c_real_only`; S copy R1f)
- Question: does BabyView's advantage survive when toys, pictures and screens are removed?
- Shows: the by-domain Δ/SD on the 164 real-object categories. BabyView and VEDB use only `real` boxes; hatching marks
  BabyView with all formats.
- Result:
  - Pooled: BabyView-real .49, VEDB-real .51, LVIS .41, THINGS .39, ImageNet .33 (`clustering.real_only.dsd.*.all`).
  - Animals drop from 3.20 to 1.51 when depicted boxes are removed (diff 1.69, p = .0002); vehicles drop from 2.92 to 1.24.
  - Food & drink stays above every curated dataset (p ≤ .008).

  Much of BabyView's animal and vehicle clustering comes from depicted exemplars.
- Read with care: the real-only set has fewer animal (10) and vehicle (5) categories, so those SEs are wide.

## Fig. 7: Does it hold for each child?

**7A, every child's RDM** (`fig7a_subject_rdms`; `fig7a_all_children`)
- Shows: one RDM per child, on the categories with ≥ 20 of that child's boxes.

**7B, each child vs THINGS** (`fig7_children`)
- Question: is the clustering advantage a property of individual children's input, not only of pooling?
- Shows: per child, the child's Δ/SD ± 1 SE next to THINGS's Δ/SD on the same categories. A filled marker means the
  child is significantly above THINGS (BH across 35 children). The top row is the mean ± 1 SE across children.
- Result (`children.clustering.*`):
  - 32 of 35 children are above THINGS; 12 are significantly above after BH.
  - Means: child .71 ± .02, THINGS .59 ± .02, difference .12 ± .015.
  - Under THINGS-27: 22 of 35 above, 0 significant.
- Read with care: the line joining each pair is not an interval. The earlier text said 17 (and the old table said 20,
  uncorrected); 12 is the BH number.

**7C, child-to-child agreement** (`fig7c_children_pairs`)
- Shows: a histogram of RDM ρ over 595 pairs of children.
- Result: mean ρ = .68; each child's mean ρ ranges from .62 to .71 (`children.rdm.*`). Children's structures agree with
  each other about as well as BabyView agrees with VEDB.

## Fig. 8: Scene statistics and age

**8A, size and truncation** (`fig8a_size_truncation`; `Q.q06_size`; `unit_shares.py`)
- Question: are objects in children's views larger and more often cut off?
- Shows: left, the median box area per child or session; right, % of objects cut off by the frame edge, per domain.
  Dots = units; line = mean ± 1 SE.
- Result:
  - BabyView median box area = 9.0% ± 0.4 of the frame (`scene.mean.all_frames.median_area.all_ages`).
  - Truncation, BabyView vs VEDB (`formats.unit_mean.edge_by_domain.*`):

    | Domain | BabyView | VEDB |
    |---|---|---|
    | furniture | 62% | 48% |
    | clothing | 44% | 23% |
    | animals | 29% | 11% |
    | outside | 44% | 53% (the one reversal) |

**8B, within-child change with age** (`fig8b_within_child`, copied from `scene_within_child_density.py`)
- Shows: child-month dots (area ∝ frames), each child's own trend line, and the mixed-model within-child slope. Titles
  give the slope, % change per year and BH stars.
- Read with care: the slope CIs are in the table, not drawn.

**8C, age trends against adults** (`fig8c_age_trends`, from `make_dinov3_manuscript_figures.py`)
- Question: does children's input move toward adults' with age?
- Shows: five measures by age bin (category / domain JS, share depicted, MMD excess, 1 − RDM ρ), each against a
  within-BabyView baseline.
- Result:
  - Category JS between BabyView and VEDB is ~.21–.24 in every bin, far above the within-BabyView baseline (.03–.06), with no
    steady trend (`age.js.all_frames.category.*`).
  - Within-child slopes (S within-child development; `development.within_child.slope.*`): RDM agreement with the other
    curated sets falls slightly with age (−.030 per year, q = .021). The others are n.s., including agreement with VEDB
    and Δ/SD.

---

## Response-letter figures (`revision_private/figures/`)

Each one answers a reviewer's alternative explanation for the clustering gap. All show Δ/SD ± 1 SE, with tests on the
difference.

| Fig | Alternative tested | Made by | Result |
|---|---|---|---|
| R1a | LVIS clusters less only because its crops are small or noisy | notebook 16 (`comparison-datasets`); `make_dinov3_manuscript_figures.py` | The CLIP filter raises LVIS (+.175, q = .018). BabyView − LVIS shrinks from .24 (q = .023) to .07 (n.s.). BabyView − THINGS stays .23–.26 (q ≤ .022) under every filter (`controls.lvis_clip_filter.*`) |
| R1d | Crops vs whole images | `background_response_figures.py` | BabyView 1.40, LVIS crop .97, LVIS whole .88, single-object whole .78. BabyView − LVIS crop = .43 (q < .001); whole-one − crop = −.19 (q = .052) (`controls.lvis_whole.*`) |
| R1e | BabyView vs VEDB differ only in object size, position and truncation | `controls_analysis.py` (geom); `make_dinov3_…` | BabyView − VEDB gap .062 → .026 after matching; change −.035, p = .13 (`controls.geom.diff_dsd.*`). The gap was n.s. before matching too |
| R1f | Depicted objects | = Fig. 6C | see 6C |
| R1j | Background drives clustering (SAM 3 masks) | `analyze_background_control.py`, `background_response_figures.plot_sam` | Masking changes no dataset (changes −.02 to −.005, all n.s.). BabyView − VEDB stays .09–.11 (q ≈ .055); real objects only .01, n.s. (`controls.sam3.*`) |
| R3a | Blur | `build_blur_control.py`, `resp_blur` | BabyView − THINGS .22 (all crops, q = .001), .21 (sharpest half, q = .002), .15 (sharpest third, q = .014) (`controls.blur.diff_dsd.*`). Under THINGS-27, mostly n.s. |
| R1i | Age trends | = Fig. 8C | |
| R3b | Prevalence curves | `controls_figures.py` | not re-checked here |

## Open points

- **6B BH family.** It includes the unplotted "outside" domain; keep it or restrict it to the 28 plotted tests.
- **Category audit.** Once the audit is scored, every figure on the core categories (2–7) gets a with/without-excluded
  sensitivity run. Results that change will be listed here.
- **THINGS-27.** The scheme gives weaker child and blur results (7B: 0 of 35 significant; R3a mostly n.s.). Both
  versions are built, so the choice of scheme for the main text is yours.
