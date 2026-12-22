# Data

De-identified, category-level data for the BabyView Objects analyses (CC0 1.0). Children appear as `participant_01` to
`participant_35` (most recorded hours first). No frames, crops, boxes, video IDs or dates are included: those are derived
from the BabyView videos and are shared only on Databrary (volume 1882) under the BabyView data-use agreement.
`MANIFEST.json` lists the size and SHA-256 of every file; `code/run` checks them first.

The large `.npz` files are stored with Git LFS on GitHub (`git lfs pull`).

## `categories/`

| File | What it is |
|---|---|
| `main_set_150.txt` | the 150 categories of every main result: present in all five datasets (181), crowd precision > .50 (152), minus the two CDI "outside" categories |
| `main_set_real_136.txt` | main-set categories that every dataset has as real objects (SI 1.4) |
| `open_vocabulary_categories.csv` | the 828 Tier 1 categories Qwen named: `boxes`, `frames`, `children` (BabyView counts), `real_share`, `domain` (THINGS-27; categories of small groups are `other:<category>`), `qwen_domain` (Qwen's category hierarchy), `things_concept`, `domain_cdi`, `excluded` (`body part` or `person`; the other 795 are the open-vocabulary set) |
| `category_domains_things27.csv` | THINGS-27 domain of each category after the coders' review; `domain_analysis` is the grouping the clustering statistics use |

## `counts/`

| File | What it is |
|---|---|
| `bv_frames_by_child.csv`, `vedb_frames_by_session.csv` | frames in which each category was detected, per child or VEDB session: `frames_all`, `frames_real` (real objects only) |
| `bv_frames_total.csv`, `vedb_frames_total.csv` | frames sampled per child or session (one frame every 5 s) |
| `bv_frames_by_child_month.csv` | frames sampled per child and month of age, and their mean age in months (the age analysis) |
| `format_by_category.csv` | share of each main-set category's detections that are real objects, toys, pictures and screens, per dataset (`n` detections) |

## `embeddings/`

DINOv3 (ViT-B/16) embeddings, each detection's embedding scaled to unit length before summing or averaging.

| File | What it is |
|---|---|
| `dataset_means.npz` | means of the 150 main-set categories per dataset (those a dataset has): `<dataset>__categories`, `<dataset>__means` (categories x 768), `<dataset>__counts`, for `bv`, `bv_real`, `vedb`, `vedb_real`, `things`, `imagenet`, `lvis` |
| `bv_sums_by_child.npz` | BabyView, per child: `subjects` (35), `categories` (828), `sum_all`, `sum_real` (35 x 828 x 768 sums), `n_all`, `n_real` (counts) |
| `vedb_sums.npz` | VEDB (adults; 709 sessions pooled): the same arrays, 783 categories |
| `bv_sums_by_child_month.npz` | BabyView, per child and month of age (`keys` = `participant_07\|14`): `sum_all`, `n_all` on the 150 main-set categories |

## `validation/`

| File | What it is |
|---|---|
| `gold_set_by_category.csv` | gold set (997 frames corrected by trained coders), per category: Qwen's boxes, precision, boxes the coders added, recall |
| `crowd_precision_by_category.csv` | crowd study, per rated category (181): precision with 95% CI over crops, precision with ties counted invalid, rater-weighted precision, the stricter .70 rule |

## `precomputed/`

Result tables from analyses that need per-box or per-frame data (format shares, background removal, blur, controls, the
gold-set and crowd scoring, counts quoted in Methods). The Reproducible Run reads them for the number check and for
Supplemental Figure A13b; `PROVENANCE.csv` names the script in `code/pipeline/` that wrote each.
