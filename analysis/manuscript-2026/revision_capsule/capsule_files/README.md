# BabyView objects: reproducibility capsule (revision)

Code and shareable data for the revised manuscript. The tree keeps the layout of the project repository
(`analysis/`, `annotation/`, `data/`), so every script runs unchanged from here.

The per-participant embedding sums (`sums_dinov3.npz`, 120 MB) are stored with Git LFS: install
[git-lfs](https://git-lfs.com) before cloning, or run `git lfs pull` after.

```bash
git clone https://github.com/babyview-project/babyview-objects-revision.git && cd babyview-objects-revision
pip install -r requirements.txt
bash run.sh            # statistics, data figures, and a check of every reported number
bash run.sh numbers    # only the number check (seconds)
```

## What `run.sh` does

1. Recomputes the main statistics from the category-mean embeddings: similarity of each category to each dataset,
   prevalence and long tail (`main_set.py`), RDMs, RDM agreement and domain clustering (`structure_150.py`).
2. Redraws the data figures into `analysis/manuscript-2026/revision_private/manuscript_revision/figures_things27/`
   (folder name kept from the repository; most also in `analysis/qwen-open-vocab/figures/manuscript_things27/`): Fig 2 (exemplar tiles shown
   in gray), Fig 4, Fig 5 A, C and D, and Supplemental Figs A1–A4, A7, A9, A11 and A12.
3. Checks every number the manuscript prints (`analysis/qwen-open-vocab/results/numbers/text_numbers_spec/`, one row
   per number with its source table, row and column) against the result tables (`text_numbers.py`).

## Data in this capsule

| Data | Where |
|---|---|
| Category-mean DINOv3 embeddings and counts for BabyView, VEDB, THINGS, LVIS and ImageNet | `analysis/qwen-open-vocab/out/crossdataset_renamed*/tables_dinov3.npz` |
| Per-child category embedding sums (35 children, `participant_01`..`participant_35`, most recorded hours first) | `analysis/qwen-open-vocab/out/private/open_renamed*/sums_dinov3.npz` |
| VEDB category embedding sums, pooled over the 709 adult sessions | `analysis/qwen-open-vocab/out/private/open_vedb_renamed*/sums_dinov3.npz` |
| Frame counts per child / session and category; format counts per child / session | `out/private/open*_renamed*/frames_by_child.csv`, `out/private/bv_vedb_renamed/unit_category_format.csv.gz` |
| Per-frame scene statistics (object counts and sizes, child age; video IDs replaced by codes) | `out/private/bv_vedb_renamed/frames.csv.gz` |
| Category mappings to THINGS, LVIS and ImageNet; domain assignments | `analysis/qwen-open-vocab/mapping/`, `data/category_domains_things27.csv` |
| Crowd-study category precision and rater-level summaries (rater codes); gold-set scorecards (coders A and B) | `annotation/*/out/private/` |
| Every aggregate result table of the analyses | `analysis/qwen-open-vocab/results/` |

Folder names such as `out/private/` and `revision_private/` follow the repository; their contents here are
de-identified, and the figure folder is empty until `run.sh` runs.

## Not in this capsule

BabyView video, frames, object crops, detection boxes, per-box embeddings, depth maps and segmentation masks are
available to researchers under the BabyView data-use agreement. The code that produced them (detection, embedding,
depth, SAM 3, the crowd study and gold-set scoring) is included for reading. Statistics that need these data (format
shares and scene statistics per frame, depth, clutter, background removal, the crowd and gold-set scoring) are
provided as result tables, and the number check covers them. Figures that show BabyView images (Fig 1A, Fig 3,
Fig 5B, Supplemental Figs A5, A6, A8, A10, A13) cannot be redrawn from this capsule.
