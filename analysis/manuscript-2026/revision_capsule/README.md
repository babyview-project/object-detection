# Reproducible capsule for the NHB revision (plan, started 2026-12-10)

The first submission's capsule was built by `../scripts/export_codeocean_capsule.sh` (see `../CODEOCEAN_EXPORT.md`).
That exporter covers the notebooks 01–10 / YOLOE pipeline, which the revision no longer uses. The revision's analyses
live in `analysis/qwen-open-vocab/` (plus `annotation/gold_set/`, `annotation/crowd_core182/`,
`annotation/domain_review/`), so it needs a new exporter. Same approach as before:

- a slim, manuscript-only tree for Code Ocean (and/or a public GitHub repo), not the monorepo;
- data in tiers: shareable aggregate tables in the capsule, identifying data never in it;
- children anonymized as `participant_01`..`participant_35`; real IDs, dates, video IDs and absolute paths scrubbed.

## Data tiers

| Tier | What | In capsule |
|---|---|---|
| A: aggregate | category-level tables: `out/crossdataset_renamed_things27/tables_dinov3.npz` (category means and counts, 5 datasets, 24 MB), `results/**` aggregate tables (49 MB), `mapping/`, `data/category_domains_things27.csv`, category lists, crowd category precision (`keep_tiers.csv`, `categories.csv`), gold-set summary scorecards | yes |
| A-anon: per child / session | per-child category embedding sums (`open_renamed_things27/sums_dinov3.npz`, 171 MB; individual RDMs, Figs 4, A12, A13), `frames_by_child.csv`, `unit_category_format.csv.gz` (format shares per child / session), gold-set scorecard by child, crowd rater tables (rater codes), coder names → `coder_1/2` | yes, after the export step relabels IDs |
| Per frame | `bv_vedb_renamed/frames.csv.gz` (one row per frame, with video IDs and recording dates) | no: replace with the per-child / per-session aggregates the scripts need |
| Restricted | Qwen boxes and raw records, crops, frames, per-box embeddings, depth maps, SAM 3 masks, every image | no (BabyView access under the data-use agreement) |

35 files under `results/` contain BabyView child IDs (mostly `open_renamed*/` per-child RDM stats); the exporter relabels
them. VEDB session IDs are public and can stay.

## What the capsule can and cannot do

| Goal | In capsule? |
|---|---|
| Check every number the text prints (499 numbers in `results/numbers/text_numbers_spec/`; `text_numbers.py`) | yes: `run.sh` step 3 |
| Redraw data figures: Fig 4; Fig 5 A, C, D; A1–A4, A7, A9, A11–A13 | yes, from Tier A + A-anon |
| Fig 2 | yes, with its exemplar tiles drawn gray |
| Rerun the statistics from category means (`main_set.py`, `structure_150.py`, `fig4_breadth.py`) | yes: `run.sh` step 1 |
| Image figures: Fig 1A, Fig 3, Fig 5B, A5, A6, A8, A10, A14 | no (BabyView frames) |
| Detection, embedding, depth, SAM 3 stages | no (restricted inputs); code included for reading |

## Build

```bash
python analysis/manuscript-2026/revision_capsule/export_revision_capsule.py --force
```

Writes `~/babyview-projects/vss2026/babyview-objects-revision-capsule/` (about 350 MB), then scans it (`--check DIR` scans
only) and fails on any BabyView child or video ID, coder name, absolute path or image file. The child-ID map is written
only to `revision_private/capsule_id_map.csv`. The capsule's own `README.md`, `run.sh` and `requirements.txt` are in
`capsule_files/`.

Choices (2026-12-10): per-child embedding sums for all 35 children are shared (relabeled `participant_01`..`35`, most
recorded hours first); VEDB sums are shared pooled over sessions (the scripts only use the pool); the per-frame scene
table is shared without frame numbers and with video IDs replaced by codes; gold-set and crowd manifests keep only the
columns the reported counts use. Fig. 2's exemplar tiles are drawn gray in the capsule (`capsule/fig2b_tiles.csv` keeps
their formats); `text_numbers.py` checks values only when the manuscript `.tex` files are absent.

## Inventory

`figure_inputs.csv`: every input file the eight data-figure scripts read (traced 2026-12-10 with a hook that logged
reads and sent every write to /dev/null; nothing on disk changed). `main_set.py` and `structure_150.py` were traced the
same way: they rerun from the category means, per-child sums and frame counts alone.

## Still to do

1. Analyses whose inputs are per box or per frame (format shares, scene statistics, depth, clutter, background
   removal, crowd and gold-set scoring) ship as result tables only. The cross-dataset notebook
   (`build_crossdataset_nb.py`) reads only category tables and could be added to `run.sh`.
2. Pushed 2026-12-11 to https://github.com/babyview-project/babyview-objects-revision (public; sums_dinov3.npz via Git LFS). The
   export folder is the checkout: re-export with --force (keeps .git), then commit and push. Still open: Code Ocean, if
   wanted, and the link in the availability statement (the user writes that text).
3. Test (2026-12-10): `run.sh` in a clean copy takes about 5 minutes; all recomputed result tables are identical to the
   shipped ones, and 498 of 499 numbers match. The exception is real: `results/open_renamed_things27/top_children_rdm_stats.csv`
   (frames per child; Results "18,900--95,400 annotated frames each") was written at 16:12 on 2026-11-23, one minute
   before `frames_total.csv` switched to all sampled frames, and was not rerun. Rerun gives 18,950--95,536; only the
   frames column changes. Fixed the same day: `make_revision_fig7_fig8.py` rerun in the repo (child order unchanged;
   statistics identical to 1e-15), Fig A11 titles now use all sampled frames (child 1 "96k"; heatmaps byte-identical),
   `figures/final` and the zip refreshed, capsule re-exported. Results now reads "19,000--95,500" (nearest
   hundred, spec rows updated); all 499 numbers match in the repo and in the re-exported capsule.
