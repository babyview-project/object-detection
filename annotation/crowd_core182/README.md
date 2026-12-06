# crowd_core182/: Prolific check of Qwen's names for the 182 core categories (objects-gallerize)

A repeat of the 868-hour crop-validation study (`annotation/precision_868h/`, objects-gallerize) on the revision's
detector and categories. Prolific participants see one page per category of Qwen crops and mark the **invalid** ones
(another category, empty or unrecognisable). The result is per-category precision of Qwen's renamed labels on BabyView,
from naive raters, for all 182 core categories. It complements the RA category audit (`annotation/category_audit/`:
53 depiction-heavy categories, BabyView and VEDB, name and format).

## Design (2026-11-16)

| | |
|---|---|
| Categories | the 182 core categories (`data/included_categories_qwen_core.txt`) |
| Sample | 30 BabyView boxes per category (5,460 crops), random over all of Qwen's boxes for the category (renamed labels), spread over children and videos: round-robin over the 35 children, one box per video before any video repeats. No size or format filter (matches the analyses). Boxes whose padded crop overlaps a face box Qwen found in the frame are skipped |
| Crop | Qwen's box padded by 25% of its width / height on every side (crop = 1.5 × the box), clipped at the frame edge, so objects Qwen's box cuts off stay visible. Optional outline of the original box (`--outline`) |
| Buckets | each category's 30 crops split into 2 buckets of 15, alternating along the spread order (each bucket spans many children). One participant = one bucket = all 182 categories, one page each (15 crops + 1 attention-check tile) |
| Raters | 5 per crop (10 complete participants: 2 buckets × 5); recruit replacements for exclusions |
| Exclusion | participants who miss more than a set share of attention-check tiles (rule to fix before launch) |
| Measures | per crop: share of raters marking it invalid, majority verdict; per category: precision = share of crops judged valid by majority (Wilson CI) and the mean valid share; agreement: Fleiss' κ per bucket |

## Steps

```bash
cd annotation/crowd_core182
/data/j7yang/anaconda3/bin/python sample_crowd.py          # out/private/manifest.csv, out/private/img/<class>/<id>.jpg,
                                                          # gallerize/annotations.csv
```

`out/` is a symlink to `/data2/j7yang/object-detection-offload/annotation/crowd_core182/out` (git-ignored). Crops show
family homes: they are served only by the gallerize server (`DATA_SOURCE=local_csv`, `IMG_DIR` = `out/private/img`,
images behind its `API_KEY`), never committed or posted publicly. `gallerize/annotations.csv` holds opaque item ids only.

## Settings to change in objects-gallerize for this run

| Where | Now | Set to |
|---|---|---|
| `server/store.js`, `NUM_BUCKETS` | 4 | 2 (the number of `shuffled_index` values in `annotations.csv`) |
| `server/store.js`, bucket cap in `assign-worker-index` (`< 3`) | 3 | 5 (raise for replacements; the cap counts every assigned worker, including returns) |
| `src/components/study/study.js`, `num` | 25 | 15 |
| `src/components/study/study.js`, instructions | "24 detections" | "15 detections"; say that the crop shows some space around the object, and that toys, pictures and screens of the object count as the object (as in the category audit) |
| server `.env` | | `DATA_SOURCE=local_csv`, `DATA_CSV_PATH` = `gallerize/annotations.csv`, `IMG_DIR` = `out/private/img`, a new `API_KEY` |
| `PROLIFIC_COMPLETION_URL` (Trial.js) | old study | the new study's completion code |

Responses go to MongoDB (`prolific_responses`): one row per crop marked invalid (`trial_type: invalid_drawing`), one row
per missed attention check (`attention_check`). Crops with no row were judged valid. A page with nothing marked writes
nothing, so pages seen cannot be told from pages not reached: analyse only participants who completed the study (the
Prolific completion list), for whom every page of their bucket was seen.
