# Real-world size in children's everyday views (VSS 2027 abstract)

Results behind the abstract *"Real real-world size: How children experience object categories of different real-world
sizes in everyday life."* Analyses run 2026-12-04/05. All numbers come from `realworld_size.py` (`analyze`, `claims`), and
the figures from `realworld_size_report.py`. Every figure shows aggregates only (children as anonymous dots, categories, RDMs).

**In one paragraph.** Across ~1,400 hours of children's head-camera video, the real-world size of a category predicts
*where* it shows up in the view: big things are farther away and still take up far more of the frame. Small things come
within reach more often, but even then stay small on screen. The main exceptions are vehicles and wild/farm animals,
which children see almost only as toys, books and screens. In a vision model's embeddings of these views (DINOv3),
categories of similar real-world size look more alike. This holds even after controlling for how big and how far away
they appear (and for animacy and semantic domain), in every child and across every slice of the data, with no change
from 6 to 37 months.

---

## 1. Data and pipeline

| Step | What | Details |
|---|---|---|
| Video | BabyView head-mounted camera | 35 children, 5.7–36.6 months; frames sampled at 0.2 Hz (1,026,746 frames ≈ 1,426 h of video) |
| Objects | Qwen open-vocabulary detection | boxes, a basic-level name, and a format label (*real* vs. *toy / picture / drawing / screen …*) |
| Categories | Main set of 150 crowd-validated categories | no body parts or outdoor categories; 4,943,338 boxes in 942,520 frames |
| Distance | Depth Pro 2 (monocular metric depth) | median depth in the central half of each box, rescaled to the GoPro's specified focal length (430 px) |
| Visual size | box area / frame area | "share of the frame" |
| Real-world size | THINGSplus size ratings (Stoinski et al., 2024) | adult ratings on a 0–520 scale (grain of sand … skyscraper); category = matching THINGS concept (exact match for 139 / 150) |
| Size groups | thirds of the 150 categories by rating | small 153–233 (eraser, spoon, cup …), medium 235–266 (pot, backpack, pillow …), big 267–397 (chair, couch, bed, truck …) |
| Embeddings | DINOv3 ViT-B/16 on each box crop | category vector = mean of L2-normalized box vectors; RDM = cosine distance after z-scoring across categories |
| Animacy / domain | THINGS-27 domains used in the manuscript | animacy = the *animal* domain |

Real-world size is **external** (adult ratings), so "big things are farther away" is not built in. If we instead
estimated physical size from depth × box size, that result would be partly true by construction.

Unless noted, **child-level numbers** use real objects only: per child, the median over that child's boxes, then the mean
over children. Category-level numbers include all formats.

---

## 2. Big things are farther away and fill more of the view

![distance and visual size](figures/fig1_distance_visual_size.png)

| | small | medium | big |
|---|---|---|---|
| distance (m) | 0.89 [0.82, 0.97] | 1.47 [1.36, 1.59] | 1.51 [1.39, 1.63] |
| share of the frame | 1.0% [1.0, 1.1] | 2.3% [2.0, 2.7] | 8.6% [7.3, 9.9] |

*Mean over 35 children [95% CI].*

- Big objects are **1.69× as far** as small ones [1.54, 1.86]. Medium and big don't differ (1.03× [0.94, 1.12]), so the
  step in distance is from small to everything else.
- Big objects fill **8.2× as much of the frame** as small ones [7.2, 9.5]. Every step is reliable: medium/small 2.2×,
  big/medium 3.7×.
- So distance only partly offsets real-world size: objects that are bigger in the world are also bigger in the view.

Per category (all formats, 150 categories):

![categories](figures/fig3_categories.png)

- Real-world size vs. visual size: **ρ = .71** [.64, .78]. Real objects only: .71 [.61, .78].
- Real-world size vs. distance: ρ = .35 [.18, .50]. Real objects only: **.44** [.29, .58]. The depicted categories
  (open dots) pull it down: big categories seen as toys and pictures sit at about 0.5 m.

## 3. Small things come close, but stay small

![near views](figures/fig2_near_views.png)

- **23.7%** [21.5, 25.9] of small-object views are within 0.5 m, against 14.5% for big objects. The difference is
  9.1 percentage points [6.5, 11.7].
- Within 0.5 m, small objects fill only **3.5%** of the frame [3.3, 3.8]. Big objects at the same range fill 35.7%,
  10.1× more [9.3, 10.9].
- So "small objects can look big when close" is true only in a limited sense. A small object up close covers about as
  much of the view as a medium object at its usual distance (2.3%). It never comes near the size of a big object.

**Not supported: small objects vary more in visual size.** Spread across views within a category (10–90% range,
log10 area) is about the same or *larger* for big categories (1.16 small, 1.34 medium, 1.31 big; across categories
ρ = +.29 with size).

## 4. The exceptions: vehicles and wild/farm animals are depictions

![depictions](figures/fig4_depictions.png)

- **Trucks, buses, tractors and fire trucks are 97.7–99.6% depicted.** They sit at 0.44–0.75 m and fill 2.1–2.7% of the
  frame, about as near and as small as the small third (0.76 m and 1.0%, all formats).
- **Wild and farm animals are 98–99.6% depicted** (lion, cow, pig, sheep, monkey, tiger, bear …).
- Not every vehicle or animal is a depiction:
  - Bicycles (29% depicted), shopping carts (76%) and tricycles (91%) are mostly real or mixed, and are seen at about
    1.4–1.8 m, like other big things.
  - Cats and dogs are only 64–65% depicted, because many are real pets.
- So, for many big categories, children's views carry the size cue of a toy, not of the real thing.

## 5. Embeddings of children's views are organized by real-world size

![RDM by size](figures/fig5_rdm_size.png)

- The more two categories differ in rated size, the more different their DINOv3 embeddings:
  **ρ = .27** [.19, .36] (Spearman over 11,175 category pairs; 95% CI from a category bootstrap). Right panel: mean
  embedding distance rises steadily across deciles of size difference.
- **Controls.** Partialling out the pairwise differences in visual size, distance, animacy and semantic domain gives
  **ρ = .14** [.08, .20]. About half of the raw relation is carried by these cues, and half is not.
- **Within a domain** (only pairs in the same domain, e.g., furniture vs. furniture; visual size and distance partialled):
  - real objects: ρ = .21 [.07, .35];
  - all formats: ρ = .14 [−.01, .29]. Not reliable, so the within-domain claim is for real objects only.

## 6. Robustness: slices of the data and individual children

![robustness](figures/fig6_robustness.png)

| slice | ρ, no controls | ρ, all controls | ρ, within domain |
|---|---|---|---|
| all | .27 [.19, .36] | .14 [.08, .20] | .14 [−.01, .29] |
| real objects | .30 [.22, .39] | .14 [.08, .21] | .21 [.07, .35] |
| far half of views | .30 [.22, .39] | .17 [.10, .24] | .15 [.01, .32] |
| near half | .22 [.15, .30] | .10 [.04, .16] | .13 [−.01, .28] |
| small on screen | .29 [.21, .38] | .15 [.08, .22] | .14 [.00, .30] |
| large on screen | .25 [.18, .33] | .12 [.06, .18] | .11 [−.03, .27] |
| younger (≤ 17.3 mo) | .26 [.19, .35] | .15 [.09, .21] | .15 [.01, .31] |
| older (> 17.3 mo) | .27 [.19, .36] | .14 [.08, .21] | .16 [.01, .32] |

- Near/far and large/small on screen are **median splits within each category**, so each half has the same categories.
- Differences between slices (all controls):
  - far − near = **.07** [.02, .12], so the size signal is weaker in near views;
  - small − large on screen = .03 [−.02, .08], not reliable;
  - older − younger = −.01 [−.04, .02], no difference.
- **Each child separately** (32 children with ≥ 30 categories): every child is positive. Mean ρ = .24, and .14 with all
  controls (95% CI [.13, .15]).
- RDMs from opposite halves agree closely: near vs. far ρ = .84, large vs. small .86, younger vs. older .95.

## 7. Development (6–37 months)

![age](figures/fig7_age.png)

- Within children, distance and visual size show **no reliable change with age** in any size group (mixed model,
  per-child-month medians, real objects):
  - distance: −3.7%, −2.5% and −3.1% per year (CIs from about −10% to +3%);
  - visual size: −2.1%, +3.1% and +4.1% per year (CIs from about −9% to +13%).
- The RDM's size organization is the same in younger and older children (above).
- The CIs are wide, so this is "no change detected", not evidence that the measures are equivalent across ages. The
  mobility idea (older, mobile children see big things from farther away) is not supported.

**Why is it flat? A follow-up check** (`realworld_size_age.py`, `age_diagnostics.csv`)

![age diagnostics](figures/fig8_age_diagnostics.png)

- **The pipeline does detect age changes.** Whole-scene depth (the median of the full depth map) rises
  **+9.9% per year** within children [+3.9, +16.2], in the same frames.
- **Objects barely follow.** With category held fixed, objects are +1.8% per year farther [+0.4, +3.2]: medium
  +3.4%, big +2.8%, small −0.9% (n.s.). This is not robust. A more conservative version (average over categories
  per child-month first) gives +1.7% [−0.9, +4.2]; only medium categories stay reliable (+3.6% [+0.4, +6.9]). Of the
  17 children followed ≥ 12 months, 10 show a rise.
- **The mix changes.** Older children's views have ~10% more main-set objects per frame per year. A few frequent,
  distant categories lose share (curtain, ceiling light, plant, chair), and nearby ones gain (table, cup, pillow,
  phone). This fits young infants spending more time lying down or being carried and looking at the room, and older
  children spending more time at tables with objects in hand. Across all categories, though, the change in share
  barely tracks distance (Spearman −.11).
- **Summary.** As children grow, the room they see gets deeper, but the objects detected in it come from about the
  same distances. Any within-category increase is small (≤ ~3% per year), against ~10% per year for the scene.

---

## 8. Caveats

- **Distance scale.** Absolute distances assume the GoPro's specified focal length. Comparisons between size groups
  within BabyView don't depend on this.
- **DINOv3** describes the images. It is not a model of children's perception, so we say "the embeddings of children's
  views", not "children's representations".
- **Size ratings** are adults' ratings of the concept (THINGSplus). For 11 broad categories (e.g., *garment*, *utensil*,
  *decoration*) the rating is the median over the THINGS concepts mapped to them.
- **Detection.** Qwen boxes are detections, not hand labels. Format (real vs. depicted) is Qwen's label.

## 9. Files

- Code: `analysis/qwen-open-vocab/realworld_size.py` (`prep`, `analyze`, `claims`) and `realworld_size_report.py` (figures).
- Tables in `results/realworld_size/`:
  - `claims.csv`: every number in the abstract, with 95% CI;
  - `size_groups.csv`, `size_correlations.csv`, `category_stats_{real,all}.csv`;
  - `depicted_vehicles_animals.csv`, `domains.csv`;
  - `rdm_size.csv`, `rdm_size_controls.csv`, `rdm_slice_agreement.csv`, `development.csv`.
- Private (not in the repo): the per-box table and DINOv3 sums in `out/private/realworld_size/`.
- Size ratings: THINGSplus object-level property ratings (OSF jum2f), local copy in `/data2/j7yang/ext/thingsplus/`.
