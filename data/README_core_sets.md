# Category sets (2026-11-22)

- `included_categories_qwen_core.txt` (150): the **main set** used by every main-text result. The cross-dataset core
  (categories with >= 30 exemplars in BabyView, VEDB, THINGS, LVIS and ImageNet) restricted to those that pass the crowd
  validity study (category precision > .50, ties = .5; `annotation/crowd_core182/out/private/crowd/keep_tiers.csv`).
  bathtub was withdrawn from the crowd study (2026-11-18) and is excluded. The two outdoor categories (building, stick;
  CDI "outside") were removed on 2026-11-22: a domain of two categories cannot be analyzed. No body-part or people
  categories are in the set (privacy; body-part boxes are also left out of the frame-level statistics).
- `included_categories_qwen_core_real.txt` (136): the main set restricted to the real-object core.
- `included_categories_qwen_core182.txt`, `included_categories_qwen_core_real164.txt`: the earlier core (frozen). The
  annotation studies that sampled from it (crowd study, category audit, domain review, SAM 3 sample) read these.
