# Qwen + DINOv3 explorer (lab-internal)

Interactive page for browsing BabyView object crops by their DINOv3 embedding. It works like the CCN variability
explorer (vislearnlab/babyview-variability-explorer), but uses the revision's data: Qwen3.8-27B open-vocabulary boxes
(renamed labels) in the 150 main-set categories except `glasses` (149), left out because its crops are mostly faces.

**Privacy: lab use only.** Crops and frames come from family homes. The payload sits in a `chmod 700` folder on /data2, and
`serve.sh` binds to 127.0.0.1. Don't put this on GitHub Pages or any public host. A public version would need a
privacy-filtered crop set first.

**Face screen** (2026-12-11; `face_screen.py`, the crowd study's detectors and thresholds: YuNet >= .6 or SAM 3
"human face" >= .35). Crops with a face are left out, and every face found in a frame is blurred before the crops and
frame thumbnails are cut. Detectors miss some faces (back of the head, heavy blur, tiny faces), so the page stays
behind the password regardless.

**Hosted for the team** (2026-12-11) on the lab web server, behind a shared password and marked noindex. The
server, path and deploy steps are kept out of git (`deploy/DEPLOY_PRIVATE.md`; see `deploy/DEPLOY.md`). `serve.sh` is still the way to
view it on ccn2.

- 9,000 crops: 15 per category and age bin, random, from the BabyView rows of `out/private/bv_vedb_renamed/sample_dinov3.npz`.
- t-SNE and UMAP layouts. Color by THINGS domain, category, Qwen format, age bin, child, or category dispersion.
  Filter by any combination of these.
- Click a crop to pin it. The frame panel then shows the whole frame with every Qwen box, and the crop's box in orange.
- Select one category to get a montage of its crops, with age bins as columns and formats as rows.
- "Re-embed selected" re-runs t-SNE in the browser on the filtered crops (up to 1,600).
- Category scatter: frame prevalence, depicted share, and global and local dispersion. **Dispersion is exploratory**
  (CCN 2026 definitions on DINOv3, 250 boxes per category, 10 draws). It isn't a manuscript measure.

```bash
QOV_LABELS=renamed python build_explorer_data.py --keys-only               # the selection (no images)
CUDA_VISIBLE_DEVICES=7 /data/j7yang/venvs/qwen/bin/python face_screen.py   # face screen (cached; only new items run)
QOV_LABELS=renamed python build_explorer_data.py      # ~2 min; writes /data2/j7yang/object-detection-offload/qwen_explorer
bash serve.sh                                          # picks a free port (8840+) and prints the ssh tunnel command
                                                       # (8765 is taken by another user's server)
```

`data` is a symlink to the payload folder (git-ignored).
