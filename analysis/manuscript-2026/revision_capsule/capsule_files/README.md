# BabyView Objects: code and reproducibility capsule

Code, de-identified data and a fixed compute environment for *Characterizing the visual representation of objects from
the child's view* (Yang, Sepuri, Tan, Aw, Frank & Long). This repository follows the Code Ocean capsule layout and is
the single source for the paper's code and shareable data. The version for the original submission is kept as the git
tag `submission-2025` (Code Ocean: https://doi.org/10.24433/CO.0860553.v1).

| | |
|---|---|
| `code/notebooks/` | six numbered notebooks, one per part of the Results, ending with a check of every number in the text |
| `code/analysis/objects/` | the analysis and figure scripts the notebooks run, and the scripts that built the category tables |
| `code/annotation/` | detection with Qwen3.8-27B (`detection/`), human validation (`gold_set/`, `crowd_study/`, `domain_review/`) |
| `code/analysis/vedb/`, `code/analysis/curated_datasets/` | VEDB frames; ImageNet and LVIS preparation |
| `code/run` | the Reproducible Run: executes the notebooks and saves them, the figures and the tables to `results/` |
| `data/` | the de-identified tables the analyses read ([`data/README.md`](data/README.md)) |
| `environment/` | Dockerfile and pinned Python packages |

[`code/README.md`](code/README.md) lists every script, in the order the analyses were run, with the part of the paper
it supports.

## Where the data are

| Data | Where |
|---|---|
| Category-mean embeddings, per-child and per-session counts and embedding sums, format counts, scene statistics, mappings, crowd and gold-set summaries, every result table | this repository, `data/` (CC0) |
| BabyView videos (2025.2 release) | Databrary, https://www.databrary.org/volume/1882, under the BabyView data-use agreement |
| VEDB videos | Databrary, https://www.databrary.org/volume/1612 |
| THINGS, LVIS, ImageNet images | https://osf.io/jum2f, https://www.lvisdataset.org, https://image-net.org (under their own terms) |
| Object crops from children's views (9,134, screened and checked by a person) | browsable at https://ucsdlearninglabs.org/babyview-objects/ |

Frames, crops, detection boxes and per-box embeddings of BabyView are derived from the videos and are shared only under
the BabyView data-use agreement. Children appear as `participant_01`..`participant_35` (most recorded hours first),
video IDs are replaced by codes, and coders by CoderA/CoderB.

## 1. System requirements

- Linux or macOS (Windows through WSL2 or Code Ocean); Python 3.12 (tested 3.12.8); packages in
  [`environment/requirements.txt`](environment/requirements.txt). No GPU and no non-standard hardware.
- About 2 GB of free disk for the working copy; 8 GB of RAM. Jupyter (nbconvert) runs the notebooks; it is in the requirements.
- Git LFS (https://git-lfs.com) to fetch the embedding sums (`data/**/sums_dinov3.npz`).
- The detection, embedding, depth and segmentation scripts in `code/` need the restricted videos and NVIDIA GPUs; they
  are included so every step can be read and rerun with data access, but the Reproducible Run does not call them.

## 2. Installation

Code Ocean: open the capsule and press **Reproducible Run** (the environment is built from `environment/`).

Locally (about 2 minutes):

```bash
git lfs install
git clone https://github.com/babyview-project/babyview-objects-manuscript.git
cd babyview-objects-manuscript
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r environment/requirements.txt
```

## 3. Demo and expected output

```bash
./code/run                    # all six notebooks, about 15 minutes on 4 cores
./code/run 06_number_check    # only the number check, under a minute
```

Each notebook reruns one part of the Results from `data/`: (1) detection validation and the category set,
(2) frequency, (3) exemplar similarity, (4) category geometry and domain clustering, (5) individual children and age,
(6) the number check. The last compares each of the 381 numbers the manuscript reports with the table, row and column
it comes from (`data/analysis/objects/results/numbers/text_numbers_spec/`) and ends with "381 numbers; 381 match their
source". Outputs: `results/notebooks/` (the executed notebooks), `results/figures/` (Figs. 2, 4 and 5 and Supplemental
Figs. A1–A4, A8, A13–A15, by their names in the paper), `results/tables/` (every result table, recomputed).

## 4. What is not rerun here

Figures that show images from children's homes (Figs. 1 and 3, Supplemental Figs. A5–A7, A9–A12, A16) and analyses
that need per-box or per-frame data (format shares, background removal, blur, repeated views, the crowd and gold-set
scoring) need the restricted videos. Their code is in `code/` (Part B of `code/README.md`) and their results are tables
in `data/`, which the number check covers. Fig. 2's exemplar tiles are drawn gray.

## License

Code: MIT ([`code/LICENSE`](code/LICENSE)). Data: CC0 1.0 ([`data/LICENSE`](data/LICENSE)). Lato fonts
(`code/analysis/qwen-open-vocab/fonts/`): SIL Open Font License.
