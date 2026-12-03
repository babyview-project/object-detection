#!/usr/bin/env python3
"""Metric depth per detected object (2026-12-01); one shard per GPU, written in resumable chunks.

Inputs (from depth_pro_sample.py): out/private/depth/{sample,all}_{frames,boxes}.csv.gz (sorted by frame)
Models:
  dp2  Depth Pro 2, H+ (apple-aiml-research/ml-depth-pro-2; env /data/j7yang/anaconda3/envs/depthpro2), bfloat16
  dp1  Depth Pro (apple/DepthPro-hf via transformers; analysis env), float16
Frames go in whole (no crop). BabyView at its stored 512 x 910. VEDB (2048 x 1536) optionally downscaled so the long side
is --vedb-long pixels (0 = full size); boxes are scaled by the same factor, and `scale` is saved, because the model's
focal length is then in downscaled pixels (a physical focal length must be multiplied by `scale` before rescaling).
The focal length is the model's own estimate per frame and is saved: depth = f_px / (width * inverse depth), so depths
rescale exactly to a camera's known focal length afterward.
Per box: median depth in the box, in its central half, and the 10th percentile; per frame: median depth, focal length.
Outputs (private): out/private/depth/{model}_{frames}{_vNNNN}/{frames,boxes}_shard{i}of{n}_part{k}.csv.gz
  (one part per --chunk frames; existing parts are skipped, so a rerun resumes)
  HF_HOME=/data2/j7yang/hf_cache CUDA_VISIBLE_DEVICES=3 python depth_run.py --model dp2 --frames all --shard 0 --nshards 3
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "analysis" / "qwen-open-vocab" / "out" / "private" / "depth"
ROOT = {"bv": ("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps", "{:05d}"),
        "vedb": ("/ccn2a/dataset/babyview/related_data/vedb_1612/extracted_frames_1fps", "{:08d}")}


def box_stats(D, x0, y0, x1, y1):
    H, W = D.shape
    x0, x1 = int(np.clip(np.floor(x0), 0, W - 1)), int(np.clip(np.ceil(x1), 1, W))
    y0, y1 = int(np.clip(np.floor(y0), 0, H - 1)), int(np.clip(np.ceil(y1), 1, H))
    r = D[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    h, w = r.shape
    c = r[h // 4:max(h - h // 4, h // 4 + 1), w // 4:max(w - w // 4, w // 4 + 1)]
    return float(np.median(r)), float(np.median(c)), float(np.percentile(r, 10))


class Frames(torch.utils.data.Dataset):
    def __init__(self, rows, vedb_long):
        self.rows, self.vedb_long = rows, vedb_long

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ds, vid, fno = self.rows[i]
        root, fmt = ROOT[ds]
        try:
            im = Image.open(f"{root}/{vid}/{fmt.format(int(fno))}.jpg").convert("RGB")
        except OSError:
            return i, None, 1.0, (0, 0)
        w0, h0 = im.size; s = 1.0
        if ds == "vedb" and self.vedb_long and max(w0, h0) > self.vedb_long:
            s = self.vedb_long / max(w0, h0)
            im = im.resize((round(w0 * s), round(h0 * s)), Image.BILINEAR)
        return i, np.asarray(im), s, (w0, h0)


def identity(x):
    return x


class DP2:
    def __init__(self):
        from depth_pro_2 import create_model_and_transforms
        self.model, self.tf = create_model_and_transforms("depthpro2-h", device="cuda")

    @torch.no_grad()
    def __call__(self, a):
        p = self.model.infer(self.tf(a).to("cuda"))
        return p["depth"].float().cpu().numpy(), float(p["focallength_px"])


class DP1:
    def __init__(self):
        from transformers import DepthProForDepthEstimation, DepthProImageProcessor
        self.proc = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
        self.model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", torch_dtype=torch.float16).to("cuda").eval()

    @torch.no_grad()
    def __call__(self, a):
        im = Image.fromarray(a)
        inp = self.proc(images=[im], return_tensors="pt").to("cuda")
        out = self.model(**{k: v.half() if v.is_floating_point() else v for k, v in inp.items()})
        p = self.proc.post_process_depth_estimation(out, target_sizes=[(im.height, im.width)])[0]
        return p["predicted_depth"].float().cpu().numpy(), float(p["focal_length"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["dp1", "dp2"], required=True)
    ap.add_argument("--frames", choices=["sample", "all"], default="sample")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--vedb-long", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0, help="first N frames per dataset of the shard (tests)")
    ap.add_argument("--only", choices=["bv", "vedb"], default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    S = pd.read_csv(OUT / f"{a.frames}_frames.csv.gz", dtype={"video_id": str})
    if a.only:
        S = S[S.dataset == a.only]
    S = S.iloc[a.shard::a.nshards].reset_index(drop=True)
    if a.limit:
        S = S.groupby("dataset", group_keys=False).head(a.limit).reset_index(drop=True)
    sub = OUT / (f"{a.model}_{a.frames}" + (f"_v{a.vedb_long}" if a.vedb_long else "") + (f"_{a.only}" if a.only else "")
                 + ("_limit" if a.limit else ""))
    sub.mkdir(parents=True, exist_ok=True)
    nparts = (len(S) + a.chunk - 1) // a.chunk
    todo = [k for k in range(nparts) if not (sub / f"boxes_shard{a.shard}of{a.nshards}_part{k}.csv.gz").exists()]
    print(f"shard {a.shard}: {len(S):,} frames, {nparts} parts, {len(todo)} to do -> {sub}", flush=True)
    if not todo:
        return
    t0 = time.time()
    Bx = pd.read_csv(OUT / f"{a.frames}_boxes.csv.gz", dtype={"video_id": str})
    Bx = Bx.sort_values(["dataset", "video_id", "frame_number"], kind="stable").reset_index(drop=True)
    key =Bx.dataset + "|" + Bx.video_id + "|" + Bx.frame_number.astype(str)
    chg = np.flatnonzero(np.r_[True, key.values[1:] != key.values[:-1], True])
    span = {key.values[s]: (s, e) for s, e in zip(chg[:-1], chg[1:])}
    B = {c: Bx[c].values for c in ("label", "cat", "format", "xmin", "ymin", "xmax", "ymax")}
    print(f"shard {a.shard}: {len(Bx):,} boxes indexed in {time.time() - t0:.0f}s", flush=True)
    del Bx, key
    net = DP2() if a.model == "dp2" else DP1()
    done = 0; t0 = time.time()
    for k in todo:
        P = S.iloc[k * a.chunk:(k + 1) * a.chunk]
        rows = list(P[["dataset", "video_id", "frame_number"]].itertuples(index=False, name=None))
        dl = torch.utils.data.DataLoader(Frames(rows, a.vedb_long), batch_size=None, num_workers=a.workers, prefetch_factor=4,
                                         collate_fn=identity)
        frows, brows = [], []
        for i, arr, s, (w0, h0) in dl:
            if arr is None:
                continue
            ds, vid, fno = rows[i]
            D, f = net(arr)
            H, W = D.shape
            frows.append(dict(dataset=ds, video_id=vid, frame_number=int(fno), width=w0, height=h0, scale=s,
                              frame_median_m=float(np.median(D)), focal_px=f))
            se = span.get(f"{ds}|{vid}|{int(fno)}")
            if se is not None:
                for j in range(*se):
                    x0, y0, x1, y1 = (B["xmin"][j] * s, B["ymin"][j] * s, B["xmax"][j] * s, B["ymax"][j] * s)
                    m, mc, p10 = box_stats(D, x0, y0, x1, y1)
                    brows.append(dict(dataset=ds, video_id=vid, frame_number=int(fno), label=B["label"][j], cat=B["cat"][j],
                                      format=B["format"][j], area=(x1 - x0) * (y1 - y0) / (W * H), cx=(x0 + x1) / 2 / W,
                                      cy=(y0 + y1) / 2 / H, depth_m=m, depth_center_m=mc, depth_p10_m=p10))
            done += 1
            if done % 2000 == 0:
                print(f"shard {a.shard}: {done:,} frames this run ({(time.time() - t0) / done:.3f}s/frame), part {k + 1}/{nparts}", flush=True)
        fr = pd.DataFrame(frows).merge(P, on=["dataset", "video_id", "frame_number"], how="left")
        fr.to_csv(sub / f"frames_shard{a.shard}of{a.nshards}_part{k}.csv.gz", index=False)
        pd.DataFrame(brows).to_csv(sub / f"boxes_shard{a.shard}of{a.nshards}_part{k}.csv.gz", index=False)  # written last = part done
    print(f"shard {a.shard} done: {done:,} frames in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
