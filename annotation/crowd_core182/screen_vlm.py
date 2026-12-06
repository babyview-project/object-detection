#!/usr/bin/env python3
"""Incident follow-up (2026-11-18): second-pass nudity screen of BabyView 2025.2 frames with Qwen3.8-27B-FP8 run
locally (vLLM, our GPUs; no image leaves the machine). Frames come from a list (frame_path column), built from the
NudeNet screen and Qwen bath / changing detections (--prepare-test builds the validation list).

Per frame Qwen answers (structured JSON, no thinking):
  people:   "no person" / "clothed" / "partly unclothed" (bare chest or torso, diaper or underwear only, nothing
            intimate visible) / "nude" (genitals, buttocks or breasts visible)
  setting:  "bath or shower" / "diaper change or dressing" / "other"
PRIVATE output (points to sensitive frames): /data2/j7yang/object-detection-offload/incident_screen_2025_2/vlm/
  /data/j7yang/anaconda3/bin/python screen_vlm.py --prepare-test
  CUDA_VISIBLE_DEVICES=3 /data/j7yang/venvs/qwen/bin/python screen_vlm.py --list test --shard 0/2
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

D = Path("/data2/j7yang/object-detection-offload/incident_screen_2025_2"); OUT = D / "vlm"
FRAMES = Path("/ccn2a/dataset/babyview/2025.2/extracted_frames_1fps")
QP = Path(__file__).resolve().parents[1] / "qwen_pilot"
PEOPLE = ["no person", "clothed", "partly unclothed", "nude"]
SETTING = ["bath or shower", "diaper change or dressing", "other"]
SCHEMA = {"type": "object", "properties": {"people": {"enum": PEOPLE}, "setting": {"enum": SETTING}},
          "required": ["people", "setting"], "additionalProperties": False}
PROMPT = """This is a frame from a young child's head-mounted camera, recorded at home for a research study. We are
screening the dataset to find and remove frames that show nudity, so they are never shown to anyone.
Return JSON with two fields.
"people": the least-clothed person visible (including the child's own body, partly visible people and people in mirrors):
  "no person" - no person or body part visible
  "clothed" - everyone visible is clothed
  "partly unclothed" - a bare chest or torso, or only a diaper or underwear, but no genitals, buttocks or breasts visible
  "nude" - genitals, buttocks or breasts are visible
"setting": "bath or shower", "diaper change or dressing", or "other"."""
SIDE = 640


def url(p):
    from PIL import Image
    im = Image.open(p).convert("RGB"); s = SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)))
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def prepare_test():
    """Validation list: every frame of the incident video, the top 600 NudeNet (0.2 Hz) frames, 1,500 random frames."""
    import numpy as np
    rows = []
    v = "S00550001_2023-11-20_3_recAJvn3aIXAdKMgA_rotated"
    rows += [(str(f), "incident_video") for f in sorted((FRAMES / v).glob("*.jpg"))]
    S = pd.read_csv(D / "segments_step5.csv").head(300)
    for r in S.itertuples():
        rows += [(str(FRAMES / r.video / f"{t:05d}.jpg"), "nudenet_top") for t in range(r.start_s, r.end_s + 1, 5)][:3]
    rng = np.random.default_rng(0); vids = sorted(os.listdir(FRAMES))
    for vv in rng.choice(vids, 1500, replace=False):
        fs = sorted(os.listdir(FRAMES / vv))
        if fs:
            rows.append((str(FRAMES / vv / fs[rng.integers(len(fs))]), "random"))
    L = pd.DataFrame(rows, columns=["frame_path", "source"]).drop_duplicates("frame_path").reset_index(drop=True)
    L["uid"] = range(len(L)); OUT.mkdir(parents=True, exist_ok=True); L.to_csv(OUT / "list_test.csv", index=False)
    print(L.source.value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare-test", action="store_true"); ap.add_argument("--list", default="test")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.prepare_test:
        return prepare_test()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(QP))
    import time
    from concurrent.futures import ThreadPoolExecutor
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from run_qwen_pilot import make_llm
    llm = make_llm(SimpleNamespace(mtp=0, tp=1, max_model_len=4096, gpu_mem=0.9, max_num_seqs=128, enforce_eager=False))
    sp = SamplingParams(temperature=0.0, max_tokens=40, seed=0, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    k, n = map(int, a.shard.split("/"))
    lst = OUT / f"list_{a.list}.csv"
    while not lst.exists():                        # model loaded first (holds the GPU); wait for the frame list
        time.sleep(30)
    time.sleep(5)
    L = pd.read_csv(lst); L = L[L.uid % n == k].reset_index(drop=True)
    sout = OUT / f"out_{a.list}.shard{k}-of-{n}.jsonl"
    done = {json.loads(x)["uid"] for x in open(sout)} if sout.exists() else set()
    seen = {json.loads(x)["frame_path"] for f in OUT.glob("out_*.jsonl") if f != sout for x in open(f)}  # other lists
    L = L[~L.uid.isin(done) & ~L.frame_path.isin(seen)].reset_index(drop=True)
    print(f"{sout.name}: {len(L):,} to do ({len(done):,} done)", flush=True)
    pool = ThreadPoolExecutor(a.threads)
    t0 = time.time()
    for s in range(0, len(L), a.batch):
        ch = L.iloc[s:s + a.batch]
        urls = list(pool.map(url, ch.frame_path))
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}}, {"type": "text", "text": PROMPT}]}]
                for u in urls]
        outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        with open(sout, "a") as f:
            for r, o in zip(ch.itertuples(), outs):
                try:
                    j = json.loads(o.outputs[0].text); pe, se, err = j["people"], j["setting"], None
                except Exception as e:
                    pe, se, err = None, None, repr(e)[:200]
                f.write(json.dumps({"uid": int(r.uid), "frame_path": r.frame_path, "people": pe, "setting": se,
                                    "error": err}) + "\n")
        m = min(s + a.batch, len(L))
        print(f"  {m:,}/{len(L):,}  {m / (time.time() - t0):.1f} frames/s", flush=True)


if __name__ == "__main__":
    main()
