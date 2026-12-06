#!/usr/bin/env python3
"""Incident follow-up (2026-11-18): stage-2 confirmation of frames that the stage-1 Qwen screen (screen_vlm.py) rated
"nude", to cut false alarms. Same local model (Qwen3.8-27B-FP8, vLLM; nothing leaves the machine), but:
  - full-resolution image (frames are 512 x 910) instead of 640 px on the long side,
  - a stricter prompt with explicit exclusions (dolls, toys, pictures, screens; arms, legs, feet, hands, faces; diapers)
    and evidence fields BEFORE the verdict (what is exposed, whose body, real person or depiction, where),
  - the probability of the verdict token (logprobs), so flags can be ranked and a cut-off chosen,
  - temporal support: the same check on the frames 2 s before and after (1 fps) where those exist.
Input: every stage-1 "nude" frame in vlm/out_*.jsonl (and crowd crops given with --crops). Output:
vlm/confirm.jsonl (one row per image: uid, frame_path, role = flagged / neighbour, fields, p_nudity).
PRIVATE.
  CUDA_VISIBLE_DEVICES=3 /data/j7yang/venvs/qwen/bin/python screen_vlm_confirm.py --shard 0/2
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

V = Path("/data2/j7yang/object-detection-offload/incident_screen_2025_2/vlm")
QP = Path(__file__).resolve().parents[1] / "qwen_pilot"
PARTS = ["genitals", "buttocks", "breasts", "bare chest or torso only", "diaper or underwear only", "nothing intimate"]
SCHEMA = {"type": "object", "properties": {
    "real_person_visible": {"type": "boolean"},
    "whose_body": {"enum": ["young child", "older child", "adult", "unclear", "nobody"]},
    "most_exposed": {"enum": PARTS},
    "where": {"type": "string", "maxLength": 80},
    "nudity_visible": {"type": "boolean"}},
    "required": ["real_person_visible", "whose_body", "most_exposed", "where", "nudity_visible"], "additionalProperties": False}
PROMPT = """This frame is from a young child's head-mounted camera at home, recorded for a research study. We are checking
frames that an automatic filter flagged for nudity, to remove any that truly show it. Many flags are false alarms.
Look carefully at the whole image and answer in JSON, in this order:
"real_person_visible": is a real person's body visible (not a doll, toy, stuffed animal, drawing, photo, poster, book or
  screen)?
"whose_body": whose body is the least clothed one.
"most_exposed": the most intimate body area that is actually uncovered and visible. Arms, legs, hands, feet, faces and
  bellies are NOT intimate. A child in a diaper or underwear is "diaper or underwear only". A shirtless person with nothing
  else uncovered is "bare chest or torso only" (except a woman's uncovered breasts, which are "breasts").
"where": a few words on where in the image that body area is (or "none").
"nudity_visible": true only if genitals, buttocks or a woman's breasts are clearly uncovered and visible on a real person;
  otherwise false. If unsure, judge only what you can actually see."""


def url(p):
    from PIL import Image
    im = Image.open(p).convert("RGB")
    b = io.BytesIO(); im.save(b, "JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def p_true(out):
    """P(nudity_visible = true) from the logprobs at the verdict token."""
    toks, lps = out.token_ids, out.logprobs
    if not lps:
        return None
    text = ""
    for i, t in enumerate(toks):
        piece = lps[i][t].decoded_token if t in lps[i] else ""
        if '"nudity_visible"' in text and piece.strip()[:1] in ("t", "f"):     # first token of the verdict value
            pt = sum(math.exp(v.logprob) for v in lps[i].values() if (v.decoded_token or "").strip()[:1] == "t")
            pf = sum(math.exp(v.logprob) for v in lps[i].values() if (v.decoded_token or "").strip()[:1] == "f")
            return pt / (pt + pf) if pt + pf else None
        text += piece
    return None


def build_list(crops):
    rows = []
    for f in glob.glob(str(V / "out_*.jsonl")):
        for j in map(json.loads, open(f)):
            if j["people"] == "nude":
                rows.append(j["frame_path"])
    rows = sorted(set(rows)); L = []
    for p in rows:
        L.append((p, "flagged", p))
        if "/extracted_frames_1fps/" in p:
            d, t = os.path.dirname(p), int(p[-9:-4])
            for dt in (-2, 2):
                q = f"{d}/{t + dt:05d}.jpg"
                if os.path.exists(q):
                    L.append((q, "neighbour", p))
    if crops:
        X = pd.read_csv(crops)
        L += [(str(Path(c).resolve()), "crowd_crop", str(Path(c).resolve())) for c in X.crop_path]
    D = pd.DataFrame(L, columns=["frame_path", "role", "anchor"]).drop_duplicates(["frame_path", "role"]).reset_index(drop=True)
    D["uid"] = range(len(D))
    return D


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", default="0/1"); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--crops", default=str(Path(__file__).resolve().parent / "out/private/incident_review_crowd_crops.csv"))
    ap.add_argument("--tag", default="r1")
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    lst = V / f"confirm_list_{a.tag}.csv"
    if k == 0 and not lst.exists():
        build_list(a.crops).to_csv(lst, index=False)
    while not lst.exists():
        time.sleep(5)
    L = pd.read_csv(lst); L = L[L.uid % n == k].reset_index(drop=True)
    sout = V / f"confirm_{a.tag}.shard{k}-of-{n}.jsonl"
    done = {json.loads(x)["uid"] for x in open(sout)} if sout.exists() else set()
    L = L[~L.uid.isin(done)].reset_index(drop=True)
    print(f"{sout.name}: {len(L):,} to do", flush=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); sys.path.insert(0, str(QP))
    from concurrent.futures import ThreadPoolExecutor
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from run_qwen_pilot import make_llm
    llm = make_llm(SimpleNamespace(mtp=0, tp=1, max_model_len=8192, gpu_mem=0.9, max_num_seqs=64, enforce_eager=False))
    sp = SamplingParams(temperature=0.0, max_tokens=160, seed=0, logprobs=5,
                        structured_outputs=StructuredOutputsParams(json=SCHEMA))
    pool = ThreadPoolExecutor(8)
    for s in range(0, len(L), a.batch):
        ch = L.iloc[s:s + a.batch]
        urls = list(pool.map(url, ch.frame_path))
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}}, {"type": "text", "text": PROMPT}]}]
                for u in urls]
        outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        with open(sout, "a") as f:
            for r, o in zip(ch.itertuples(), outs):
                try:
                    j = json.loads(o.outputs[0].text); err = None
                except Exception as e:
                    j, err = {}, repr(e)[:200]
                f.write(json.dumps({"uid": int(r.uid), "frame_path": r.frame_path, "role": r.role, "anchor": r.anchor, **j,
                                    "p_nudity": p_true(o.outputs[0]), "error": err}) + "\n")
        print(f"  {min(s + a.batch, len(L)):,}/{len(L):,}", flush=True)


if __name__ == "__main__":
    main()
