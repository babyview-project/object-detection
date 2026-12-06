#!/usr/bin/env python3
"""Candidates and a local picking page for the hand-picked manuscript montages (2026-11-22).

Every BabyView tile of the manuscript montages is chosen by hand from the crops the crowd study (Prolific;
annotation/crowd_core182) judged valid: crop score = share of its raters who did NOT mark it invalid (2-2 tie = .5),
candidate if score > .5; crops flagged by the local nudity screen (any tier above "low") are never shown. The montages
are illustrations of correct exemplars; the error rate is reported separately (each category's crowd precision is
printed next to its name and in Supplemental Figure S_crowd_precision). VEDB, THINGS, LVIS and ImageNet were not
crowd-rated: their candidates are spread random draws (VEDB: Qwen boxes >= 48 px, spread over sessions and videos;
THINGS / LVIS / ImageNet: images mapped to the category), and are hand-picked the same way.

Output (private; family homes): figures/private/montages/picks/{index.html, candidates.csv, cand/...}. Open index.html
in a browser on a machine with access to this folder, click tiles to select, then "Download picks.csv" and save it as
figures/private/montages/picks/picks.csv. make_picked_montages.py builds the panels from it.

  QOV_LABELS=renamed python make_montage_candidates.py
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import make_talk_montages as MT

HERE = Path(__file__).resolve().parent
OUTD = MT.OUT / "picks"
CROWD = HERE.parents[2] / "annotation" / "crowd_core182" / "out" / "private"
N_CAND_OTHER = 30

# panel -> list of (category, {dataset: tiles needed}); BabyView "bv_depicted" = depicted crops only
SPEC = {}
for other, (sim, dis) in MT.STRATEGY.items():
    SPEC[f"similar_dissimilar_{other}"] = [(c, {"bv": 6, other: 6}) for c in sim + dis]      # 2 x 3 tiles each
SPEC["fig3d_animals_by_format"] = [(c, {"bv": 9}) for c in MT.VAR_FORMAT_MAIN]
for a, b in MT.GRID_PAIRS_MAIN:
    SPEC[f"grid_{a}_{b}"] = [(c, {"bv": 9, "vedb": 9}) for c in (a, b)]
SPEC["fig3b_most_depicted"] = [(c, {"bv_depicted": 4, "vedb": 2}) for c in            # 6 categories: legible at 3.4 in
                               pd.read_csv(MT.OUT / "manifest_most_depicted.csv").category.drop_duplicates().head(6)]


def crowd_scores():
    r = pd.read_csv(CROWD / "crowd" / "ratings.csv")
    r = r[r.status == "complete"]
    r["item_id"] = r.filename.str.extract(r"([0-9a-f]{12})\.jpg", expand=False)
    s = r.groupby(["item_id", "category"]).agg(score=("invalid", lambda x: 1 - x.mean()), raters=("invalid", "size"),
                                               qwen_format=("qwen_format", "first")).reset_index()
    ns = pd.read_csv(CROWD / "nudity_screen.csv")
    flagged = set(ns.loc[ns.tier != "low", "file"].str.extract(r"([0-9a-f]{12})\.jpg", expand=False))
    s["nudity_flag"] = s.item_id.isin(flagged)
    prec = pd.read_csv(CROWD / "crowd" / "keep_tiers.csv").set_index("category")
    return s, prec


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    s, prec = crowd_scores()
    rng = np.random.default_rng(0)
    need_vedb = sorted({c for v in SPEC.values() for c, n in v if "vedb" in n})
    vedb = MT.load("vedb") if need_vedb else None
    rows = []
    for panel, items in SPEC.items():
        for cat, need in items:
            for ds, n in need.items():
                d = OUTD / "cand" / ds.replace("_depicted", "") / cat.replace(" ", "_"); d.mkdir(parents=True, exist_ok=True)
                if ds.startswith("bv"):
                    c = s[(s.category == cat) & (s.score > .5) & ~s.nudity_flag]
                    if ds == "bv_depicted":
                        c = c[c.qwen_format != "real"]
                    for r in c.sort_values("score", ascending=False).itertuples():
                        src = CROWD / "img" / "task" / cat / f"{r.item_id}.jpg"
                        if not src.exists():
                            continue
                        dst = d / f"{r.item_id}.jpg"
                        if not dst.exists():
                            shutil.copy(src, dst)
                        rows.append(dict(panel=panel, category=cat, dataset="bv", need=n, file=str(dst.relative_to(OUTD)),
                                         crowd_score=round(r.score, 2), qwen_format=r.qwen_format, item_id=r.item_id))
                elif ds == "vedb":
                    g = vedb[(vedb.category == cat) & (vedb.side >= 48)]
                    for k, r in enumerate(MT.pick(g, N_CAND_OTHER, rng).itertuples()):
                        dst = d / f"{k:03d}.jpg"
                        try:
                            if not dst.exists():
                                MT.tile("vedb", r, size=172, pad=0.12).crop((6, 6, 166, 166)).save(dst, quality=90)
                        except Exception:
                            continue
                        rows.append(dict(panel=panel, category=cat, dataset="vedb", need=n, file=str(dst.relative_to(OUTD)),
                                         qwen_format=r.fmt, video_id=r.video_id, frame_number=r.frame_number,
                                         box=f"{r.xmin},{r.ymin},{r.xmax},{r.ymax}"))
                else:
                    ims = MT._other_images(ds, cat, N_CAND_OTHER, rng, 160)
                    for k, im in enumerate(ims):
                        dst = d / f"{k:03d}.jpg"
                        if not dst.exists():
                            im.save(dst, quality=90)
                        rows.append(dict(panel=panel, category=cat, dataset=ds, need=n, file=str(dst.relative_to(OUTD))))
            print(panel, cat, flush=True)
    C = pd.DataFrame(rows); C.to_csv(OUTD / "candidates.csv", index=False)
    P = {c: dict(precision=round(float(prec.precision[c]), 2), ci_lo=round(float(prec.ci_lo[c]), 2), ci_hi=round(float(prec.ci_hi[c]), 2))
         for c in C.category.unique() if c in prec.index}
    page(C, P)
    short = C.groupby(["panel", "category", "dataset"]).agg(cand=("file", "size"), need=("need", "first"))
    print(short[short.cand < short.need])


def page(C, P):
    data = json.dumps({"cands": C.fillna("").to_dict("records"), "prec": P})
    html = """<!doctype html><html><head><meta charset="utf-8"><title>Montage picks</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:#fafaf8;color:#222}
h2{margin:28px 0 6px;font-size:18px} h3{margin:14px 0 4px;font-size:14px}
.grid{display:flex;flex-wrap:wrap;gap:4px}
.t{position:relative;width:120px;cursor:pointer;border:3px solid transparent}
.t img{width:120px;height:120px;object-fit:cover;display:block}
.t.sel{border-color:#1b9e4b}
.t span{position:absolute;left:2px;bottom:2px;background:rgba(0,0,0,.6);color:#fff;font-size:10px;padding:0 3px}
.cnt{font-weight:600} .ok{color:#1b9e4b} .low{color:#c0392b}
#bar{position:sticky;top:0;background:#fafaf8;padding:8px 0;border-bottom:1px solid #ddd;z-index:2}
</style></head><body>
<div id="bar"><b>Montage picks</b> &nbsp; click tiles to select; selections are kept in this browser.
<button onclick="dl()">Download picks.csv</button> <button onclick="if(confirm('Clear all picks?')){S={};save();render()}">Clear</button>
<span id="tot"></span></div>
<p>BabyView candidates are crops the crowd judged valid (score = share of raters who kept it); crops flagged by the
nudity screen are not shown. VEDB and curated candidates are random draws. Pick exactly the number asked for, choosing
clear, correct exemplars; for "animals by format" mix real objects, toys, pictures and screens.</p>
<div id="root"></div>
<script>
const D=__DATA__; let S={}; try{S=JSON.parse(localStorage.getItem('picks')||'{}')}catch(e){S={}}
function save(){try{localStorage.setItem('picks',JSON.stringify(S))}catch(e){}}
function key(c){return c.panel+'|'+c.category+'|'+c.dataset+'|'+c.file}
function render(){const root=document.getElementById('root');root.innerHTML='';const groups={};
 D.cands.forEach(c=>{(groups[c.panel]=groups[c.panel]||{});const g=c.category+' — '+c.dataset;(groups[c.panel][g]=groups[c.panel][g]||[]).push(c)});
 let tot=0,done=0;
 for(const p in groups){const h=document.createElement('h2');h.textContent=p;root.appendChild(h);
  for(const g in groups[p]){const cs=groups[p][g];const need=cs[0].need;const n=cs.filter(c=>S[key(c)]).length;tot++;if(n==need)done++;
   const pr=D.prec[cs[0].category];const h3=document.createElement('h3');
   h3.innerHTML=g+(pr&&cs[0].dataset=='bv'?` (crowd precision ${pr.precision} [${pr.ci_lo}, ${pr.ci_hi}])`:'')+
    ` — <span class="cnt ${n==need?'ok':'low'}">${n} / ${need}</span>`;root.appendChild(h3);
   const grid=document.createElement('div');grid.className='grid';
   cs.forEach(c=>{const t=document.createElement('div');t.className='t'+(S[key(c)]?' sel':'');
    t.innerHTML=`<img loading="lazy" src="${c.file}"><span>${c.crowd_score!==''?c.crowd_score+' · ':''}${c.qwen_format||''}</span>`;
    t.onclick=()=>{if(S[key(c)])delete S[key(c)];else S[key(c)]=1;save();render()};grid.appendChild(t)});
   root.appendChild(grid)}}
 document.getElementById('tot').textContent=` ${done} of ${tot} groups complete`}
function dl(){const rows=[['panel','category','dataset','file']];
 D.cands.forEach(c=>{if(S[key(c)])rows.push([c.panel,c.category,c.dataset,c.file])});
 const b=new Blob([rows.map(r=>r.map(x=>'"'+String(x).replace(/"/g,'""')+'"').join(',')).join('\\n')],{type:'text/csv'});
 const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='picks.csv';a.click()}
render();
</script></body></html>"""
    (OUTD / "index.html").write_text(html.replace("__DATA__", data))
    print("wrote", OUTD / "index.html")


if __name__ == "__main__":
    main()
