#!/usr/bin/env python3
"""Long tail of the open-vocabulary categories without body parts (SI 1.2; 2026-12-18).

The power-law fit of build_open_nb.py section 2 (frame prevalence pooled over children; make_subject_figures.fit), on the
Tier 1 list without body parts (body_parts.py: 795 of the 828 categories; no body parts or people). Only the overall rows (all formats, real
only) are written: the per-domain rows of open_long_tail_powerlaw.csv predate the THINGS-27 domain review.
Output: results/open_renamed_things27/open_long_tail_powerlaw_795.csv
  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python open_long_tail_nobody.py
"""
import sys; from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import variant as V
from make_subject_figures import ORDER, fit
import body_parts as BP
OPEN=V.out_dir(HERE/"out"/"private"/"open"); RES=HERE/"results"/("open"+V.SUFFIX)
cats=pd.read_csv(OPEN/"categories.csv",index_col=0); DOM=cats.domain.to_dict()
fbc=pd.read_csv(OPEN/"frames_by_child.csv").set_index(["subject","cat"]); ftot=pd.read_csv(OPEN/"frames_total.csv").set_index("subject").frames
def run(CATS):
    N=ftot.sum(); prev={p: fbc[f"frames_{p}"].groupby(level="cat").sum().reindex(CATS).fillna(0)/N for p in ("all","real")}
    fits=[]
    for p in ("all","real"):
        v=prev[p][prev[p]>0]; _,a,i,r2=fit(v.values); fits.append({"formats":p,"domain":"all","n":len(v),"alpha":a,"r2_log":r2})
        for d in ORDER:
            vv=v[[DOM.get(c)==d for c in v.index]]
            if len(vv)>=5:
                _,a,i,r2=fit(vv.values); fits.append({"formats":p,"domain":d,"n":len(vv),"alpha":a,"r2_log":r2})
    return pd.DataFrame(fits)

if __name__ == "__main__":
    keep = [c for c, k in zip(cats.index, BP.drop_body_parts(cats.index)) if k]
    new = run(keep); new = new[new.domain == "all"]
    new.to_csv(RES / "open_long_tail_powerlaw_795.csv", index=False); print(new.round(3).to_string())
