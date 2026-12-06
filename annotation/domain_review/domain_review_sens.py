#!/usr/bin/env python3
"""Domain review: compare RA domain choices with the current assignments, and recompute Fig 6A's measure (DINOv3,
between - within domain distance / SD; 10,000 within-domain bootstrap draws; BH across the 4 BabyView comparisons)
with each RA's domains, for both schemes (CDI, THINGS-27). Uses mapping_review.measure, so numbers match Fig 6A /
mapping_sensitivity.csv ("full").

Inputs: domain_review_<name>.xlsx (sheet "review"; cdi_choice, things27_choice). FIXES: agreed corrections of obvious
slips (applied on top of an RA's file, listed in the output).
"none of these": CDI -> "other" (one pooled domain, as in the current analysis); THINGS-27 -> "other:<category>" (its
own singleton, as in the current analysis). THINGS-27 domains with < MIN_CORE (5) core categories also become singletons
(build_things27_domains.py's rule for domain_analysis).
Outputs: results/domain_review/{changes,fig6a_measure,fig6a_differences}.csv
  /data/j7yang/anaconda3/bin/python domain_review_sens.py [names ...]     (default: every domain_review_*.xlsx)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1] / "analysis" / "qwen-open-vocab"
sys.path.insert(0, str(Q))
import mapping_review as mr  # noqa: E402

CDI_KEY = {"animals": "animals", "vehicles": "vehicles", "toys": "toys", "food & drink": "food_drink",
           "clothing": "clothing", "body parts": "body_parts", "small household items": "household",
           "furniture & rooms": "furniture_rooms", "outside things & places": "outside", "people": "people",
           "none of these": "other"}
# obvious slips, confirmed or to confirm with the RA: (name, category, scheme) -> value
FIXES = {("Mira", "coat", "things27"): "clothing"}
OUT = Q / "results" / "domain_review"
MIN_CORE = 5


def ra(name, core):
    M = pd.read_excel(HERE / f"domain_review_{name}.xlsx", "review").set_index("category")
    cdi = M.cdi_choice.str.strip().map(CDI_KEY)
    t27 = M.things27_choice.str.strip()
    t27 = pd.Series([f"other:{c}" if v == "none of these" else v for c, v in t27.items()], index=t27.index)
    for (n, c, s), v in FIXES.items():
        if n == name:
            (cdi if s == "cdi" else t27)[c] = CDI_KEY.get(v, v)
    assert cdi.notna().all(), cdi[cdi.isna()]
    size = t27[t27.index.isin(core)].value_counts()
    t27 = pd.Series([v if v.startswith("other:") or size.get(v, 0) >= MIN_CORE else f"other:{c}" for c, v in t27.items()],
                    index=t27.index)
    return {"cdi": cdi.to_dict(), "things27": t27.to_dict()}


def main():
    names = sys.argv[1:] or sorted(p.stem.split("_", 2)[2] for p in HERE.glob("domain_review_*.xlsx")
                                   if p.stem not in ("domain_review_template",))
    names = [n for n in names if n]
    OUT.mkdir(parents=True, exist_ok=True)
    cur = {s: pd.read_csv(Q / "out" / "private" / f"open_renamed{t}" / "categories.csv", index_col=0).domain.to_dict()
           for s, t in (("cdi", ""), ("things27", "_things27"))}
    z = np.load(Q / "out" / "crossdataset_renamed" / "tables_dinov3.npz", allow_pickle=True)
    T = {k: pd.DataFrame(z[f"{k}__means"], index=list(z[f"{k}__categories"])) for k in mr.DSETS}
    CORE = mr.core()
    rows, difs, ch = [], [], []
    for scheme in ("cdi", "things27"):
        r, d = mr.measure(T, CORE, cur[scheme], f"{scheme}:current"); rows.append(r); difs.append(d)
        for n in names:
            dom = ra(n, CORE)[scheme]
            for c in CORE:
                a, b = cur[scheme].get(c, "other"), dom[c]
                same = a == b or (a.startswith("other") and b.startswith("other"))
                if not same:
                    ch.append(dict(rater=n, scheme=scheme, category=c, current=a, ra=b))
            r, d = mr.measure(T, CORE, dom, f"{scheme}:{n}"); rows.append(r); difs.append(d)
    R, D, C = pd.concat(rows), pd.concat(difs), pd.DataFrame(ch)
    R.to_csv(OUT / "fig6a_measure.csv", index=False); D.to_csv(OUT / "fig6a_differences.csv", index=False)
    C.to_csv(OUT / "changes.csv", index=False)
    print("fixes applied:", {k: v for k, v in FIXES.items() if k[0] in names})
    print("changed categories:", C.groupby(["rater", "scheme"]).size().to_dict())
    print(R.pivot(index="dataset", columns="variant", values="delta_sd").loc[mr.DSETS].round(3).to_string())
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
