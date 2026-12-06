#!/usr/bin/env python3
"""Domain review: one row per core category (182) for RAs to assign a CDI domain and a THINGS-27 domain by hand.

Outputs (no images, category names only, safe to share):
  domain_review.xlsx          the RA sheet: drop-down lists in the two answer columns, frozen header, a "domains" tab
  domain_review_template.csv  the same rows as plain CSV
  INSTRUCTIONS.md             (hand-written, not generated)

Columns, RA-facing first:
  category, meaning (WordNet sense the category was matched with), things_concepts (THINGS concepts mapped to it),
  on_cdi_as (the CDI's own semantic category if the word is on the CDI Words & Sentences list), babyview_boxes,
  cdi_suggested / things27_suggested (the current automatic or provisional assignment),
  cdi_choice / things27_choice (RA answer), unsure, notes;
  then for us: domain keys and how the suggestion was made.

  /data/j7yang/anaconda3/bin/python make_domain_review.py
"""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
Q = REPO / "analysis" / "qwen-open-vocab"
sys.path.insert(0, str(REPO / "annotation" / "qwen_pilot"))
import qwen_data as qd  # noqa: E402

CDI = {"animals": "animals", "vehicles": "vehicles", "toys": "toys", "food_drink": "food & drink",
       "clothing": "clothing", "body_parts": "body parts", "household": "small household items",
       "furniture_rooms": "furniture & rooms", "outside": "outside things & places", "people": "people",
       "other": "none of these"}
# THINGS high-level categories (Hebart et al., 2019) after folding nested labels into their parent
# (bird -> animal; fruit, vegetable, dessert -> food; clothing accessory -> clothing;
#  kitchen appliance -> electronic device; kitchen tool -> tool), as in build_things27_domains.py
THINGS27 = ["animal", "insect", "plant", "body part", "food", "drink", "clothing", "vehicle", "part of car", "furniture",
            "home decor", "container", "electronic device", "office supply", "tool", "toy", "musical instrument",
            "sports equipment", "medical equipment", "weapon", "none of these"]


def main():
    core = [l.strip() for l in open(REPO / "data" / "included_categories_qwen_core182.txt") if l.strip()]
    cats = pd.read_csv(Q / "out" / "private" / "open_renamed" / "categories.csv", index_col=0)
    t27 = pd.read_csv(REPO / "data" / "category_domains_things27.csv").set_index("category")
    sense = pd.read_csv(Q / "mapping" / "sense_choices.csv").set_index("category")
    mt = pd.read_csv(Q / "mapping" / "map_things.csv")
    mt = mt.sort_values("hypernym_distance").groupby("category").name.agg(lambda s: ", ".join(dict.fromkeys(s))[:120])
    w = pd.read_csv(REPO / "data" / "cdi_words.csv")
    w = w[w.lexical_category == "nouns"] if "lexical_category" in w else w
    on_cdi = {}
    for _, r in w.iterrows():
        for k in {str(r.uni_lemma), str(r.english_gloss), str(r.item_definition).split(" (")[0]}:
            on_cdi.setdefault(k.strip().lower(), []).append(CDI.get(r.category, r.category))
    h = qd.hierarchy()

    def meaning(c):
        if c in sense.index and pd.notna(sense.loc[c, "definition"]):
            return sense.loc[c, "definition"]
        from nltk.corpus import wordnet as wn
        s = wn.synsets(c.replace(" ", "_"), "n")
        return s[0].definition() if s else ""

    rows = []
    for c in sorted(core):
        cd = cats.loc[c, "domain"]
        how = "hand override" if c in qd.DOMAIN_OVERRIDES else (
            "Qwen judgment" if c in h.index and pd.notna(h.loc[c, "domain"]) else "fallback rule")
        t = t27.loc[c, "domain_things27"] if c in t27.index else None
        rows.append(dict(category=c, meaning=meaning(c), things_concepts=mt.get(c, ""), on_cdi_as=" / ".join(dict.fromkeys(on_cdi.get(c, []))),
                         babyview_boxes=int(cats.loc[c, "boxes"]),
                         cdi_suggested=CDI.get(cd, cd), cdi_choice="",
                         things27_suggested=t if isinstance(t, str) else "none of these", things27_choice="",
                         unsure="", notes="",
                         cdi_key_suggested=cd, cdi_how=how,
                         things27_how=t27.loc[c, "source"] if c in t27.index else ""))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "domain_review_template.csv", index=False)

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook(); ws = wb.active; ws.title = "review"
    ws.append(list(df.columns))
    for r in df.itertuples(index=False):
        ws.append(list(r))
    dom = wb.create_sheet("domains")
    dom.append(["CDI domain", "THINGS-27 domain"])
    cdi_opts, t_opts = list(CDI.values()), THINGS27
    for i in range(max(len(cdi_opts), len(t_opts))):
        dom.append([cdi_opts[i] if i < len(cdi_opts) else None, t_opts[i] if i < len(t_opts) else None])
    n = len(df) + 1
    col = {k: chr(65 + i) for i, k in enumerate(df.columns)}
    for key, ref in (("cdi_choice", f"domains!$A$2:$A${len(cdi_opts) + 1}"),
                     ("things27_choice", f"domains!$B$2:$B${len(t_opts) + 1}")):
        dv = DataValidation(type="list", formula1=ref, allow_blank=True, showErrorMessage=True,
                            error="Pick a domain from the list (or 'none of these')")
        ws.add_data_validation(dv); dv.add(f"{col[key]}2:{col[key]}{n}")
    dv = DataValidation(type="list", formula1='"yes"', allow_blank=True); ws.add_data_validation(dv)
    dv.add(f"{col['unsure']}2:{col['unsure']}{n}")
    answer = PatternFill("solid", fgColor="FFF4CC"); meta = Font(color="999999")
    widths = dict(category=18, meaning=60, things_concepts=30, on_cdi_as=20, babyview_boxes=10, cdi_suggested=22,
                  cdi_choice=24, things27_suggested=20, things27_choice=22, unsure=8, notes=30)
    for k, c in col.items():
        ws.column_dimensions[c].width = widths.get(k, 16)
        for cell in ws[c][1:]:
            if k in ("cdi_choice", "things27_choice", "unsure", "notes"):
                cell.fill = answer
            if k in ("cdi_key_suggested", "cdi_how", "things27_how"):
                cell.font = meta
            if k == "meaning":
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "C2"
    wb.save(HERE / "domain_review.xlsx")
    print(f"{len(df)} categories -> domain_review.xlsx, domain_review_template.csv")
    print("suggested CDI:", df.cdi_suggested.value_counts().to_dict())
    print("suggested THINGS-27:", df.things27_suggested.value_counts().to_dict())
    print("on the CDI list:", (df.on_cdi_as != "").sum(), "| CDI suggestion differs from the CDI's own category:",
          ((df.on_cdi_as != "") & (df.on_cdi_as != df.cdi_suggested)).sum())


if __name__ == "__main__":
    main()
