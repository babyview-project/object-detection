#!/usr/bin/env python3
"""Decision sheet for the final domains: every category where the two RAs (Mira, Emma) disagree, plus the changes both
agree on (pre-filled), for CDI and THINGS-27. The researcher fills `final` (drop-down, RA vocabulary).
Output: domain_decisions.xlsx (sheet "decide"; sheet "domains" = allowed values). Shared as CSV: domain_decisions.csv
(+ domain_decisions_allowed.csv); the CSV is the one to fill.
  /data/j7yang/anaconda3/bin/python make_domain_decisions.py
"""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1] / "analysis" / "qwen-open-vocab"
from domain_review_sens import CDI_KEY, FIXES  # noqa: E402

INV = {v: k for k, v in CDI_KEY.items()}
RAS = ["Mira", "Emma"]
# THINGS-27 domains with < 5 core categories under every labelling: their categories are singletons ("other:<cat>")
# in clustering, so a choice among these (or "none of these") changes the label only, not the analysis
SMALL = {"toy", "sports equipment", "musical instrument", "weapon", "plant", "part of car", "none of these"}


def current(scheme):
    t = "" if scheme == "cdi" else "_things27"
    d = pd.read_csv(Q / "out" / "private" / f"open_renamed{t}" / "categories.csv", index_col=0).domain
    if scheme == "cdi":
        return d.map(lambda v: INV.get(v, v))
    return d.map(lambda v: "none of these" if str(v).startswith("other") else v)


def main():
    R = {n: pd.read_excel(HERE / f"domain_review_{n}.xlsx", "review").set_index("category") for n in RAS}
    base = R["Mira"]
    doms = pd.read_excel(HERE / "domain_review_Emma.xlsx", "domains")
    rows = []
    for scheme, col in (("cdi", "cdi_choice"), ("things27", "things27_choice")):
        cur = current(scheme)
        ch = {n: R[n][col].str.strip().copy() for n in RAS}
        for (n, c, s), v in FIXES.items():
            if s == scheme:
                ch[n][c] = INV.get(v, v) if scheme == "cdi" else v
        for c in base.index:
            m, e, k = ch["Mira"][c], ch["Emma"][c], cur.get(c, "none of these")
            if c == "bathtub":
                continue                                    # dropped from the analysis (incident)
            if m != e:
                kind, final = "RAs disagree", ""
            elif m != k:
                kind, final = "both RAs change it", m
            else:
                continue
            opts = {m, e, k}
            label_only = scheme == "things27" and opts <= SMALL
            fix = " (slip 'vehicle' fixed)" if (("Mira", c, scheme) in FIXES) else ""
            rows.append(dict(scheme="CDI" if scheme == "cdi" else "THINGS-27", category=c, kind=kind, affects_analysis="no (label only)" if label_only else "yes",
                             meaning=base.meaning[c], babyview_boxes=int(base.babyview_boxes[c]), current=k,
                             Mira=m + fix, Emma=e, Mira_note=R["Mira"].notes.get(c), Emma_note=R["Emma"].notes.get(c),
                             final=final))
    D = pd.DataFrame(rows).sort_values(["scheme", "kind", "category"], ascending=[True, False, True]).sort_values(["scheme", "affects_analysis", "kind"], ascending=[True, False, True], kind="stable")
    out = HERE / "domain_decisions.xlsx"
    with pd.ExcelWriter(out) as w:
        D.to_excel(w, sheet_name="decide", index=False); doms.to_excel(w, sheet_name="domains", index=False)
    wb = load_workbook(out); ws = wb["decide"]
    widths = dict(A=11, B=16, C=18, D=15, E=50, F=10, G=22, H=24, I=22, J=22, K=40, L=24)
    for col, wd in widths.items():
        ws.column_dimensions[col].width = wd
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "C2"
    n = ws.max_row
    dv_c = DataValidation(type="list", formula1=f"domains!$A$2:$A${doms['CDI domain'].notna().sum() + 1}", allow_blank=True)
    dv_t = DataValidation(type="list", formula1=f"domains!$B$2:$B${doms['THINGS-27 domain'].notna().sum() + 1}", allow_blank=True)
    ws.add_data_validation(dv_c); ws.add_data_validation(dv_t)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for r in range(2, n + 1):
        (dv_c if ws[f"A{r}"].value == "CDI" else dv_t).add(f"L{r}")
        ws[f"L{r}"].fill = yellow
        for col in "EK":
            ws[f"{col}{r}"].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(out)
    print(out, D.groupby(["scheme", "kind", "affects_analysis"]).size().to_dict())


if __name__ == "__main__":
    main()
