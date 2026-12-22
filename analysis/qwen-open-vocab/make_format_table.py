#!/usr/bin/env python3
"""Supplemental table: visual format of every main-set category in BabyView, VEDB and THINGS (2026-12-19; Reviewer 3).

Source: out/crossdataset_renamed/format_by_category.csv (build_format_tables.py): BabyView and VEDB from Qwen's format
label on every box (photo + drawing = picture); THINGS from the format probe (format_classifier.py) on every image of the
mapped concepts. Rows: the 150 main-set categories, grouped by THINGS-27 domain.

  QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 python make_format_table.py
Outputs: results/main_set_things27/format_by_category_main.csv, results/main_set_things27/format_table_revision.tex
"""
import os
from pathlib import Path

os.environ.setdefault("QOV_LABELS", "renamed"); os.environ.setdefault("QOV_CATS", "core")
os.environ.setdefault("QOV_DOMAINS", "things27")
import pandas as pd  # noqa: E402

import make_manuscript_figures as M  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "main_set_things27"
MAIN = list(M.Q.CORE)


def pct(x):
    return f"{100 * x:.0f}" if pd.notna(x) else "--"


def main():
    t = pd.read_csv(HERE / "out" / "crossdataset_renamed" / "format_by_category.csv", index_col=[0, 1])
    rows = []
    for c in MAIN:
        r = dict(category=c, domain=str(M.DOM.get(c, "other")))
        for ds in ("bv", "vedb", "things"):
            s = t.loc[(ds, c)] if (ds, c) in t.index else None
            r[f"{ds}_n"] = int(s.n) if s is not None else 0
            for f in ("real", "toy", "picture", "screen"):
                r[f"{ds}_{f}"] = float(s[f]) if s is not None else float("nan")
            r[f"{ds}_depicted"] = 1 - r[f"{ds}_real"]
        rows.append(r)
    d = pd.DataFrame(rows)
    d["dom_sort"] = d.domain.str.replace(r"^other.*", "zzz", regex=True)
    d = d.sort_values(["dom_sort", "category"]).drop(columns="dom_sort")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "format_by_category_main.csv", index=False)
    lines = [r"\begin{revblock}", r"{\footnotesize", r"\begin{longtable}{llrrrrrrrrr}",
             r"\caption{Visual format of each main-set category. BabyView and VEDB: share of detections by Qwen's format "
             r"label; THINGS: share of images by the format classifier (Methods). $n$: detections (BabyView, VEDB) or "
             r"images (THINGS). Percentages are rounded.}\label{tab:format_by_category}\\",
             r"\hline", r" & & \multicolumn{5}{c}{BabyView} & \multicolumn{2}{c}{VEDB} & \multicolumn{2}{c}{THINGS}\\",
             r"Category & Domain & $n$ & Real & Toy & Picture & Screen & $n$ & Depicted & $n$ & Depicted\\", r"\hline",
             r"\endfirsthead", r"\hline",
             r"Category & Domain & $n$ & Real & Toy & Picture & Screen & $n$ & Depicted & $n$ & Depicted\\", r"\hline",
             r"\endhead", r"\hline", r"\endfoot"]
    for _, r in d.iterrows():
        dom = "other" if r.domain.startswith("other") else r.domain.replace("_", " ")
        lines.append(f"{r.category} & {dom} & {r.bv_n:,} & {pct(r.bv_real)} & {pct(r.bv_toy)} & {pct(r.bv_picture)} & "
                     f"{pct(r.bv_screen)} & {r.vedb_n:,} & {pct(r.vedb_depicted) if r.vedb_n else '--'} & "
                     f"{r.things_n:,} & {pct(r.things_depicted) if r.things_n else '--'}\\\\")
    lines += [r"\end{longtable}", r"}", r"\end{revblock}"]
    (OUT / "format_table_revision.tex").write_text("\n".join(lines) + "\n")
    print(len(d), "rows;", (d.vedb_n == 0).sum(), "categories without VEDB detections;", (d.things_n == 0).sum(), "without THINGS")


if __name__ == "__main__":
    main()
