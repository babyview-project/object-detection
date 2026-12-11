#!/usr/bin/env python3
"""Supplemental figure: crowd-rated precision of every rated core category (2026-11-22).

One row per category (181 analyzed; one category withdrawn): precision = mean over the category's 30 crops of the share of raters
who judged the crop valid (2-2 tie = .5), with a 95% bootstrap CI over crops (annotation/crowd_core182/analyze_crowd.py,
keep_tiers.csv). Filled: kept in the main set (precision > .50, the preregistered rule); open circles: below .50; open squares:
passed but excluded as outdoor categories (a CDI domain of two). Dashed line =
the .50 rule; dotted = the stricter .70 robustness rule. Categories ordered from highest to lowest precision, top to bottom, left panel first.
Writes figures/manuscript/figS_crowd_precision.{png,pdf} and the plotted table (FS.dump).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_style as FS

HERE = Path(__file__).resolve().parent
K = pd.read_csv(HERE.parents[1] / "annotation" / "crowd_core182" / "out" / "private" / "crowd" / "keep_tiers.csv")
MAIN = {l.strip() for l in open(HERE.parents[1] / "data" / "included_categories_qwen_core.txt") if l.strip()}
import os  # noqa: E402
_T = "_things27" if os.environ.get("QOV_DOMAINS", "cdi") == "things27" else ""   # point colors: the manuscript's domains
DOM = pd.read_csv(HERE / "out" / "private" / f"open_renamed{_T}" / "categories.csv", index_col=0).domain.to_dict()
DOM = {c: ("other" if str(d).startswith("other") else d) for c, d in DOM.items()}


def main():
    FS.apply(base=7.5)                        # drawn at print size: 7.0 in wide, three columns
    t = K.sort_values("precision", ascending=False).reset_index(drop=True)
    t["kept"] = t.category.isin(MAIN); t["domain"] = t.category.map(DOM)
    t["status"] = np.where(t.kept, "kept", np.where(t.precision > .5, "passed, excluded (outdoor)", "below .50"))
    FS.dump("figS_crowd_precision", t[["category", "domain", "precision", "ci_lo", "ci_hi", "kept", "status", "precision_ds", "keep_strict"]])
    third = -(-len(t) // 3); parts = [t.iloc[k * third:(k + 1) * third] for k in range(3)]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 9.0), sharex=True)
    for ax, p in zip(axs, parts):
        y = np.arange(len(p))
        for yi, r in zip(y, p.itertuples()):
            col = FS.DOMAIN_COLOR.get(r.domain, "#888888")
            ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=col, lw=0.9)
            ax.scatter(r.precision, yi, s=11, color=col if r.kept else "white", edgecolor=col, lw=0.9, zorder=3,
                       marker="o" if r.status != "passed, excluded (outdoor)" else "s")
        ax.axvline(.5, color="0.35", lw=0.8, ls="--"); ax.axvline(.7, color="0.6", lw=0.8, ls=":")
        ax.set_yticks(y, p.category, fontsize=6.5); ax.set_ylim(len(p), -1); ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1], ["0", ".5", "1"])
        ax.tick_params(axis="y", length=0); ax.set_xlabel("crowd precision\n(95% CI over crops)", fontsize=7.5)
    fig.suptitle(f"{len(t)} rated categories:  filled = kept ({t.kept.sum()});  open circle = below .50 "
                 f"({(t.status == 'below .50').sum()});  open square = passed but outdoor ({(t.status != 'kept').sum() - (t.status == 'below .50').sum()})",
                 x=0.01, ha="left", fontsize=7.5, fontweight="normal")
    fig.tight_layout()
    out = HERE / "figures" / f"manuscript{_T}"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figS_crowd_precision.{ext}", dpi=300)
    print("wrote figS_crowd_precision;", t.kept.sum(), "kept")


if __name__ == "__main__":
    main()
