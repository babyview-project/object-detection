"""Overview figure of the Depth Pro 2 results for a group meeting: BabyView vs VEDB object distance, focal-length
sensitivity, same-category distances, near space, box-size decomposition, truncation, occlusion, image clutter and age.

Aggregates only (no frames or crops). Inputs: results/depth/*.csv (depth_analysis.py --frames all, depth_scene.py) and
the private frame table out/private/depth/scene_frames_dp2.csv.gz (frame-level numbers, no images).

  /data/j7yang/anaconda3/envs/vislearnlabpy/bin/python depth_group_figures.py
Output: results/depth/figures/depth_overview.{png,pdf} and one PNG per panel (panel_*.png) for slides.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import statsmodels.formula.api as smf

import fig_style as FS

HERE = Path(__file__).resolve().parent
R = HERE / "results" / "depth"
OUT = R / "figures"
FRAMES = HERE / "out" / "private" / "depth" / "scene_frames_dp2.csv.gz"
BV, VE = FS.DS_COLOR["bv"], FS.DS_COLOR["vedb"]


def ci_err(est, lo, hi):
    return np.array([[est - lo], [hi - est]])


def panel_distance(ax):
    m = pd.read_csv(R / "depth_main_dp2_all.csv").iloc[0]
    for x, (v, se, c, lab) in enumerate([(m.bv, m.bv_se, BV, "BabyView"), (m.vedb, m.vedb_se, VE, "VEDB")]):
        ax.errorbar(x, v, yerr=se, fmt="o", color=c, ms=9, capsize=4, lw=2)
        ax.text(x + 0.12, v, f"{v:.2f} m", va="center", fontsize=9, color=FS.INK)
    ax.set_xticks([0, 1], ["BabyView\n(35 children)", "VEDB\n(702 sessions)"])
    ax.set_xlim(-0.5, 1.6); ax.set_ylim(0, 2.1)
    ax.set_ylabel("object distance (m)")
    ax.set_title(f"Children's objects are nearer\nratio {m.ratio:.2f} [{m.lo:.2f}, {m.hi:.2f}]", fontsize=10)


def panel_focal(ax):
    m = pd.read_csv(R / "depth_main_dp2_all.csv").iloc[:3]
    labs = ["camera spec\n(BV 430 px, equidistant)", "BV pinhole\n(366 px)", "depth model's own\nfocal estimate"]
    for y, (_, r) in enumerate(m.iterrows()):
        ax.errorbar(r.ratio, y, xerr=ci_err(r.ratio, r.lo, r.hi), fmt="o", color=BV, ms=8, capsize=4, lw=2)
        ax.text(r.hi + 0.02, y, f"{r.ratio:.2f}", va="center", fontsize=9)
    ax.axvline(1, color=FS.BASELINE, ls="--", lw=1)
    ax.set_yticks(range(3), labs); ax.invert_yaxis()
    ax.set_xlim(0.5, 1.25); ax.set_xlabel("distance ratio, BabyView / VEDB")
    ax.set_title("…under the cameras' specified\nfields of view only", fontsize=10)


def panel_same_category(ax):
    c = pd.read_csv(R / "depth_by_category_dp2_all.csv")
    c = c[c.main & (c.n_bv >= 20) & (c.n_vedb >= 20)]
    nearer = (c.bv < c.vedb).mean()
    ax.scatter(c.vedb, c.bv, s=14, color=BV, alpha=.7, edgecolor="white", lw=.4)
    lim = [0.3, 6]
    ax.plot(lim, lim, color=FS.BASELINE, ls="--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ticks = [0.5, 1, 2, 4]
    ax.set_xticks(ticks, [str(t) for t in ticks]); ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("VEDB median distance (m)"); ax.set_ylabel("BabyView median distance (m)")
    for _, r in c.assign(d=np.log(c.bv / c.vedb)).nsmallest(3, "d").iterrows():
        ax.annotate(r["cat"], (r.vedb, r.bv), fontsize=7, color=FS.MUTED, xytext=(3, -8), textcoords="offset points")
    sc = pd.read_csv(R / "depth_same_category_real_dp2_all.csv").iloc[0]
    ax.set_title(f"Same category: nearer for children in {nearer:.0%} of {len(c)}\n(all formats, all frames; real objects only: "
                 f"{sc.main_bv_nearer:.0%} of {sc.main_set_categories:.0f})", fontsize=10)


def panel_nearest(ax, f):
    xs = np.logspace(np.log10(0.1), np.log10(10), 200)
    for ds, col, lab in [("bv", BV, "BabyView"), ("vedb", VE, "VEDB")]:
        d = f[(f.dataset == ds) & f.indoor & np.isfinite(f.nearest)]
        # equal weight per child / session: average the per-unit CDFs
        cdfs = np.array([[(g.nearest.values <= x).mean() for x in xs] for _, g in d.groupby("unit") if len(g) >= 20])
        ax.plot(xs, cdfs.mean(0), color=col, lw=2, label=lab)
    ax.axvline(0.5, color=FS.BASELINE, ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10], ["0.1", "0.25", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("distance of the nearest object (m)"); ax.set_ylabel("share of frames")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ns = pd.read_csv(R / "scene_near_space.csv").set_index("measure")
    a5 = ns.loc["any_near05"]
    ax.set_title(f"Nearest object, indoor frames (all objects)\n{a5.bv:.0%} vs {a5.vedb:.0%} of frames have an object < 0.5 m", fontsize=10)


def panel_decomposition(ax):
    d = pd.read_csv(R / "scene_size_decomposition.csv")
    d = d[d.weighting == "unit means"]
    terms = [("log_area", "box area\n(share of frame)"), ("log_size", "physical size"), ("neg2_log_d", "distance\n(1/d²)"),
             ("camera", "camera\n(focal², frame)")]
    sets = [("all real main-set objects, indoor", "camera spec", BV, -0.15),
            ("all real main-set objects, indoor; model's own focal", "model's own focal", FS.MUTED, 0.15)]
    for obj, lab, col, off in sets:
        s = d[d.objects == obj].set_index("term")
        for y, (t, _) in enumerate(terms):
            r = s.loc[t]
            ax.errorbar(np.exp(r["diff"]), y + off, xerr=ci_err(np.exp(r["diff"]), np.exp(r.lo), np.exp(r.hi)),
                        fmt="o", color=col, ms=7, capsize=3, lw=1.8, label=lab if y == 0 else None)
    ax.axvline(1, color=FS.BASELINE, ls="--", lw=1)
    ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlim(0.6, 2.3); ax.set_xticks([0.7, 1, 1.5, 2], ["0.7", "1", "1.5", "2"])
    ax.set_yticks(range(4), [t[1] for t in terms]); ax.invert_yaxis()
    ax.set_xlabel("factor, BabyView / VEDB (area = size × distance × camera)")
    ax.legend(frameon=False, fontsize=8, loc="center left", title="assumed focal length", title_fontsize=8)
    ax.set_title("Boxes are 1.5× larger, not because objects are bigger:\ndistance (spec focal) or camera (model's focal)", fontsize=10)


def panel_truncation(ax):
    t = pd.read_csv(R / "scene_truncation_by_depth.csv")
    order = ["<0.5", "0.5-1", "1-2", "2-4", ">4 m"]
    for ds, col, lab in [("bv", BV, "BabyView"), ("vedb", VE, "VEDB")]:
        s = t[t.dataset == ds].set_index("dbin").loc[order]
        ax.plot(range(5), s.truncated_share, "o-", color=col, lw=2, ms=7, label=lab)
    ax.set_xticks(range(5), ["< 0.5", "0.5–1", "1–2", "2–4", "> 4"]); ax.set_xlabel("object distance (m)")
    ax.set_ylabel("share cut off by the frame edge"); ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, fontsize=9)
    w = pd.read_csv(R / "scene_truncation_depth_within_category.csv") if (R / "scene_truncation_depth_within_category.csv").exists() else None
    ax.set_title("Near objects are cut off\n(truncated objects: half as far, within category)", fontsize=10)


def panel_occlusion(ax):
    o = pd.read_csv(R / "scene_occlusion.csv")
    o = o[o.objects == "real main-set objects"].reset_index(drop=True)
    labs = ["10–90% overlap,\nnearer by > 15%", "25–90% overlap,\nnearer by > 30%"]
    for i, r in o.iterrows():
        for off, v, se, col, lab in [(-0.12, r.bv, r.bv_se, BV, "BabyView"), (0.12, r.vedb, r.vedb_se, VE, "VEDB")]:
            ax.errorbar(i + off, v, yerr=se, fmt="o", color=col, ms=8, capsize=3, lw=2, label=lab if i == 0 else None)
            ax.text(i + off + 0.06, v, f"{v:.0%}", fontsize=8, va="center")
    ax.set_xticks(range(len(o)), labs[:len(o)]); ax.set_xlim(-0.5, len(o) - 0.3)
    ax.set_ylim(0, 0.5); ax.set_ylabel("share partly hidden by a nearer object")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("More partial occlusion in children's views\n(real objects, 150 categories)", fontsize=10)


def panel_clutter(ax):
    c = pd.read_csv(R / "scene_clutter_vs_depth.csv")
    c = c[c.frames == "all frames"]
    specs = [("as measured", "none", "as measured"), ("as measured", "scene depth", "+ scene depth"),
             ("VEDB degraded to BabyView blur", "none", "blur matched"),
             ("VEDB degraded to BabyView blur", "scene depth", "blur matched\n+ scene depth")]
    meas = [("edge_density", "edge density"), ("n_segments", "segments"), ("fc", "Feature Congestion"),
            ("fc_contrast", "FC contrast")]
    shades = ["#0b2f5c", "#1F5CA8", "#6F9BD1", "#A9C4E8"]
    for j, (m, mlab) in enumerate(meas):
        for k, (v, ctl, slab) in enumerate(specs):
            r = c[(c.version == v) & (c.measure == m) & (c.control == ctl)].iloc[0]
            y = j + (k - 1.5) * 0.18
            ax.errorbar(r.bv_vs_vedb_pct, y, xerr=ci_err(r.bv_vs_vedb_pct, r.lo, r.hi), fmt="o", ms=6, capsize=2,
                        color=shades[k], lw=1.6, label=slab if j == 0 else None)
    ax.axvline(0, color=FS.BASELINE, ls="--", lw=1)
    ax.set_yticks(range(4), [m[1] for m in meas]); ax.invert_yaxis()
    ax.set_xlabel("BabyView vs VEDB (%), frame-level mixed model")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("Object-rich, not more cluttered: image clutter\ndifference vanishes with blur + depth matched", fontsize=10)


def panel_age(ax, f):
    b = f[(f.dataset == "bv") & f.indoor & np.isfinite(f.scene_d) & (f.scene_d > 0)].copy()
    b["month"] = np.floor(b.age_months)
    cm = b.groupby(["unit", "month"]).agg(scene_d=("scene_d", "median"), n=("scene_d", "size")).reset_index()
    cm = cm[cm.n >= 20]
    ax.scatter(cm.month, cm.scene_d, s=10, color=BV, alpha=.35, edgecolor="none")
    fit = smf.mixedlm("np.log(scene_d) ~ month", cm, groups=cm.unit).fit()
    xs = np.linspace(cm.month.min(), cm.month.max(), 50)
    ax.plot(xs, np.exp(fit.params["Intercept"] + fit.params["month"] * xs), color=BV, lw=2.5, label="BabyView (within-child fit)")
    v = f[(f.dataset == "vedb") & f.indoor & np.isfinite(f.scene_d) & (f.scene_d > 0)]
    vm = v.groupby("unit").scene_d.median().mean()
    ax.axhline(vm, color=VE, ls="--", lw=2, label=f"VEDB mean ({vm:.1f} m)")
    ax.set_yscale("log"); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(0.4, 3); ax.set_yticks([0.5, 1, 2], ["0.5", "1", "2"])
    ax.set_xlabel("age (months)"); ax.set_ylabel("median scene depth (m)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    pct = (np.exp(fit.params["month"] * 12) - 1) * 100
    ax.set_title(f"Children's scenes deepen with age\n(+{pct:.0f}% per year; each dot a child-month)", fontsize=10)


def main():
    FS.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(FRAMES, usecols=["dataset", "unit", "nearest", "scene_d", "indoor", "age_months"])
    panels = [("distance", panel_distance), ("focal", panel_focal), ("same_category", panel_same_category),
              ("nearest", lambda a: panel_nearest(a, f)), ("decomposition", panel_decomposition),
              ("truncation", panel_truncation), ("occlusion", panel_occlusion), ("clutter", panel_clutter),
              ("age", lambda a: panel_age(a, f))]
    fig, axes = plt.subplots(3, 3, figsize=(17, 15))
    for ax, (name, fn), letter in zip(axes.flat, panels, "ABCDEFGHI"):
        fn(ax)
        ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", ha="right", va="bottom")
    fig.suptitle("Depth Pro 2 on every 0.2 Hz frame: BabyView (children) vs VEDB (adults); real objects in the 150 "
                 "categories, indoor frames unless noted; ±1 SE or 95% CI", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT / "depth_overview.png", dpi=200); fig.savefig(OUT / "depth_overview.pdf")
    plt.close(fig)
    for name, fn in panels:
        fig, ax = plt.subplots(figsize=(6, 4.8)); fn(ax); fig.tight_layout()
        fig.savefig(OUT / f"panel_{name}.png", dpi=200); plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
