#!/usr/bin/env python3
"""Aggregate tables for numbers printed in the Methods, the dataset table and SI 1.1 that had no saved table (2026-12-02).

Recomputes each number from the data it comes from and writes small aggregate tables, so the text_numbers.py spec rows
(results/numbers/text_numbers_spec/methods.csv, part1.csv: si1_1.domain.n_changed) can point at them. Aggregates only:
no frame paths, no box rows, no rater ids, no child ids (children are numbered by youngest age).

Outputs (results/data/):
  data_text_checks.csv            name, value, n, source, note: one row per number (the spec rows read `value`)
  external_dataset_sizes.csv      dataset, images, categories, source (THINGS, LVIS v1 train+val, ImageNet-1k train+val,
                                  VEDB sessions)
  bv_age_range_by_child.csv       child (anonymous, 1 = youngest first frame), frames, age_min, age_max (months at
                                  recording over the analyzed frames, out/private/bv_vedb_renamed/frames.csv.gz)
  bodypart_boxes.csv              dataset, boxes, bodypart_boxes, share (body-part rule of build_frame_stats.py)
  toy_format_boxes.csv            scope (all labels / Tier 1 (828) / main set (150)), toy-format BabyView boxes
  crowd_raters_per_group.csv      bucket, part, complete, active, excluded (raters per crowd group; counts only)
  format_share_heldout_bv.csv     format, qwen_share, probe_share, diff_pp (held-out BabyView, probe classifier)
  things_toy_concepts_main.csv    THINGS toy concept -> main-set category, for the toy concepts that map onto the main set
  domain_changes_things27_main.csv  category, domain_before, domain_after: main-set categories whose THINGS-27 domain
                                  changed in the RA review (before = data/category_domains_things27.csv at commit eb7242a,
                                  the last version before the review; after = the current file)

Conventions: BabyView ages are printed as completed months (floor of the youngest and oldest age over the analyzed frames;
the youngest frame is at 5.7 months and the oldest at 36.6, so rounding would print 6--37). The Qwen pilot cost is
1 - (objects per non-looping frame at temperature 1 / at temperature 0) (annotation/qwen_pilot/results/
temperature_compare.csv, column objects_per_frame_clean). Held-out format shares of the probe = predicted count
(recall x support / precision) over the total.

  QOV_LABELS=renamed /data/j7yang/anaconda3/bin/python data_text_checks.py      # CPU, ~10 min (box indexes, LVIS json)
"""
import glob
import json
import os
import re
import subprocess
from io import StringIO
from pathlib import Path

os.environ.setdefault("QOV_LABELS", "renamed")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "results" / "data"
PRIV = HERE / "out" / "private"
MAIN = [l.strip() for l in open(REPO / "data" / "included_categories_qwen_core.txt") if l.strip()]
TIER1 = {l.strip() for l in open(REPO / "data" / "included_categories_qwen_open_tier1.txt") if l.strip()}
THINGS = Path("/data2/dataset/babyview/related_data/things")
LVIS = Path("/data2/j7yang/lvis/annotations")
IMAGENET_NPZ = REPO / "analysis" / "comparison-datasets" / "outputs" / "mapping" / "imagenet_class_embeddings_dinov3.npz"
VEDB_ALL = Path("/data2/dataset/babyview/related_data/vedb_1612/qwen3.8-27b_setupB_t1_pixbv")
CROWD = REPO / "annotation" / "crowd_core182"
REVIEW = REPO / "annotation" / "domain_review"
PRE_REVIEW_COMMIT = "eb7242a"            # data/category_domains_things27.csv before the domain review (2026-11-23)

rows = []


def add(name, value, n=None, source="", note=""):
    rows.append({"name": name, "value": value, "n": n, "source": source, "note": note})
    print(f"{name:32s} {value}", flush=True)


def write(df, name):
    """Only this script's own tables (WRITTEN_BY_ME) are (re)written; any other existing table is never touched."""
    assert name in WRITTEN_BY_ME, name
    df.to_csv(OUT / name, index=False)


WRITTEN_BY_ME = {"data_text_checks.csv", "external_dataset_sizes.csv", "bv_age_range_by_child.csv", "bodypart_boxes.csv",
                 "toy_format_boxes.csv", "crowd_raters_per_group.csv", "format_share_heldout_bv.csv",
                 "things_toy_concepts_main.csv", "domain_changes_things27_main.csv"}


def ages():
    f = pd.read_csv(PRIV / "bv_vedb_renamed" / "frames.csv.gz", usecols=["dataset", "unit", "age_months"],
                    dtype={"unit": str})
    b = f[f.dataset == "bv"]
    g = b.groupby("unit").age_months.agg(frames="size", age_min="min", age_max="max").sort_values("age_min")
    g = g.reset_index(drop=True); g.insert(0, "child", np.arange(1, len(g) + 1))
    write(g.round({"age_min": 2, "age_max": 2}), "bv_age_range_by_child.csv")
    src = "analysis/qwen-open-vocab/out/private/bv_vedb_renamed/frames.csv.gz"
    add("bv_children", len(g), len(b), src, "BabyView children with analyzed frames")
    add("bv_age_min", b.age_months.min(), len(b), src, "youngest age at recording over analyzed frames (months)")
    add("bv_age_max", b.age_months.max(), len(b), src, "oldest age at recording over analyzed frames (months)")
    add("bv_age_min_floor", float(np.floor(b.age_months.min())), len(b), src, "completed months (printed convention)")
    add("bv_age_max_floor", float(np.floor(b.age_months.max())), len(b), src, "completed months (printed convention)")


def external():
    ext = []
    z = np.load(THINGS / "embeddings" / "things_images_dinov3.npz", allow_pickle=True)
    n_img, n_con = len(z["concept"]), len(np.unique(z["concept"]))
    ext.append(("THINGS", n_img, n_con, "related_data/things/embeddings/things_images_dinov3.npz (images, concepts)"))
    imgs, cats = set(), None
    for split in ("train", "val"):
        with open(LVIS / f"lvis_v1_{split}.json") as fh:
            j = json.load(fh)
        imgs |= {im["id"] for im in j["images"]}
        c = {x["id"] for x in j["categories"]}
        cats = c if cats is None else cats | c
        del j
    ext.append(("LVIS v1 (train + val)", len(imgs), len(cats), "/data2/j7yang/lvis/annotations/lvis_v1_{train,val}.json"))
    z = np.load(IMAGENET_NPZ, allow_pickle=True)
    ext.append(("ImageNet-1k (train + val)", int(z["counts"].sum()), len(z["wnids"]),
                "comparison-datasets/outputs/mapping/imagenet_class_embeddings_dinov3.npz (counts)"))
    shards = [p for p in os.listdir(VEDB_ALL / "shards") if re.match(r"session_\d+_worldPrivate", p)]
    adults = [l for l in open(REPO / "analysis" / "vedb-1612" / "vedb_adult_sessions.txt") if l.strip()]
    ext.append(("VEDB volume 1612 (all sessions)", np.nan, len(shards), "qwen3.8-27b_setupB_t1_pixbv/shards (sessions)"))
    ext.append(("VEDB volume 1612 (adult sessions)", np.nan, len(adults), "analysis/vedb-1612/vedb_adult_sessions.txt"))
    e = pd.DataFrame(ext, columns=["dataset", "images", "categories", "source"]).astype({"images": "Int64"})
    write(e, "external_dataset_sizes.csv")
    src = "analysis/qwen-open-vocab/results/data/external_dataset_sizes.csv"
    add("things_images", n_img, None, src); add("things_concepts", n_con, None, src)
    add("lvis_images", len(imgs), None, src); add("lvis_categories", len(cats), None, src)
    add("imagenet_images", int(z["counts"].sum()), None, src); add("imagenet_classes", len(z["wnids"]), None, src)
    add("vedb_sessions_all", len(shards), None, src, "Qwen store shards, one per session"); add("vedb_sessions_adult", len(adults), None, src)


def boxes():
    """Body-part shares (build_frame_stats.py rule) and toy-format BabyView boxes, from the renamed box indexes."""
    import build_bv_vedb_data as B
    from build_frame_stats import BODY
    from build_open_means import basic_of
    import variant as V
    cats = pd.read_csv(PRIV / "open_renamed" / "categories.csv", index_col=0).domain
    body = BODY | set(cats[cats == "body_parts"].index)
    import body_parts as BPS
    excl = body | BPS.people_categories()                      # body parts and people (2026-12-21)
    main = set(MAIN)
    bp, toy = [], []
    for ds in ("bv", "vedb"):
        ix = V.read_index(B.STORES[ds], usecols=["label", "format"], dtype={"format": "category"})
        lab = ix.label.astype(str)
        u = lab.unique(); cmap = basic_of(u)
        cat = lab.map(cmap).fillna("")
        low = lab.str.lower()
        isbody = cat.isin(body) | low.isin(body) | low.isin(B.FACE)
        bp.append({"dataset": ds, "boxes": len(ix), "bodypart_boxes": int(isbody.sum()), "share": isbody.mean()})
        if ds == "bv":
            t = ix.format.astype(str) == "toy"
            toy = [{"scope": "all labels", "toy_boxes": int(t.sum())},
                   {"scope": "Tier 1 (828 categories)", "toy_boxes": int((t & cat.isin(TIER1)).sum())},
                   {"scope": "Tier 1 without body parts or people (795 categories)", "toy_boxes": int((t & cat.isin(TIER1 - excl)).sum())},
                   {"scope": "main set (150 categories)", "toy_boxes": int((t & cat.isin(main)).sum())}]
        del ix, lab, cat, low, isbody
    bp = pd.DataFrame(bp); write(bp, "bodypart_boxes.csv")
    toy = pd.DataFrame(toy); write(toy, "toy_format_boxes.csv")
    for r in bp.itertuples():
        add(f"bodypart_share_{r.dataset}", r.share, r.boxes, "analysis/qwen-open-vocab/results/data/bodypart_boxes.csv",
            f"{r.bodypart_boxes:,} body-part boxes")
    t = toy.set_index("scope").toy_boxes
    src = "analysis/qwen-open-vocab/results/data/toy_format_boxes.csv"
    add("toy_share_main_of_all", t["main set (150 categories)"] / t["all labels"], int(t["all labels"]), src,
        "main-set toy-format BV boxes / all toy-format BV boxes")
    add("toy_share_main_of_tier1", t["main set (150 categories)"] / t["Tier 1 (828 categories)"],
        int(t["Tier 1 (828 categories)"]), src, "main-set toy-format BV boxes / Tier 1 toy-format BV boxes")
    add("toy_share_main_of_tier1_nobody", t["main set (150 categories)"] / t["Tier 1 without body parts or people (795 categories)"],
        int(t["Tier 1 without body parts or people (795 categories)"]), src,
        "main-set toy-format BV boxes / Tier 1 toy-format BV boxes, body parts and people excluded (2026-12-21)")


def categories():
    c = pd.read_csv(CROWD / "out" / "private" / "crowd" / "categories.csv")
    kept = set(c[c.keep].category)
    dom = pd.read_csv(PRIV / "open_renamed" / "categories.csv", index_col=0).domain
    out = sorted(kept - set(MAIN))
    assert all(dom.get(x) == "outside" for x in out), out
    add("outdoor_removed", len(out), len(kept), "annotation/crowd_core182/out/private/crowd/categories.csv",
        "crowd-kept categories not in the main set, all CDI 'outside': " + ", ".join(out))
    # THINGS toy concepts (category27_manual 'toy' column; rows = concepts-metadata order) -> main-set categories
    t27 = pd.read_csv(THINGS / "category27_manual.tsv", sep="\t")
    meta = pd.read_csv(THINGS / "concepts-metadata_things.tsv", sep="\t", usecols=["uniqueID"])
    toys = meta.uniqueID[t27.toy == 1].tolist()
    mp = pd.read_csv(HERE / "mapping" / "map_things.csv")
    m = mp[mp.id.isin(toys) & mp.category.isin(MAIN)][["id", "category"]].rename(columns={"id": "things_concept"})
    write(m, "things_toy_concepts_main.csv")
    add("things_toy_concepts", len(toys), len(t27), "related_data/things/category27_manual.tsv", "THINGS concepts labeled toy")
    src = "analysis/qwen-open-vocab/results/data/things_toy_concepts_main.csv"
    add("things_toys_mapped", len(m), len(toys), src, "toy concepts mapped (mapping/map_things.csv) to main-set categories")
    add("things_toys_cats", m.category.nunique(), len(toys), src, ", ".join(sorted(m.category.unique())))


def domain_review():
    rated = pd.read_csv(HERE.parents[1] / "annotation/crowd_core182/out/private/crowd/categories.csv").category
    R = {n: pd.read_excel(REVIEW / f"domain_review_{n}.xlsx", "review").set_index("category") for n in ("Mira", "Emma")}
    R = {n: r[r.index.isin(rated)] for n, r in R.items()}      # the 181 analyzed core categories
    for scheme, col in (("cdi", "cdi_choice"), ("things27", "things27_choice")):
        a, b = R["Mira"][col], R["Emma"][col].reindex(R["Mira"].index)
        agree = (a.astype(str).str.strip().str.lower() == b.astype(str).str.strip().str.lower())
        add(f"ra_agree_{scheme}", int(agree.sum()), len(a), "annotation/domain_review/domain_review_{Mira,Emma}.xlsx",
            f"categories where the two RAs chose the same {scheme} domain")
    old = pd.read_csv(StringIO(subprocess.run(["git", "show", f"{PRE_REVIEW_COMMIT}:data/category_domains_things27.csv"],
                                              cwd=REPO, capture_output=True, text=True, check=True).stdout))
    new = pd.read_csv(REPO / "data" / "category_domains_things27.csv")
    o = old.set_index("category").domain_things27.reindex(MAIN)
    n = new.set_index("category").domain_things27.reindex(MAIN)
    ch = o.fillna("none") != n.fillna("none")
    d = pd.DataFrame({"category": o.index[ch], "domain_before": o[ch].fillna("none").values,
                      "domain_after": n[ch].fillna("none").values})
    write(d, "domain_changes_things27_main.csv")
    add("domain_changed_things27_main", len(d), len(MAIN), "analysis/qwen-open-vocab/results/data/domain_changes_things27_main.csv",
        f"main-set categories whose domain_things27 changed (git {PRE_REVIEW_COMMIT} vs current)")


def crowd():
    r = pd.read_csv(CROWD / "out" / "private" / "crowd" / "ratings.csv", usecols=["rater", "category", "bucket", "status"])
    part = pd.read_csv(CROWD / "gallerize" / "parts_4.csv").set_index("category").part
    r["part"] = r.category.map(part)
    g = r.groupby("rater").agg(bucket=("bucket", "first"), part=("part", "first"), status=("status", "first"))
    t = g.groupby(["bucket", "part", "status"]).size().unstack(fill_value=0).reset_index()
    for s in ("complete", "active", "excluded"):
        if s not in t:
            t[s] = 0
    t = t[["bucket", "part", "complete", "active", "excluded"]]
    write(t, "crowd_raters_per_group.csv")
    src = "annotation/crowd_core182/out/private/crowd/ratings.csv"
    add("crowd_groups", len(t), None, src, "groups = crop set (bucket) x category part")
    add("crowd_raters_complete", int(t.complete.sum()), None, src, "raters with a completed session")


def depth():
    fs = sorted(glob.glob(str(PRIV / "depth" / "dp2_all_v1024" / "frames_shard*.csv.gz")))
    d = pd.concat([pd.read_csv(f, usecols=["dataset", "video_id", "frame_number"]) for f in fs])
    assert not d.duplicated().any()
    for ds, n in d.groupby("dataset").size().items():
        add(f"depth_frames_{ds}", int(n), len(fs), "analysis/qwen-open-vocab/out/private/depth/dp2_all_v1024/frames_shard*.csv.gz",
            "frames in the Depth Pro 2 full run (>= 1 non-body-part object)")


def pilot_and_format():
    t = pd.read_csv(REPO / "annotation" / "qwen_pilot" / "results" / "temperature_compare.csv").set_index("setting")
    r = t.loc["t1.0", "objects_per_frame_clean"] / t.loc["t0 (pilot)", "objects_per_frame_clean"]
    add("pilot_clean_objects_ratio_t1_t0", r, int(t.loc["t1.0", "frames"]),
        "annotation/qwen_pilot/results/temperature_compare.csv",
        "objects per non-looping frame, temperature 1 / temperature 0 (cost = 1 - ratio)")
    v = pd.read_csv(HERE / "results" / "format_classifier_validation_bv.csv")
    p = v[v.method.str.startswith("probe") & (v.format != "accuracy")].set_index("format")
    pred = p.recall * p.support / p.precision
    f = pd.DataFrame({"format": p.index, "qwen_share": (p.support / p.support.sum()).values,
                      "probe_share": (pred / pred.sum()).values})
    f["diff_pp"] = (f.probe_share - f.qwen_share) * 100
    write(f, "format_share_heldout_bv.csv")
    add("format_share_maxabs_pp", f.diff_pp.abs().max(), int(p.support.sum()),
        "analysis/qwen-open-vocab/results/data/format_share_heldout_bv.csv", "max |probe - Qwen| held-out format share (pp)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ages(); external(); categories(); domain_review(); crowd(); depth(); pilot_and_format(); boxes()
    write(pd.DataFrame(rows), "data_text_checks.csv")
    print("wrote", OUT / "data_text_checks.csv")


if __name__ == "__main__":
    main()
