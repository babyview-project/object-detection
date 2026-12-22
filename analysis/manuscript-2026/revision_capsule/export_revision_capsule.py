"""Export the reproducible capsule for the NHB revision (see README.md in this folder).

  python analysis/manuscript-2026/revision_capsule/export_revision_capsule.py [--out DIR] [--force]
  ... export_revision_capsule.py --check DIR        # only scan an existing capsule

Writes a Code Ocean capsule (code/, data/, environment/, metadata/, results/). Inside code/ and data/ the files keep the
repository's layout (analysis/, annotation/, data/); code/run overlays the two into one working tree, so every script runs
unchanged, and copies figures, tables and the number check to results/. Children are relabeled participant_01.. (most recorded hours first); the map is written only to
analysis/manuscript-2026/revision_private/capsule_id_map.csv (git-ignored), never into the capsule. Coder names become
CoderA / CoderB. BabyView video IDs (which carry recording dates) become per-child video codes. Absolute paths become
<repo>, <babyview-data>, <home>. No images, frames, boxes or per-box embeddings are copied. The export ends with --check,
which fails on any identifier, path or image left in the tree.
"""
import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
QOV = REPO / "analysis" / "qwen-open-vocab"
HERE = Path(__file__).resolve().parent
PRIVATE_MAP = REPO / "analysis" / "manuscript-2026" / "revision_private" / "capsule_id_map.csv"
DEFAULT_OUT = Path.home() / "babyview-projects" / "vss2026" / "babyview-objects-manuscript"

BV_ID = re.compile(r"S\d{8}")
BV_VIDEO = re.compile(r"S\d{8}_\d{4}-\d{2}-\d{2}_[A-Za-z0-9_]+")
# Names, user names and home paths to scrub are kept out of this (public) file: revision_private/capsule_scrub.json
# (git-ignored) has {"coders": {name: label}, "paths": [[regex, replacement], ...], "check": regex}.
SCRUB = __import__("json").loads((REPO / "analysis" / "manuscript-2026" / "revision_private" / "capsule_scrub.json").read_text())
CODERS = [(re.compile(rf"(?<![A-Za-z]){n}(?![a-z])"), lab) for name, label in SCRUB["coders"].items()
          for n, lab in ((name, label), (name.lower(), label.lower()))]
PATHS = [(re.compile(a), b) for a, b in SCRUB["paths"]] + [
         (re.compile(r"/(?:data2|ccn2[ab]?)/dataset/babyview"), "<babyview-data>"),
         (re.compile(r"/ccn2[ab]?/u/[\w.-]+"), "<cluster-home>"),
         (re.compile(r"/(?:data2|ccn2[ab]?)/"), "<data>/")]
TEXT_EXT = {".py", ".R", ".sh", ".md", ".csv", ".txt", ".json", ".tex", ".yml", ".yaml", ".cfg", ".toml"}

# ---- what goes in -------------------------------------------------------------------------------------------------
CODE_DIRS = ["analysis/qwen-open-vocab", "annotation/gold_set", "annotation/crowd_core182", "annotation/domain_review",
             "annotation/qwen_pilot", "annotation/category_audit", "analysis/vedb-1612", "analysis/comparison-datasets",
             "analysis/manuscript-2026/scripts", "analysis/manuscript-2026/revision_capsule"]
CODE_EXT = {".py", ".R", ".sh", ".md"}
CODE_EXCLUDE = ("analysis/qwen-open-vocab/explorer/",)   # lab-only crop explorer (BabyView crops); never in the capsule
CODE_EXCLUDE += tuple(SCRUB.get("exclude", []))   # further private-only scripts (listed in the private scrub file)
RESULT_EXT = {".csv", ".gz", ".json", ".md", ".npz"}
DATA_FILES = ["data/category_domains_things27.csv", "data/included_categories_qwen_core.txt",
              "data/included_categories_qwen_core_real.txt", "data/cdi_words.csv"]
ANNOTATION_TABLES = [  # aggregate or rater-coded tables the figures and numbers read
    "annotation/crowd_core182/out/private/crowd/categories.csv", "annotation/crowd_core182/out/private/crowd/categories_ds.csv",
    "annotation/crowd_core182/out/private/crowd/keep_tiers.csv", "annotation/crowd_core182/out/private/crowd/raters.csv",
    "annotation/crowd_core182/out/private/crowd/reliability.csv",
    *[f"annotation/gold_set/out/private/ra_scores/{f}.csv" for f in
      ("by_name", "format_confusion_no_body_parts", "interrater", "reviewed_frames", "scorecard_by_child",
       "scorecard_uncertainty", "summary")],
    "annotation/domain_review/domain_review_template.csv", "annotation/domain_review/domain_decisions.csv",
    "annotation/qwen_pilot/results/temperature_compare.csv"]
OUT_TABLES = [  # category-level tables (under the git-ignored out/ link in the repo)
    *[f"out/crossdataset_renamed{t}/{f}" for t in ("", "_things27") for f in ("tables_dinov3.npz", "format_by_category.csv", "coverage.csv")],
    *[f"out/private/open_renamed{t}/{f}" for t in ("", "_things27")
      for f in ("categories.csv", "frames_by_child.csv", "frames_total.csv", "frames_total_detected.csv")],
    *[f"out/private/open_vedb_renamed{t}/{f}" for t in ("", "_things27")
      for f in ("categories.csv", "frames_by_child.csv", "frames_total.csv", "frames_total_detected.csv")]]


def id_map():
    h = pd.read_csv(QOV / "results" / "data" / "bv_2025.2_hours_by_child.csv")
    h = pd.concat([h[h.in_run].sort_values(["hours", "child"], ascending=[False, True]),
                   h[~h.in_run].sort_values("child")])
    m = {c: f"participant_{i:02d}" for i, c in enumerate(h.child, 1)}
    PRIVATE_MAP.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"child": list(m), "capsule_id": list(m.values())}).to_csv(PRIVATE_MAP, index=False)
    return m


# The figure style and panel code live in the repository's talk folder (analysis/talk-figures/unr-2026); in the capsule they
# sit next to the analysis code under neutral names, and every reference is rewritten to match.
STYLE_MODULES = {"talk_style": "plot_style", "fig_qwen_talk": "qwen_panels", "fig_annotation_talk": "annotation_panels",
                 "make_picked_montages": "make_picked_montages", "make_montage_candidates": "make_montage_candidates",
                 "make_talk_montages": "make_montages"}
RELOCATE = [(re.compile(r'sys\.path\.insert\(0, str\(HERE\.parent / "\.\." / "talk-figures" / "unr-2026"\)\); '), ""),
            (re.compile(r"drawn like the UNR talk \(talk-figures/unr-2026\)"), "in the shared figure style (plot_style.py)"),
            (re.compile(r"UNR talk \(final deck\): figures"), "Figure panels"),
            (re.compile(r"Shared look for the UNR talk figures: Lato \(as in the deck\)"), "Shared figure style: Lato"),
            (re.compile(r"one color per dataset used on every slide"), "one color per dataset used in every figure"),
            (re.compile(r"UNR talk: gold set v2 results\."), "Gold set v2 result panels."),
            (re.compile(r'\.parent / "talk-figures" / "unr-2026"'), ""),           # HERE.parent / ... -> HERE (qwen-open-vocab)
            (re.compile(r'\.parents\[1\] / "talk-figures" / "unr-2026"'), ".parent"),
            (re.compile(r"talk-figures/unr-2026"), "qwen-open-vocab"),
            *[(re.compile(rf"\b{a}\b"), b) for a, b in STYLE_MODULES.items()]]


GZ = {"method": "gzip", "mtime": 0}
CODE_REL = set()          # files that go to code/ (everything else exported goes to data/)
FIG_DIRS = ("analysis/manuscript-2026/revision_private/manuscript_revision/figures_things27",
            "analysis/manuscript-2026/revision_private/figures_things27")


class Scrubber:
    def __init__(self, ids):
        self.ids, self.videos, self.unknown = ids, {}, set()

    def video(self, v):
        if v not in self.videos:
            p = self.child(v[:9])
            self.videos[v] = f"{p}_video_{hashlib.sha1(v.encode()).hexdigest()[:8]}"
        return self.videos[v]

    def child(self, c):
        if c not in self.ids:
            self.unknown.add(c); return "participant_unknown"
        return self.ids[c]

    def text(self, s):
        s = BV_VIDEO.sub(lambda m: self.video(m.group(0)), s)
        s = BV_ID.sub(lambda m: self.child(m.group(0)), s)
        for r, t in CODERS + PATHS + RELOCATE:
            s = r.sub(t, s)
        return s


REDACT = [(suf, re.compile(r), t) for suf, r, t in SCRUB.get("redact", [])]


def redact(dst, s):
    for suf, r, t in REDACT:
        if dst.as_posix().endswith(suf):
            s, k = r.subn(t, s)
            if not k:
                sys.exit(f"redaction rule did not match in {dst}")
    return s


def copy_text(src, dst, S):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".gz":
        with gzip.open(src, "rt") as f:
            s = f.read()
        with gzip.GzipFile(dst, "wb", mtime=0) as g, io.TextIOWrapper(g) as f:   # fixed mtime: rebuilds diff cleanly
            f.write(redact(dst, S.text(s)))
    else:
        dst.write_text(redact(dst, S.text(src.read_text(errors="replace"))))


def copy_npz(src, dst, S, pool_subjects=False):
    z = np.load(src, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    if "subjects" in d:
        if pool_subjects:      # VEDB: the scripts only use the sum over sessions
            for k in [k for k in d if k.startswith(("sum_", "n_"))]:
                d[k] = d[k].astype(np.float64 if k.startswith("sum_") else np.int64).sum(0, keepdims=True)  # as pooled()
            d["subjects"] = np.array(["all_sessions"])
        else:
            d["subjects"] = np.array([S.child(str(s)) for s in d["subjects"]])
    for k, v in d.items():
        if v.dtype.kind in "OU" and v.size and any(BV_ID.search(str(x)) for x in v.ravel()[:100000]):
            d[k] = np.array([S.text(str(x)) for x in v.ravel()]).reshape(v.shape)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **d)


def export(final, force):
    if final.exists():
        if not force:
            sys.exit(f"{final} exists (use --force to rebuild)")
        for c in final.iterdir():                   # keep the capsule's git history (.git) across rebuilds
            if c.name != ".git":
                shutil.rmtree(c) if c.is_dir() and not c.is_symlink() else c.unlink()
    final.mkdir(parents=True, exist_ok=True)
    out = final / ".stage"                          # repository layout first; split into code/ and data/ at the end
    out.mkdir()
    S = Scrubber(id_map())
    n = 0
    # code (git-tracked files only)
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", *CODE_DIRS], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.split()   # tracked + new, not ignored
    tracked = set(subprocess.run(["git", "ls-files", *CODE_DIRS], cwd=REPO, capture_output=True, text=True,
                                 check=True).stdout.split())
    for f in files:
        p = REPO / f
        if p.suffix in CODE_EXT and p.is_file() and not f.startswith(CODE_EXCLUDE):
            if f not in tracked:
                print(f"  untracked, included: {f}")
            copy_text(p, out / f, S); n += 1; CODE_REL.add(f)
    # aggregate result tables (no figures, no pickles)
    for p in sorted((QOV / "results").rglob("*")):
        if p.is_file() and p.suffix in RESULT_EXT:
            rel = p.relative_to(REPO)
            (copy_npz(p, out / rel, S) if p.suffix == ".npz" else copy_text(p, out / rel, S)); n += 1
    for p in sorted((QOV / "mapping").rglob("*")):
        if p.is_file() and p.suffix in {".csv", ".json"}:
            copy_text(p, out / p.relative_to(REPO), S); n += 1
    for f in DATA_FILES + ANNOTATION_TABLES:
        copy_text(REPO / f, out / f, S); n += 1
    for f in OUT_TABLES:
        p = QOV / f
        if p.exists():
            (copy_npz(p, out / "analysis/qwen-open-vocab" / f, S) if p.suffix == ".npz"
             else copy_text(p, out / "analysis/qwen-open-vocab" / f, S)); n += 1
    # per-child embedding sums (relabeled); VEDB pooled over sessions
    for t in ("", "_things27"):
        copy_npz(QOV / f"out/private/open_renamed{t}/sums_dinov3.npz",
                 out / f"analysis/qwen-open-vocab/out/private/open_renamed{t}/sums_dinov3.npz", S)
        copy_npz(QOV / f"out/private/open_vedb_renamed{t}/sums_dinov3.npz",
                 out / f"analysis/qwen-open-vocab/out/private/open_vedb_renamed{t}/sums_dinov3.npz", S, pool_subjects=True)
        n += 2
    # per child x age-month embedding sums and frame ages for SI 1.6 Age (dev_age_rdm_main.py): children relabeled
    # (keys "child|month"), frames reduced to the columns the script reads
    dv = "out/private/dev_within_child_renamed_things27"
    copy_npz(QOV / dv / "sums_dinov3.npz", out / "analysis/qwen-open-vocab" / dv / "sums_dinov3.npz", S)
    fa = pd.read_parquet(QOV / dv / "frames.parquet", columns=["unit", "month", "age_months"])
    fa["unit"] = fa.unit.map(S.child)
    (out / "analysis/qwen-open-vocab" / dv).mkdir(parents=True, exist_ok=True)
    fa.to_parquet(out / "analysis/qwen-open-vocab" / dv / "frames.parquet", index=False); n += 2
    # per-frame scene table for Supplemental Fig. A7: child relabeled, video IDs coded, frame numbers dropped
    fr = pd.read_csv(QOV / "out/private/bv_vedb_renamed/frames.csv.gz", dtype={"unit": str})
    bv = fr.dataset == "bv"
    fr.loc[bv, "video_id"] = fr.loc[bv, "video_id"].map(S.video)
    fr.loc[bv, "unit"] = fr.loc[bv, "unit"].map(S.child)
    fr = fr.drop(columns=["frame_number"])
    dst = out / "analysis/qwen-open-vocab/out/private/bv_vedb_renamed/frames.csv.gz"; dst.parent.mkdir(parents=True, exist_ok=True)
    fr.to_csv(dst, index=False, compression=GZ); n += 1
    u = pd.read_csv(QOV / "out/private/bv_vedb_renamed/unit_category_format.csv.gz", dtype={"unit": str})
    u.loc[u.dataset == "bv", "unit"] = u.loc[u.dataset == "bv", "unit"].map(S.child)
    u.to_csv(out / "analysis/qwen-open-vocab/out/private/bv_vedb_renamed/unit_category_format.csv.gz", index=False,
             compression=GZ); n += 1
    # gold-set frames and crowd manifest: only the columns the reported counts use
    g = pd.read_csv(REPO / "annotation/gold_set/out/private/frames_qwen_t1.csv")
    g = g[["frame_uid", "stratum", "rater", "subject_id"]].assign(subject_id=lambda d: d.subject_id.map(S.child))
    g["rater"] = g.rater.map(S.text)
    g.to_csv(out / "annotation/gold_set/out/private/frames_qwen_t1.csv", index=False); n += 1
    c = pd.read_csv(REPO / "annotation/crowd_core182/out/private/manifest.csv")
    mf = out / "annotation/crowd_core182/out/private/manifest.csv"
    mf.write_text(redact(mf, c[["item_id", "category", "qwen_format"]].to_csv(index=False))); n += 1
    # Fig. 2B tiles: the format of each exemplar (the crops themselves are BabyView frames and stay out)
    sys.path.insert(0, str(QOV)); os.environ.update(QOV_LABELS="renamed", QOV_CATS="core", QOV_DOMAINS="things27")
    import make_main_figures as F
    rows = [dict(category=cat, dataset=ds, format=fmt) for cat in F.FIG2B_CATS for ds, k in (("bv", 3), ("vedb", 2))
            for _, fmt in F.montage_tiles(cat, ds, k)]     # the tile counts Fig. 2B draws (make_main_figures.py)
    (out / "analysis/qwen-open-vocab/capsule").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "analysis/qwen-open-vocab/capsule/fig2b_tiles.csv", index=False); n += 1
    # figure style and panel functions (imported by the figure scripts) and the Lato fonts (SIL Open Font License),
    # moved next to the analysis code: analysis/qwen-open-vocab/{plot_style,qwen_panels,annotation_panels}.py, fonts/
    tk, dq = REPO / "analysis/talk-figures/unr-2026", out / "analysis/qwen-open-vocab"
    for a, b in STYLE_MODULES.items():
        copy_text(tk / f"{a}.py", dq / f"{b}.py", S); n += 1; CODE_REL.add(f"analysis/qwen-open-vocab/{b}.py")
    st = dq / "plot_style.py"                                      # one folder up from the repo's location
    st.write_text(st.read_text().replace("ANALYSIS = HERE.parents[1]", "ANALYSIS = HERE.parent"))
    (dq / "fonts").mkdir(parents=True, exist_ok=True)
    for p in sorted((tk / "fonts").glob("*.ttf")):
        shutil.copy(p, dq / "fonts" / p.name); n += 1; CODE_REL.add(f"analysis/qwen-open-vocab/fonts/{p.name}")
    if S.unknown:
        sys.exit(f"unmapped BabyView IDs: {sorted(S.unknown)}")
    # Code Ocean layout: code/<repo layout> (scripts, fonts), data/<repo layout> (tables), plus the capsule files
    nc = nd = 0
    for p in sorted(out.rglob("*")):
        if p.is_file():
            rel = p.relative_to(out).as_posix()
            dst = final / ("code" if rel in CODE_REL else "data") / rel
            dst.parent.mkdir(parents=True, exist_ok=True); p.rename(dst)
            nc, nd = (nc + 1, nd) if rel in CODE_REL else (nc, nd + 1)
    shutil.rmtree(out)
    for d in FIG_DIRS:                              # output folders the figure scripts save into (empty until a run)
        (final / "code" / d).mkdir(parents=True, exist_ok=True); (final / "code" / d / ".gitkeep").touch()
    cf = HERE / "capsule_files"
    for p in sorted(cf.rglob("*")):                 # README, run entry point, environment, metadata, licenses
        if p.is_file():
            dst = final / p.relative_to(cf); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, dst)
    os.chmod(final / "code/run", 0o755)
    (final / "results").mkdir(exist_ok=True); (final / "results" / ".gitkeep").touch()
    print(f"exported {n} files to {final}: {nc} in code/, {nd} in data/; id map (private): {PRIVATE_MAP}")


def check(out):
    """Fail on anything identifying left in the tree."""
    bad = []
    pats = [BV_ID, re.compile(r"(?i)(?<![a-z])(" + "|".join(SCRUB["coders"]) + r")(?![a-z])"),
            re.compile(r"/home/\w|/(?:data2|ccn2[ab]?)/\w|" + SCRUB["check"]),
            re.compile(r"talk-figures|unr-2026|talk_style|fig_qwen_talk|fig_annotation_talk")]
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out)
        if not p.is_file() or rel.parts[0] == ".git":
            continue
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".mp4", ".pdf", ".pkl", ".pickle", ".xlsx"}:
            bad.append(f"{rel}: file type not allowed"); continue
        if p.suffix == ".ipynb":                    # notebooks ship as code only: no outputs (they could hold images)
            nb = __import__("json").loads(p.read_text())
            if any(c.get("outputs") for c in nb.get("cells", [])):
                bad.append(f"{rel}: notebook has outputs"); continue
        if p.suffix == ".npz":
            z = np.load(p, allow_pickle=True)
            s = " ".join(str(x) for k in z.files if z[k].dtype.kind in "OU" for x in z[k].ravel()[:200000])
        elif p.suffix == ".gz":
            with gzip.open(p, "rt") as f:
                s = f.read()
        else:
            s = p.read_text(errors="replace")
        allow = [t for suf, ts in SCRUB.get("check_allow", {}).items() if rel.as_posix().endswith(suf) for t in ts]
        for i, r in enumerate(pats):
            if i == 3 and rel.name == "export_revision_capsule.py":
                continue                            # the exporter names the folders it relocates
            m = next((m for m in r.finditer(s) if m.group(0).lower() not in allow), None)
            if m:
                bad.append(f"{rel}: {m.group(0)!r}")
    files = [p for p in out.rglob("*") if p.is_file() and p.relative_to(out).parts[0] != ".git"]
    size = sum(p.stat().st_size for p in files)
    print(f"check {out}: {len(files)} files, {size / 1e6:.0f} MB; "
          f"{len(bad)} problems")
    for b in bad[:50]:
        print("  ", b)
    return not bad


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a.add_argument("--force", action="store_true")
    a.add_argument("--check", type=Path)
    x = a.parse_args()
    if x.check:
        sys.exit(0 if check(x.check) else 1)
    export(x.out, x.force)
    ok = check(x.out)
    if ok:
        subprocess.run(["chmod", "-R", "go-rwx", str(x.out)])
    sys.exit(0 if ok else 1)
