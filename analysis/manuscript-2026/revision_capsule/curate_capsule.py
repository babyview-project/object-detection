#!/usr/bin/env python3
"""Curate the exported capsule for reviewers: only the code and data the revised text and the response letter use,
with clear folder and script names, numbered notebooks, and figures saved under their final names.

    python curate_capsule.py STAGE OUT [--keep-data LIST]

STAGE is the exporter's output (export_revision_capsule.py --out STAGE: code/, data/, ... in the repository's layout,
already de-identified). OUT gets the curated capsule (its .git, if any, is kept). Without --keep-data every data file of
STAGE is kept (renamed); with it, only the data files LIST names (one path under data/ per line, after renaming) and the
tables the number check cites. Build LIST from a traced run (see README.md, "Curate").

Renames keep each folder's depth, so the scripts' parent-relative paths (HERE.parents[1] / ...) still resolve.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
import tokenize
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------- folders
FOLDERS = {                                  # old -> new (same depth)
    "analysis/qwen-open-vocab": "analysis/objects",
    "annotation/qwen_pilot": "annotation/detection",
    "annotation/crowd_core182": "annotation/crowd_study",
    "analysis/vedb-1612": "analysis/vedb",
    "analysis/comparison-datasets": "analysis/curated_datasets",
}
SEGMENT = {o.split("/")[1]: n.split("/")[1] for o, n in FOLDERS.items()}   # qwen-open-vocab -> objects, ...

# ---------------------------------------------------------------------------------------------------------- scripts
# old path (under code/) -> new file name in the renamed folder. Grouped as in code/README.md.
A, D = "analysis/qwen-open-vocab", "annotation/qwen_pilot"
RUN = {                                      # rerun by code/run from data/
    f"{A}/main_set.py": "frequency_and_similarity.py",
    f"{A}/open_long_tail_nobody.py": "long_tail_all_categories.py",
    f"{A}/similarity_everyday_vs_curated.py": "everyday_vs_curated.py",
    f"{A}/depiction_similarity_vs_rdm.py": "depictions_similarity_vs_structure.py",
    f"{A}/structure_150.py": "category_structure.py",
    f"{A}/rdm_rho_differences.py": "rdm_agreement_differences.py",
    f"{A}/fig4_bv_versions_test.py": "clustering_by_format.py",
    f"{A}/dev_age_rdm_main.py": "age_within_child.py",
    f"{A}/make_main_figures.py": "figures_main.py",
    f"{A}/make_similarity_by_category.py": "figure_similarity_by_category.py",
    f"{A}/fig4_structure.py": "figure_structure.py",
    f"{A}/make_manuscript_figures.py": "figures_manuscript.py",
    f"{A}/crowd_precision_figure.py": "figure_crowd_precision.py",
    f"{A}/make_revision_fig7_fig8.py": "individual_children.py",
    f"{A}/fig4_breadth.py": "structure_by_format.py",
    f"{A}/si_rdm_all_categories.py": "structure_all_categories.py",
    f"{A}/text_numbers.py": "check_numbers.py",
}
HELPERS = {                                  # imported by the scripts above
    f"{A}/variant.py": "variant.py",
    f"{A}/fig_style.py": "fig_style.py",
    f"{A}/plot_style.py": "plot_style.py",
    f"{A}/qwen_panels.py": "detection_panels.py",
    f"{A}/annotation_panels.py": "gold_set_panels.py",
    f"{A}/unit_shares.py": "unit_shares.py",
    f"{A}/body_parts.py": "body_parts.py",
    f"{A}/domainwise_versions.py": "domain_clustering.py",
    f"{A}/data_driven_clusters.py": "data_driven_clusters.py",
    f"{A}/plot_bv_cluster_rdms.py": "rdm_display.py",
    f"{A}/fig4_v3_mock.py": "structure_panels.py",
    f"{A}/fig4c_options_mock.py": "clustering_panels.py",
    f"{A}/make_subject_figures.py": "power_law.py",
    f"{A}/development_within_child.py": "mixed_models.py",
    f"{A}/scene_within_child_density.py": "child_month_density.py",
    f"{D}/qwen_data.py": "qwen_data.py",
}
RESTRICTED = {                               # need the restricted BabyView data; their outputs are in data/
    # detection and naming (annotation/detection)
    f"{D}/run_qwen_pilot.py": "detect_objects.py",
    f"{D}/build_vedb_manifest.py": "vedb_frame_list.py",
    f"{D}/temp_compare.py": "sampling_temperature.py",
    f"{D}/qwen_generic_crops.py": "rename_generic_labels.py",
    f"{D}/make_renamed_index.py": "apply_renamed_labels.py",
    f"{D}/qwen_hierarchy.py": "category_hierarchy.py",
    f"{D}/embed_full_run.py": "embed_boxes.py",
    f"{D}/embed_things.py": "embed_things.py",
    f"{D}/qwen_store.py": "qwen_store.py",
    f"{D}/sam3_crop_sample.py": "sam3_masks.py",
    f"{D}/sam3_lvis_sample.py": "sam3_masks_lvis.py",
    f"{D}/embed_masked_sample.py": "embed_masked_boxes.py",
    f"{D}/run_fullrun.sh": "run_detection_babyview.sh",
    f"{D}/run_vedb.sh": "run_detection_vedb.sh",
    f"{D}/run_generic_full.sh": "run_rename_generic_labels.sh",
    f"{D}/run_embed_full.sh": "run_embed_boxes.sh",
    f"{D}/run_embed_vedb.sh": "run_embed_boxes_vedb.sh",
    f"{D}/run_sam3_crop_sample.sh": "run_sam3_masks.sh",
    # VEDB and curated datasets
    "analysis/vedb-1612/vedb_config.py": "vedb_config.py",
    "analysis/vedb-1612/run_extract_frames.sh": "extract_frames.sh",
    "analysis/vedb-1612/build_adult_stores.py": "adult_sessions.py",
    "analysis/comparison-datasets/data_prep/pull_imagenet_lvis_from_oak.sh": "data_prep/download_imagenet_lvis.sh",
    "analysis/comparison-datasets/data_prep/unpack_imagenet_lvis.sh": "data_prep/unpack_imagenet_lvis.sh",
    "analysis/comparison-datasets/data_prep/run_embeddings_imagenet_lvis.sh": "data_prep/embed_imagenet_lvis.sh",
    "analysis/comparison-datasets/data_prep/run_lvis_crop_embeddings.sh": "data_prep/embed_lvis_crops.sh",
    # human validation
    "annotation/gold_set/sample_frames.py": "sample_frames.py",
    "annotation/gold_set/build_cvat_tasks.py": "build_coding_tasks.py",
    "annotation/gold_set/score_ra_qwen_t1.py": "score_detections.py",
    "annotation/gold_set/validation_uncertainty.py": "scorecard_uncertainty.py",
    "annotation/gold_set/RA_INSTRUCTIONS.md": "CODER_INSTRUCTIONS.md",
    "annotation/crowd_core182/sample_crowd.py": "sample_crops.py",
    "annotation/crowd_core182/face_check.py": "face_check.py",
    "annotation/crowd_core182/make_practice_checks.py": "practice_and_attention_checks.py",
    "annotation/crowd_core182/finalize.py": "build_study.py",
    "annotation/crowd_core182/make_parts.py": "split_sessions.py",
    "annotation/crowd_core182/analyze_crowd.py": "score_ratings.py",
    "annotation/domain_review/make_domain_review.py": "make_domain_review.py",
    "annotation/domain_review/domain_review_sens.py": "domain_review_fixes.py",
    "annotation/domain_review/make_domain_decisions.py": "make_domain_decisions.py",
    "annotation/domain_review/INSTRUCTIONS.md": "CODER_INSTRUCTIONS.md",
    # category tables (analysis/objects)
    f"{A}/build_open_means.py": "category_embedding_sums.py",
    f"{A}/build_frames_total.py": "frames_sampled.py",
    f"{A}/build_child_month_means.py": "child_month_sums.py",
    f"{A}/sense_pick.py": "wordnet_senses.py",
    f"{A}/build_crossdataset_mapping.py": "map_curated_datasets.py",
    f"{A}/embed_lvis_extra.py": "embed_lvis_crops.py",
    f"{A}/build_crossdataset_tables.py": "category_tables.py",
    f"{A}/build_format_tables.py": "format_tables.py",
    f"{A}/format_classifier.py": "format_classifier.py",
    f"{A}/build_unit_format_table.py": "format_counts_by_child.py",
    f"{A}/build_things27_domains.py": "things27_domains.py",
    f"{A}/make_things27_inputs.py": "things27_inputs.py",
    f"{A}/build_bv_vedb_data.py": "scene_and_sample_tables.py",
    f"{A}/filter_bv_vedb_sample_adults.py": "sample_adults_only.py",
    # analyses on per-box data (analysis/objects)
    f"{A}/build_crossdataset_nb.py": "crossdataset_notebook.py",
    f"{A}/build_controls_data.py": "controls_data.py",
    f"{A}/controls_analysis.py": "controls.py",
    f"{A}/build_blur_control.py": "blur_control.py",
    f"{A}/background_shift.py": "background_shift.py",
    f"{A}/analyze_background_crossdataset.py": "background_removed_structure.py",
    f"{A}/repeated_views.py": "repeated_views.py",
    f"{A}/age_frequency.py": "age_frequency.py",
    f"{A}/replication_129_v2.py": "replication_original_categories.py",
    f"{A}/similarity_frequency_check.py": "similarity_frequency_check.py",
    f"{A}/structure_text_checks.py": "numbers_structure.py",
    f"{A}/data_text_checks.py": "numbers_methods.py",
    f"{A}/results_fill_2026_12_04.py": "numbers_children_crowd.py",
    f"{A}/build_numbers_table.py": "numbers_table.py",
    # figures that show images from children's homes
    f"{A}/make_fig1.py": "figure1.py",
    f"{A}/make_pipeline_figure.py": "figure1_pipeline.py",
    "analysis/manuscript-2026/scripts/make_dataset_overview_figure.py": "figure1_datasets.py",
    "analysis/manuscript-2026/scripts/_bootstrap.py": "_bootstrap.py",
    f"{A}/fig4_exemplars.py": "figure3_exemplars.py",
    f"{A}/make_montage_candidates.py": "montage_candidates.py",
    f"{A}/make_picked_montages.py": "montages.py",
    f"{A}/make_montages.py": "montage_tiles.py",
    f"{A}/make_background_examples.py": "figure_background_examples.py",
}
FONTS = f"{A}/fonts"
NEW_FOLDER = {"analysis/manuscript-2026/scripts": "analysis/qwen-open-vocab/figure1"}   # same depth as before


def new_path(old: str) -> str:
    """Old code path -> new code path."""
    for table in (RUN, HELPERS, RESTRICTED):
        if old in table:
            folder = old.rsplit("/", 1)[0]
            if folder.startswith("analysis/comparison-datasets"):
                folder = "analysis/comparison-datasets"
            folder = NEW_FOLDER.get(folder, folder)
            return f"{rename_folders(folder)}/{table[old]}"
    raise KeyError(old)


def rename_folders(p: str) -> str:
    for o, n in FOLDERS.items():
        if p == o or p.startswith(o + "/"):
            p = n + p[len(o):]
    return re.sub(r"(^|/)out/private(/|$)", r"\1out\2", p)


# module renames: old module name -> new module name
MODULES = {Path(o).stem: Path(n).stem for t in (RUN, HELPERS, RESTRICTED) for o, n in t.items()
           if o.endswith(".py") and Path(o).stem != Path(n).stem}
MODULES.update({"talk_style": "plot_style"})

# ---------------------------------------------------------------------------------------------------------- text rewrites
SEG_RE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(s) for s in SEGMENT) + r")(?![\w-])")
PATH_FIXES = [
    # figure outputs: the draft folders of the project repository -> analysis/figures/
    (r'HERE\.parent / "manuscript-2026" / "revision_private" / "manuscript_revision" / "figures"',
     'HERE.parent / "figures" / "manuscript"'),
    (r'HERE\.parent / "manuscript-2026" / "revision_private" / "figures"', 'HERE.parent / "figures" / "response_letter"'),
    (r'REPO / "analysis" / "manuscript-2026" / "revision_private" / "manuscript_revision" / "latex_revision"',
     'REPO / "manuscript"'),
    (r'if not TEX\.exists\(\):', 'if not any(TEX.glob("*.tex")):'),
    (r"(\.\./)?(analysis/)?manuscript-2026/revision_private/manuscript_revision/figures(_things27)?",
     r"analysis/figures/manuscript\3"),
    (r"manuscript_revision/figures(_things27)?", r"analysis/figures/manuscript\1"),
    (r"(analysis/)?manuscript-2026/revision_private/figures(_things27)?", r"analysis/figures/response_letter\2"),
    (r'HERE\.parent / "revision_private" / "figures" / "dataset_overview"', 'HERE.parents[1] / "figures" / "dataset_overview"'),
    (r'M\.HERE\.parent / "manuscript-2026" / "scripts"', 'M.HERE / "figure1"'),
    (r'HERE\.parent / "manuscript-2026" / "revision_private" / "manuscript_revision" / "latex_revision" / "figures" / "revision_things27"',
     'HERE.parent / "figures" / "manuscript_things27"'),
    (r"manuscript-2026/scripts", "analysis/objects/figure1"),
    (r"revision_private/", "analysis/figures/"),
    (r"revision_private", "analysis/figures"),
    # the private level of the output folders (what is shared is de-identified)
    (r'\s*/\s*"private"(?=[\s/)\],])', ""),
    (r"out/private/", "out/"),
    (r"out/private\b", "out"),
    # detection prompts: archived pilot module -> detection_prompts.py next to the detection scripts
    (r'PILOT = HERE\.parent / "archive" / "gemini_pilot"\nsys\.path\.insert\(0, str\(PILOT\)\)\nimport run_gold_pilot as gp',
     'PILOT = HERE\nimport detection_prompts as gp'),
]
PATH_FIXES = [(re.compile(a), b) for a, b in PATH_FIXES]


def rewrite_text(s: str, suffix: str) -> str:
    s = SEG_RE.sub(lambda m: SEGMENT[m.group(1)], s)
    for r, t in PATH_FIXES:
        s = r.sub(t, s)
    if suffix == ".py":
        s = rename_modules_py(s)
    else:                                     # shell, markdown: file names and python -c imports
        for o, n in MODULES.items():
            s = re.sub(rf"\b{o}\.py\b", f"{n}.py", s)
            s = re.sub(rf"\bimport {o}\b", f"import {n}", s)
    return s


def rename_modules_py(src: str) -> str:
    """Rename imported modules: import statements, `module.attr` uses, `x.py` mentions and bare names in docstrings and
    comments. Strings that are not docstrings change only where they say `<module>.py`, so data folders that share a
    module's name (results/structure_150/) keep theirs."""
    imported = set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", src, re.M)) & set(MODULES)
    out, prev = [], None
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    for i, t in enumerate(toks):
        s = t.string
        if t.type == tokenize.NAME and s in imported:
            s = MODULES[s]
        elif t.type == tokenize.COMMENT or (t.type == tokenize.STRING and prev in (None, tokenize.NEWLINE, tokenize.INDENT,
                                                                                   tokenize.DEDENT, tokenize.NL)):
            for o, n in MODULES.items():
                s = re.sub(rf"(?<![\w/]){o}(?![\w/])", n, s)
            s = re.sub(r"(?<![\w=_])private(?![\w=_])", "restricted", s)     # = BabyView data-use agreement
        elif t.type == tokenize.STRING:
            for o, n in MODULES.items():
                s = re.sub(rf"\b{o}\.py\b", f"{n}.py", s)
                s = re.sub(rf"\bimport {o}\b", f"import {n}", s)
        out.append(t._replace(string=s))
        if t.type not in (tokenize.COMMENT,):
            prev = t.type
    return _untok(src, toks, out)


def _untok(src, old, new):
    """Replace token strings in place (keeps the original spacing exactly)."""
    lines = src.splitlines(keepends=True)
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    res, pos = [], 0
    for o, n in zip(old, new):
        if o.string == n.string or o.type in (tokenize.ENDMARKER,):
            continue
        a = offs[o.start[0] - 1] + o.start[1]
        b = offs[o.end[0] - 1] + o.end[1]
        res.append(src[pos:a]); res.append(n.string); pos = b
    res.append(src[pos:])
    return "".join(res)


# ---------------------------------------------------------------------------------------------------------- prompts
PROMPT_SRC = "annotation/archive/gemini_pilot/run_gold_pilot.py"     # in the project repository
PROMPT_NAMES = ["MAX_OBJ", "FORMATS", "SYSTEM", "DETECT_SYSTEM", "load_vocab", "load_frames", "prompt_for"]


def detection_prompts(repo: Path) -> str:
    """detection_prompts.py: the prompts and frame-list helpers detect_objects.py uses, copied verbatim (with what they
    need) from the pilot module they were written in; the Gemini client code of that module is left out."""
    import ast
    src = (repo / PROMPT_SRC).read_text()
    tree = ast.parse(src)
    defs = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            defs[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = n
    need, todo = set(), list(PROMPT_NAMES)
    while todo:
        k = todo.pop()
        if k in need or k not in defs:
            continue
        need.add(k)
        todo += [x.id for x in ast.walk(defs[k]) if isinstance(x, ast.Name)]
    keep_nodes = {id(defs[k]) for k in need}
    used = {x.id for n in tree.body if id(n) in keep_nodes for x in ast.walk(n) if isinstance(x, ast.Name)}
    used |= {x.value.id for n in tree.body if id(n) in keep_nodes for x in ast.walk(n)
             if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name)}
    imports = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.ImportFrom) and n.module == "__future__"):
            names = [(a.asname or a.name).split(".")[0] for a in n.names]
            if any(x in used for x in names):
                imports.append(ast.get_source_segment(src, n))
    body = [ast.get_source_segment(src, n) for n in tree.body if id(n) in keep_nodes]
    head = ('"""Prompts, vocabulary and frame lists for detect_objects.py (Qwen3.8-27B, run locally with vLLM).\n\n'
            "Copied verbatim from the pilot module the prompts were first written in (the same prompts were used there to\n"
            'compare models); only what detect_objects.py uses is kept."""\n')
    text = head + "\n".join(imports) + "\n\n" + "\n\n".join(body) + "\n"
    # the pilot module sat one folder deeper (annotation/archive/gemini_pilot/)
    return text.replace("OD_ROOT = HERE.parents[2]", "OD_ROOT = HERE.parents[1]")


# ---------------------------------------------------------------------------------------------------------- notebooks
FIG = "analysis/figures/manuscript_things27"
FIG2 = "analysis/objects/figures/manuscript_things27"
FINAL = {                                     # final figure name -> file the run writes (without extension)
    "Fig2": f"{FIG}/main_fig2_frequency", "Fig4": f"{FIG}/figS_rdm_all_bv", "Fig5": f"{FIG}/main_fig4_structure",
    "FigA1": f"{FIG2}/figS_category_pr", "FigA2": f"{FIG2}/figS_crowd_precision", "FigA3": f"{FIG}/figS_long_tail_vedb",
    "FigA4": f"{FIG}/figS_bv_vs_vedb", "FigA8": f"{FIG}/fig_similarity_by_category",
    "FigA13a": f"{FIG}/figS_domain_clustering_values", "FigA13b": f"{FIG2}/fig6c_real_only_by_domain",
    "FigA14": f"{FIG}/main_fig_breadth", "FigA15": f"{FIG2}/fig7_top_children_rdms",
}
AGE75 = {"AGE_MIN_CATS": "75"}
NOTEBOOKS = [
    ("01_validation", "Detection validation and the category set",
     "Supplemental Figures A1 (gold-set validation scorecard) and A2 (crowd-rated precision of each core category). "
     "The scorecard and the crowd ratings were scored from the coders' and raters' responses "
     "(`annotation/gold_set/score_detections.py`, `annotation/crowd_study/score_ratings.py`); this notebook draws the "
     "figures from those scores.",
     [("figures_manuscript.py", ["validation"], {}), ("figure_crowd_precision.py", [], {})],
     ["FigA1", "FigA2"], ["annotation/crowd_study/out/crowd/categories.csv"]),
    ("02_frequency", "How often children see each category",
     "Prevalence, the long tail (power-law fits on the 150 main-set categories and on all 808 analyzed categories) and "
     "BabyView vs VEDB frequencies. Figure 2 and Supplemental Figures A3 and A4.",
     [("frequency_and_similarity.py", [], {}), ("long_tail_all_categories.py", [], {}), ("figures_main.py", [], {}),
      ("figures_manuscript.py", ["long_tail"], {})],
     ["Fig2", "FigA3", "FigA4"], ["analysis/objects/results/main_set_things27/long_tail_powerlaw.csv"]),
    ("03_exemplars", "How similar children's exemplars are to each dataset's",
     "Category-level similarity of BabyView exemplars to VEDB, LVIS, THINGS and ImageNet; the paired test of everyday "
     "scenes against curated photographs; depictions and similarity. Supplemental Figure A8.",
     [("everyday_vs_curated.py", [], {}), ("depictions_similarity_vs_structure.py", [], {}),
      ("figure_similarity_by_category.py", [], {})],
     ["FigA8"], ["analysis/objects/results/main_set_things27/similarity_everyday_vs_curated.csv"]),
    ("04_structure", "Category geometry and domain clustering",
     "RDMs, RDM agreement between datasets and its differences, domain clustering (Δ/SD) overall, by domain and by "
     "format, and the BabyView RDM over all 808 categories. Figures 4 and 5 and Supplemental Figures A13 and A14.",
     [("category_structure.py", [], {}), ("rdm_agreement_differences.py", [], {}), ("clustering_by_format.py", [], {}),
      ("-c", ["import figure_structure as f; f.main(); f.si_domain_bars()   # Fig. 5 and A13a (the exemplar version needs images)"], {}), ("figures_manuscript.py", ["clustering"], {}),
      ("structure_all_categories.py", [], {}), ("structure_by_format.py", [], {})],
     ["Fig4", "Fig5", "FigA13a", "FigA13b", "FigA14"],
     ["analysis/objects/results/crossdataset_renamed_things27_core/rdm_rho_differences.csv"]),
    ("05_children_and_age", "Individual children and age",
     "RDMs of the 18 children with enough data (Supplemental Figure A15), and within-child change with age: one RDM per "
     "child per 3-month window, with a mixed model of age (main criterion, then the looser one).",
     [("individual_children.py", [], {}), ("age_within_child.py", [], {}), ("age_within_child.py", [], AGE75)],
     ["FigA15"], ["analysis/objects/results/development/age_rdm_slopes.csv"]),
    ("06_number_check", "Every number in the manuscript, checked against its table",
     "Each number the text reports is listed in `analysis/objects/results/numbers/text_numbers_spec/` with the table, "
     "row and column it comes from; this notebook checks every one. Put the manuscript's .tex files in `manuscript/` to "
     "also check that each number still appears in the text.",
     [("check_numbers.py", [], {})], [], []),
]


def notebook(name, title, intro, steps, figs, tables):
    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s}

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    cells = [md(f"# {name[:2]}. {title}\n\n{intro}\n\nEach step runs a script in `analysis/objects/` from the tables "
                "in `data/` (it prints what it computes); the figures and a key table are shown at the end.")]
    cells.append(code("import os, subprocess, sys\nfrom pathlib import Path\n\nimport pandas as pd\n"
                      "from IPython.display import Image, display\n\n"
                      "ROOT = Path.cwd().parent            # the working copy code/run builds (code/ + data/)\n"
                      "OBJ = ROOT / 'analysis' / 'objects'\n"
                      "ENV = dict(os.environ, QOV_LABELS='renamed', QOV_CATS='core', QOV_DOMAINS='things27',\n"
                      "           MPLBACKEND='Agg', PYTHONWARNINGS='ignore')\n\n\n"
                      "def step(script, *args, **env):\n"
                      "    r = subprocess.run([sys.executable, script, *args], cwd=OBJ, env=dict(ENV, **env),\n"
                      "                       capture_output=True, text=True)\n"
                      "    out = r.stdout if len(r.stdout) < 8000 else r.stdout[:2000] + '\\n...\\n' + r.stdout[-5000:]\n"
                      "    print(out, r.stderr[-3000:] if r.returncode else '', sep='')\n"
                      "    assert r.returncode == 0, f'{script} failed'"))
    for script, args, env in steps:
        a = "".join(f", {x!r}" for x in args) + "".join(f", {k}={v!r}" for k, v in env.items())
        cells.append(code(f"step({script!r}{a})"))
    for f in figs:
        cells.append(md(f"**{f.replace('Fig', 'Figure ').replace('Figure A', 'Supplemental Figure A')}**"))
        cells.append(code(f"display(Image(filename=str(ROOT / {FINAL[f] + '.png'!r}), width=900))"))
    for t in tables:
        cells.append(code(f"pd.read_csv(ROOT / {t!r}).head(20)"))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


# ---------------------------------------------------------------------------------------------------------- build
def spec_sources(stage: Path) -> set:
    """Every table the number check cites, plus the spec files themselves (new names)."""
    d = stage / "data/analysis/qwen-open-vocab/results/numbers/text_numbers_spec"
    S = pd.concat([pd.read_csv(f) for f in sorted(d.glob("*.csv"))])
    out = {rename_folders(s) for s in S.source.dropna()}
    return out | {rename_folders(f"analysis/qwen-open-vocab/results/numbers/text_numbers_spec/{f.name}") for f in d.glob("*.csv")}


def curate(stage: Path, out: Path, keep: set | None, repo: Path):
    for c in list(out.iterdir()) if out.exists() else []:
        if c.name != ".git":
            shutil.rmtree(c) if c.is_dir() else c.unlink()
    out.mkdir(parents=True, exist_ok=True)
    code, n = out / "code", 0
    for table in (RUN, HELPERS, RESTRICTED):
        for old in table:
            src = stage / "code" / old
            if not src.exists():
                sys.exit(f"missing in stage: {old}")
            dst = code / new_path(old)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(rewrite_text(src.read_text(), src.suffix))
            if src.suffix == ".sh":
                dst.chmod(0o755)
            n += 1
    shutil.copytree(stage / "code" / FONTS, code / rename_folders(FONTS))
    dp = code / "annotation/detection/detection_prompts.py"
    dp.write_text(rewrite_text(detection_prompts(repo), ".py"))
    # notebooks
    nbd = code / "notebooks"
    nbd.mkdir()
    for spec in NOTEBOOKS:
        (nbd / f"{spec[0]}.ipynb").write_text(json.dumps(notebook(*spec), indent=1))
    for d in ("analysis/figures/manuscript_things27", "analysis/figures/response_letter_things27",
              "analysis/objects/figures/manuscript_things27", "manuscript"):
        (code / d).mkdir(parents=True, exist_ok=True); (code / d / ".gitkeep").touch()
    (code / "manuscript" / "README.md").write_text(
        "Put the manuscript's .tex files here (results.tex, methods.tex, supplemental.tex, dataset_table_revision.tex) "
        "and `notebooks/06_number_check.ipynb` also checks that every number still appears in the text.\n")
    # data
    keep_all = None if keep is None else keep | spec_sources(stage)
    nd = 0
    for p in sorted((stage / "data").rglob("*")):
        if not p.is_file():
            continue
        rel = rename_folders(p.relative_to(stage / "data").as_posix())
        if keep_all is not None and rel not in keep_all and p.name not in ("LICENSE", "README.md"):
            continue
        dst = out / "data" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in (".csv", ".txt", ".json", ".md") and p.stat().st_size < 50_000_000:
            dst.write_text(rewrite_text(p.read_text(errors="replace"), p.suffix) if p.suffix == ".md" else
                           SEG_RE.sub(lambda m: SEGMENT[m.group(1)], p.read_text(errors="replace")).replace("out/private/", "out/"))
        else:
            shutil.copy2(p, dst)
        nd += 1
    # capsule files (README, run, environment, metadata, licenses)
    cf = HERE / "capsule_files"
    for p in sorted(cf.rglob("*")):
        if p.is_file():
            d = out / p.relative_to(cf); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d)
    (out / "code" / "run").chmod(0o755)
    (out / "results").mkdir(exist_ok=True); (out / "results" / ".gitkeep").touch()
    print(f"curated: {n} scripts + prompts + {len(NOTEBOOKS)} notebooks in code/, {nd} files in data/ -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep-data", type=Path)
    ap.add_argument("--repo", type=Path, default=HERE.parents[2])
    x = ap.parse_args()
    keep = None if x.keep_data is None else {l.strip() for l in x.keep_data.read_text().splitlines() if l.strip()}
    curate(x.stage, x.out, keep, x.repo)
