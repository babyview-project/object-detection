#!/usr/bin/env bash
# Reproduce the revision's statistics, data figures and reported numbers from the shared tables.
#   bash run.sh            # everything (about 5 min on 4 cores)
#   bash run.sh numbers    # only check every reported number against the result tables
set -euo pipefail
cd "$(dirname "$0")/analysis/qwen-open-vocab"
export QOV_LABELS=renamed QOV_CATS=core QOV_DOMAINS=things27 MPLBACKEND=Agg PYTHONWARNINGS=ignore
PY=${PYTHON:-python}
mkdir -p ../manuscript-2026/revision_private/manuscript_revision/figures_things27 ../manuscript-2026/revision_private/figures_things27
step() { echo; echo "== $*"; }
if [ "${1:-all}" != numbers ]; then
  step "1. statistics from the category means (similarity, prevalence, long tail; RDMs and domain clustering)"
  $PY main_set.py
  $PY structure_150.py
  step "2. data figures (all in analysis/manuscript-2026/revision_private/manuscript_revision/figures_things27/)"
  $PY make_main_figures.py                    # Fig 2 (exemplar tiles gray), Supplemental Figs A3, A4
  $PY make_similarity_by_category.py          # Supplemental Fig A9
  $PY -c "import fig4_structure as f; f.main(); f.si_domain_bars()"   # Fig 5 A, C, D; Supplemental Fig A11A
  $PY make_manuscript_figures.py validation long_tail clustering     # Supplemental Figs A1, A11B
  $PY crowd_precision_figure.py               # Supplemental Fig A2
  $PY make_revision_fig7_fig8.py              # Supplemental Figs A7, A13
  $PY fig4_breadth.py                         # SI 1.6: clustering on the 592 categories (all, real only, depicted only)
  $PY si_rdm_all_categories.py                # Fig 4 (all 828 categories)
  $PY si_rdm_all_categories.py --depicted     # Supplemental Fig A12 (depicted only, 592 categories)
fi
step "3. every number the manuscript prints, checked against its result table"
$PY text_numbers.py
