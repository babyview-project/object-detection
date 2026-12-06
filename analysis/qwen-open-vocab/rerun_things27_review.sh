#!/usr/bin/env bash
# THINGS-27 rerun after the domain review (2026-11-23): build_things27_domains.py now applies the final decisions in
# annotation/domain_review/domain_decisions.csv (10 main-set categories change domain: board, cloth, hammer, knife,
# pan, paper towel, tent, umbrella -> tool; keyboard -> electronic device; shopping cart -> vehicle). Only the
# THINGS-27 chain of rerun_main_set.sh is rerun; CDI results are unchanged.
#
#   nohup bash rerun_things27_review.sh > /dev/null 2>&1 &      # log: out/private/main_set/chain_things27_review.log
set -u
R=/home/j7yang/babyview-projects/vss2026/object-detection/analysis
QOV=$R/qwen-open-vocab; ANN=$R/../annotation
E=/data/j7yang/anaconda3/envs/vislearnlabpy/bin; BASEPY=/data/j7yang/anaconda3/bin/python
LOGD=$QOV/out/private/main_set; L=$LOGD/chain_things27_review.log
export PATH=$E:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg
export QOV_LABELS=renamed
step() { echo "$(date -Is) $*" >> $L; }
run() { local log=$1; shift; step "start [$log] $*"
  if nice -n 19 "$@" >> $LOGD/$log.log 2>&1; then step "ok    [$log] $*"; else step "FAILED [$log] $*"; return 1; fi; }
nbx() { run $3 jupyter nbconvert --to notebook --execute $1.ipynb --ExecutePreprocessor.kernel_name=vislearnlabpy \
      --ExecutePreprocessor.timeout=28800 --output-dir out/private --output $2; }
: > $L
step "start: THINGS-27 rerun after the domain review"
cd $QOV; unset QOV_DOMAINS QOV_CATS
run prep python -u build_things27_domains.py
run prep python -u make_things27_inputs.py
QOV_DOMAINS=things27 run prep python -u build_crossdataset_tables.py
cp out/crossdataset_renamed/format_by_category.csv out/crossdataset_renamed_things27/
grep -q "FAILED \[prep\]" $L && { step "stopped: prep failed"; exit 1; }
export QOV_DOMAINS=things27 QOV_CATS=core
( nbx crossdataset_analysis crossdataset_analysis_executed_renamed_things27_core.ipynb t27_cross
  run t27_cross python -u ego_vs_curated.py
  run t27_cross python -u build_blur_control.py analyze
  run t27_cross python -u analyze_background_control.py
  run t27_cross python -u things_readout_check.py --analyze-only
  run t27_cross $BASEPY -u mapping_review.py --sens ) &
( nbx bv_vedb_analysis bv_vedb_analysis_executed_renamed_things27_core.ipynb t27_bvvedb
  run t27_bvvedb python -u uncertainty_bv_vedb.py ) &
( run t27_bg python -u background_rdm_structure.py ) &
( run t27_controls python -u controls_analysis.py --sections cooc geom size count perm prev things ) &
( run t27_main python -u main_set.py ) &
wait
run t27_controls python -u controls_figures.py
unset QOV_DOMAINS QOV_CATS
run after $BASEPY -u results_todos.py
(cd $ANN/domain_review && run after $BASEPY -u domain_review_sens.py)
export QOV_DOMAINS=things27 QOV_CATS=core
run fig_things27 python -u make_manuscript_figures.py validation long_tail formats similarity rdms clustering age
run fig_things27 python -u make_dinov3_manuscript_figures.py
run fig_things27 python -u make_revision_fig7_fig8.py
run fig_things27 python -u make_main_figures.py
run fig_things27 python -u background_rdm_structure.py --replot
run fig_things27 python -u make_fig1.py
unset QOV_DOMAINS QOV_CATS
run after $BASEPY -u build_numbers_table.py
run after $BASEPY -u figure_data_guide.py
step "chain complete; failures: $(grep -c FAILED $L)"
