#!/usr/bin/env bash
# Rerun every main-text analysis on one category set (2026-11-22): the main set, data/included_categories_qwen_core.txt
# (150 = the 182-category cross-dataset core restricted to the crowd-validated categories, outdoor categories removed;
# real objects: 136). Body-part boxes are removed from the frame-level statistics first (build_frame_stats.py).
# See data/README_core_sets.md. Nothing upstream of the category tables is recomputed (stores, embeddings, VEDB adults).
#
#   nohup bash rerun_main_set.sh > /dev/null 2>&1 &      # log: out/private/main_set/chain.log
set -u
R=/home/j7yang/babyview-projects/vss2026/object-detection/analysis
QOV=$R/qwen-open-vocab; ANN=$R/../annotation
E=/data/j7yang/anaconda3/envs/vislearnlabpy/bin
BASEPY=/data/j7yang/anaconda3/bin/python
LOGD=$QOV/out/private/main_set; mkdir -p $LOGD; L=$LOGD/chain.log
export PATH=$E:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg
export QOV_LABELS=renamed

step() { echo "$(date -Is) $*" >> $L; }
run() {   # run <log name> <command...>
  local log=$1; shift; step "start [$log] $*"
  if nice -n 19 "$@" >> $LOGD/$log.log 2>&1; then step "ok    [$log] $*"; else step "FAILED [$log] $*"; return 1; fi
}
nbx() {   # nbx <notebook> <executed name> <log>
  run $3 jupyter nbconvert --to notebook --execute $1.ipynb --ExecutePreprocessor.kernel_name=vislearnlabpy \
      --ExecutePreprocessor.timeout=28800 --output-dir out/private --output $2
}

domain_chain() {   # $1 = cdi | things27
  local D=$1 T=""; [ $D = things27 ] && T=_things27
  export QOV_DOMAINS=$D QOV_CATS=core
  cd $QOV
  ( nbx crossdataset_analysis crossdataset_analysis_executed_renamed${T}_core.ipynb ${D}_cross
    run ${D}_cross python -u ego_vs_curated.py
    run ${D}_cross python -u build_blur_control.py analyze
    run ${D}_cross python -u analyze_background_control.py
    run ${D}_cross $BASEPY -u analyze_background_crossdataset.py
    QOV_MIN_N=5 run ${D}_cross $BASEPY -u analyze_background_crossdataset.py
    run ${D}_cross python -u things_readout_check.py --analyze-only
    run ${D}_cross $BASEPY -u mapping_review.py --sens ) &
  ( nbx bv_vedb_analysis bv_vedb_analysis_executed_renamed${T}_core.ipynb ${D}_bvvedb
    run ${D}_bvvedb python -u uncertainty_bv_vedb.py ) &
  ( run ${D}_bg python -u background_rdm_structure.py
    [ $D = cdi ] && run ${D}_bg python -u scene_within_child_density.py ) &
  ( run ${D}_controls python -u controls_analysis.py --sections cooc geom size count perm prev things ) &
  ( run ${D}_main python -u main_set.py ) &
  wait
  run ${D}_controls python -u controls_figures.py
  step "== $D chain done"
}

: > $L
step "start: main-set rerun ($(grep -c . $R/../data/included_categories_qwen_core.txt) categories)"
cd $QOV; unset QOV_DOMAINS QOV_CATS
run prep python -u build_frame_stats.py                         # frame-level statistics without body parts
[ -d out/private/bv_vedb_renamed_things27 ] && cp out/private/bv_vedb_renamed/frames.csv.gz out/private/bv_vedb_renamed_things27/
run prep python -u build_things27_domains.py
run prep python -u make_things27_inputs.py                       # THINGS-27 domains of the main set -> categories.csv
QOV_DOMAINS=things27 run prep python -u build_crossdataset_tables.py
cp out/crossdataset_renamed/format_by_category.csv out/crossdataset_renamed_things27/
run prep $BASEPY -u build_crossdataset_nb.py
run prep $BASEPY -u build_bv_vedb_nb.py
grep -q "FAILED \[prep\]" $L && { step "stopped: prep failed"; exit 1; }
domain_chain cdi &
domain_chain things27 &
wait
cd $QOV; unset QOV_DOMAINS QOV_CATS
run after $BASEPY -u results_todos.py
(cd $ANN/domain_review && run after $BASEPY -u domain_review_sens.py)
run after $BASEPY -u -c "import development_within_child as W; T, U = W.size_by_category(); T.to_csv(W.RES / 'dev_size_by_category.csv', index=False); U.to_csv(W.RES / 'dev_size_summary.csv', index=False)"
for D in cdi things27; do                                         # figures (each writes the table it plots)
  export QOV_DOMAINS=$D
  run fig_$D python -u make_manuscript_figures.py validation long_tail formats similarity rdms clustering age
  run fig_$D python -u make_dinov3_manuscript_figures.py
  run fig_$D python -u make_revision_fig7_fig8.py
  run fig_$D python -u make_pipeline_figure.py
done
unset QOV_DOMAINS
QOV_DOMAINS=cdi run fig_cdi python -u make_manuscript_figures.py montages
run after python -u crowd_precision_figure.py
run after $BASEPY -u build_numbers_table.py
run after $BASEPY -u figure_data_guide.py
step "chain complete; failures: $(grep -c FAILED $L)"
