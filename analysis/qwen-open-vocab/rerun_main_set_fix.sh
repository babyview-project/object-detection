#!/usr/bin/env bash
# Follow-up to rerun_main_set.sh (2026-11-22): ego_vs_curated.py and the BabyView-VEDB presence tables now use the main set.
set -u
QOV=/home/j7yang/babyview-projects/vss2026/object-detection/analysis/qwen-open-vocab; cd $QOV
E=/data/j7yang/anaconda3/envs/vislearnlabpy/bin; BASEPY=/data/j7yang/anaconda3/bin/python
LOGD=$QOV/out/private/main_set; L=$LOGD/chain_fix.log
export PATH=$E:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg QOV_LABELS=renamed
step() { echo "$(date -Is) $*" >> $L; }
run() { local log=$1; shift; step "start [$log] $*"; if nice -n 19 "$@" >> $LOGD/$log.log 2>&1; then step "ok    [$log] $*"; else step "FAILED [$log] $*"; return 1; fi; }
: > $L
run prep $BASEPY -u build_bv_vedb_nb.py
for D in cdi things27; do
  ( T=""; [ $D = things27 ] && T=_things27; export QOV_DOMAINS=$D QOV_CATS=core
    run ${D}_fix python -u ego_vs_curated.py
    run ${D}_fix jupyter nbconvert --to notebook --execute bv_vedb_analysis.ipynb --ExecutePreprocessor.kernel_name=vislearnlabpy \
        --ExecutePreprocessor.timeout=28800 --output-dir out/private --output bv_vedb_analysis_executed_renamed${T}_core.ipynb
    run ${D}_fix python -u uncertainty_bv_vedb.py ) &
done
wait
for D in cdi things27; do
  export QOV_DOMAINS=$D
  run fig_$D python -u make_manuscript_figures.py long_tail formats similarity rdms clustering age
  run fig_$D python -u make_dinov3_manuscript_figures.py
done
unset QOV_DOMAINS
QOV_DOMAINS=cdi run fig_cdi python -u make_manuscript_figures.py montages
run after $BASEPY -u build_numbers_table.py
step "chain complete; failures: $(grep -c FAILED $L)"
