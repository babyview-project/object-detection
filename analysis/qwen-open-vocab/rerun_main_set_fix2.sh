#!/usr/bin/env bash
# format shares on the main set: crossdataset notebook again, then figures and numbers (after rerun_main_set_fix.sh)
set -u
QOV=/home/j7yang/babyview-projects/vss2026/object-detection/analysis/qwen-open-vocab; cd $QOV
E=/data/j7yang/anaconda3/envs/vislearnlabpy/bin; BASEPY=/data/j7yang/anaconda3/bin/python
LOGD=$QOV/out/private/main_set; L=$LOGD/chain_fix2.log
export PATH=$E:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg QOV_LABELS=renamed
step() { echo "$(date -Is) $*" >> $L; }
run() { local log=$1; shift; step "start [$log] $*"; if nice -n 19 "$@" >> $LOGD/$log.log 2>&1; then step "ok    [$log] $*"; else step "FAILED [$log] $*"; return 1; fi; }
: > $L
run prep $BASEPY -u build_crossdataset_nb.py
for D in cdi things27; do
  ( T=""; [ $D = things27 ] && T=_things27; export QOV_DOMAINS=$D QOV_CATS=core
    run ${D}_fix2 jupyter nbconvert --to notebook --execute crossdataset_analysis.ipynb --ExecutePreprocessor.kernel_name=vislearnlabpy \
        --ExecutePreprocessor.timeout=28800 --output-dir out/private --output crossdataset_analysis_executed_renamed${T}_core.ipynb ) &
done
wait
until grep -q "chain complete" $LOGD/chain_fix.log; do sleep 30; done
for D in cdi things27; do
  export QOV_DOMAINS=$D
  run fig_$D python -u make_manuscript_figures.py long_tail formats similarity rdms clustering age
  run fig_$D python -u make_dinov3_manuscript_figures.py
done
unset QOV_DOMAINS
run after $BASEPY -u build_numbers_table.py
step "chain complete; failures: $(grep -c FAILED $L)"
