#!/usr/bin/env bash
# 2026-11-23: hands / faces dropped from the frame-measure lists (body parts excluded); rerun the bv_vedb notebook
# and its uncertainty script for both domain schemes, then the figures that read them.
set -u
R=/home/j7yang/babyview-projects/vss2026/object-detection/analysis
QOV=$R/qwen-open-vocab; E=/data/j7yang/anaconda3/envs/vislearnlabpy/bin; BASEPY=/data/j7yang/anaconda3/bin/python
LOGD=$QOV/out/private/main_set; L=$LOGD/chain_fix3.log
export PATH=$E:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg QOV_LABELS=renamed QOV_CATS=core
step() { echo "$(date -Is) $*" >> $L; }
run() { local log=$1; shift; step "start [$log] $*"; if nice -n 19 "$@" >> $LOGD/$log.log 2>&1; then step "ok    [$log] $*"; else step "FAILED [$log] $*"; fi; }
cd $QOV
run prep $BASEPY -u build_bv_vedb_nb.py
for D in cdi things27; do
  T=""; [ $D = things27 ] && T=_things27
  ( export QOV_DOMAINS=$D
    run fix3_$D jupyter nbconvert --to notebook --execute bv_vedb_analysis.ipynb --ExecutePreprocessor.kernel_name=vislearnlabpy \
        --ExecutePreprocessor.timeout=28800 --output-dir out/private --output bv_vedb_analysis_executed_renamed${T}_core.ipynb
    run fix3_$D python -u uncertainty_bv_vedb.py ) &
done
wait
step "fix3 chain complete"
