#!/usr/bin/env bash
# Frame prevalence over ALL sampled frames (2026-11-23; build_frames_total.py), then every result that uses it, for both
# domain schemes. Waits for rerun_things27_review.sh to finish first.
#   nohup bash rerun_prevalence_denominator.sh > /dev/null 2>&1 &     # log: out/private/main_set/chain_prevalence.log
set -u
QOV=/home/j7yang/babyview-projects/vss2026/object-detection/analysis/qwen-open-vocab; cd $QOV
E=/data/j7yang/anaconda3/envs/vislearnlabpy/bin; BASEPY=/data/j7yang/anaconda3/bin/python
LOGD=$QOV/out/private/main_set; L=$LOGD/chain_prevalence.log
export PATH=$E:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg QOV_LABELS=renamed
step() { echo "$(date -Is) $*" >> $L; }
run() { local log=$1; shift; step "start [$log] $*"; if nice -n 19 "$@" >> $LOGD/$log.log 2>&1; then step "ok    [$log] $*"; else step "FAILED [$log] $*"; return 1; fi; }
: > $L
until grep -q "chain complete" $LOGD/chain_things27_review.log 2>/dev/null; do sleep 30; done
step "start: prevalence over all sampled frames"
run prev python -u build_frames_total.py
for D in cdi things27; do
  ( export QOV_DOMAINS=$D QOV_CATS=core
    run prev_$D python -u main_set.py
    run prev_$D python -u controls_analysis.py --sections prev
    run prev_$D python -u controls_figures.py
    run prev_$D python -u make_manuscript_figures.py long_tail
    run prev_$D python -u make_main_figures.py ) &
done
wait
unset QOV_DOMAINS QOV_CATS
run after $BASEPY -u build_numbers_table.py
run after $BASEPY -u figure_data_guide.py
step "chain complete; failures: $(grep -c FAILED $L)"
