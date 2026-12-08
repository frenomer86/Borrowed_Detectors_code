#!/bin/sh
# Realism and threat runs (one process at a time), after results/tuning/split0_choices.json exists.
# Every script is resumable (finished units are skipped), so this file can simply be started again after an
# interruption.  To recompute from scratch, delete the CSVs under results/q4 and results/q5 first
# (retrain_resign.csv belongs to exp_q1_trainsize.py and is not touched here).
cd "${VANE_ROOT:-$(dirname "$0")/..}"
export OMP_NUM_THREADS=1
for t in R Rnf H; do nice -n 5 python3 experiments/exp_q4_heldout.py $t >> logs/q4_heldout_$t.log 2>&1 || exit 1; done
for t in R H; do nice -n 5 python3 experiments/exp_q4_prevalence.py $t >> logs/q4_prev_$t.log 2>&1 || exit 1; done
nice -n 5 python3 experiments/exp_q5_flips.py >> logs/q5_flips.log 2>&1 || exit 1
nice -n 5 python3 experiments/exp_q5_threats.py >> logs/q5_threats.log 2>&1 || exit 1
nice -n 5 python3 experiments/exp_q4_temporal.py R >> logs/q4_temporal_R.log 2>&1 || exit 1
if [ -f cache/Rt/split4/scores.npz ]; then nice -n 5 python3 experiments/exp_q4_temporal.py Rt >> logs/q4_temporal_Rt.log 2>&1 || exit 1; fi
nice -n 5 python3 experiments/exp_q4_summary.py > logs/q4_summary.log 2>&1 || exit 1
nice -n 5 python3 experiments/exp_q4_figures.py >> logs/q4_summary.log 2>&1 || exit 1
echo done > logs/q4_run_all.done
