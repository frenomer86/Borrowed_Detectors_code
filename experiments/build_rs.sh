#!/bin/sh
# Positive control (tier Rs): member and pooled scorers, cross-fitted tree channel and the reduced grid for
# splits 1-4 (no split 0: every system uses the frozen split-0 tuning).  Each step skips finished work, so
# the script can be rerun after an interruption.  usage: sh experiments/build_rs.sh
cd "${VANE_ROOT:-$(dirname "$0")/..}" || exit 1
export OMP_NUM_THREADS=1
for s in 1 2 3 4; do
  nice -n 5 python3 src/scorers.py Rs $s || exit 1
  nice -n 5 python3 experiments/build_local.py Rs $s || exit 1
done
for s in 1 2 3 4; do
  nice -n 5 python3 experiments/run_grid.py Rs $s reduced || exit 1
done
echo "build_rs done"
