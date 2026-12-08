#!/bin/sh
# Pipeline: reproduce every reported number, table and figure from the raw data.
# usage: sh run_all.sh [stage ...]
# stages (in order): data tiers scorers tune grid variants positive heart theory q1 q2 q3 q4 q5 primary stats
#                    figures numbers check
# Hardware used: 2 CPU cores, 7 GB RAM, no GPU; at most two heavy processes at a time.
set -e
cd "${VANE_ROOT:-$(dirname "$0")}"
export OMP_NUM_THREADS=1
# fixed creation date in the PDF metadata written by matplotlib, so regenerated figures are byte-identical
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1796169600}
STAGES=${*:-"data tiers scorers tune grid variants positive heart theory q1 q2 q3 q4 q5 primary stats figures numbers check"}
SPLITS="0 1 2 3 4"          # split 0: tuning and design only; splits 1-4 are reported
MAIN="R Rnf H"              # main tiers (Rnf = tier R without five testbed-fingerprint fields)
VARIANTS="Rc Hc Rt"         # conflicting vectors kept (Rc, Hc); temporal newcomer roles (Rt)
GROUPS_MAIN="vane base deep"
GROUPS_VARIANT=${GROUPS_VARIANT:-"vane base"}   # reduced grid for the variants
py() { nice -n 5 python3 "$@"; }
opt() {  # run a script when it exists: opt path [args]
  if [ -f "$1" ]; then echo "== $*"; py "$@"; else echo "skip $1 (not present)"; fi
}
tiers_with_builder() {  # variants whose data have been built (python3 src/vane_data.py variants)
  for v in $VARIANTS; do if [ -d "data/$v/split0" ]; then printf "%s " "$v"; fi; done
}
for st in $STAGES; do
  echo "######## stage: $st"
  case $st in
    data)     sh scripts/download_data.sh ;;                              # mirrors + SHA-256 check
    tiers)    py src/vane_data.py all                                     # R, H, heart; MANIFEST.json
              py src/vane_data.py variants                                # Rc, Hc (conflicts kept), Rt (temporal)
              py src/vane_data.py similar                                 # Rs: positive control (splits 1-4)
              py scripts/export_roles.py ;;                               # data/roles: row indices of every role
    scorers)  for t in $MAIN $(tiers_with_builder); do for s in $SPLITS; do
                py src/scorers.py $t $s                                   # frozen member and pooled detectors
                py experiments/build_local.py $t $s                       # cross-fitted tree channel
              done; done ;;
    tune)     for p in vane base deep; do py experiments/tune_split0.py run $p; done   # nine settings per system, split 0
              py experiments/tune_split0.py extend                        # one value beyond each selected edge (every system)
              py experiments/tune_split0.py select ;;                     # -> results/tuning/split0_choices.json, split0_extended.json
    grid)     for t in $MAIN; do for s in $SPLITS; do for g in $GROUPS_MAIN; do
                py experiments/run_grid.py $t $s $g
              done; done; done
              py src/store.py ;;                                          # results/store.parquet + results catalogue
    variants) for t in $(tiers_with_builder); do for s in $SPLITS; do for g in $GROUPS_VARIANT; do
                py experiments/run_grid.py $t $s $g
              done; done; done
              py src/store.py ;;
    positive) sh experiments/build_rs.sh                                  # Rs scorers, tree channel, reduced grid + ceilings
              py src/store.py
              py experiments/exp_positive_control.py ;;                   # results/positive_control, fig_positive_control
    heart)    for s in $SPLITS; do                                        # clinical tier (positive controls)
                py src/scorers.py heart $s; py experiments/build_local.py heart $s
                py experiments/run_grid.py heart $s vane
              done ;;
    theory)   opt theory/verify_theory.py ;;
    q1)       opt experiments/exp_q1_inversion.py                         # inversion counts and stability
              opt experiments/exp_q1_trainsize.py                         # member retraining (5,000 vs 30,000 flows)
              opt experiments/exp_q1_attribution.py ;;                    # univariate and permutation attribution
    q2)       opt experiments/exp_q2_covariance.py                        # class vs within-class covariance, certification
              opt experiments/exp_q2_prevalence.py R Rnf                  # prevalence sweep
              opt experiments/exp_q2_zero_label.py                        # orientation of zero-label scores
              opt experiments/exp_q2_factorial.py ;;                      # factorial decomposition
    q3)       opt experiments/exp_sign_cost.py ;;                         # labels to orientation vs Hoeffding and Le Cam
    q4)       sh experiments/exp_q4_run_all.sh                            # held-out families, prevalence x probe design,
                                                                          # label flips, threats T1/T1s/T1c/T2, temporal R
                                                                          # and Rt, summaries and figures (resumable)
              py experiments/verify_q4_fallback.py ;;                     # rows with a store twin equal the store
    q5)       echo "the Q5 runs (label flips, threats) are part of stage q4 (experiments/exp_q4_run_all.sh)" ;;
    primary)  py experiments/build_eval_multiplicity.py                   # pool multiplicity of every R/H newcomer row
              py experiments/exp_primary_metrics.py                       # F1, TPR at FPR 1%/0.1%, weighted AUC per config
              py experiments/exp_operating_point.py R Rnf H Rs             # label-free thresholds from U (resumable)
              py experiments/exp_operating_point.py --summary ;;
    stats)    opt experiments/exp_stats.py                                # t intervals over clusters, primary family (Holm)
              opt experiments/coverage_sim.py
              opt experiments/exp_stats_extra.py                          # sensitivity analyses (results/stats_extra)
              py experiments/exp_identification_power.py                  # Proposition 2 shares, sample size of P1-P6
              opt experiments/exp_synth_main.py ;;                        # synthetic coalitions (tab_synthetic)
    figures)  py experiments/exp_q1_figures.py                            # colour figures (src/palette.py)
              py experiments/exp_q2_figures.py
              py experiments/exp_q4_figures.py
              py scripts/make_figure_index.py ;;                          # results/figures/INDEX.md
    numbers)  py experiments/derive_summaries.py                          # results/derived/ (summaries read by make_numbers)
              py experiments/make_numbers.py                              # paper/numbers.tex (+ numbers.json)
              opt experiments/make_extra_numbers.py                       # paper/numbers_extra.tex and analysis tables
              py scripts/make_compact_tables.py                           # paper/tables/tab_allsystems.tex, tab_ablation.tex
              py scripts/update_readme.py ;;                              # README defaults block from the tuning record
    check)    py experiments/check_consistency.py --no-rebuild --final ;;   # results/repro/consistency_report.txt
    *)        echo "unknown stage $st"; exit 2 ;;
  esac
done
