# results/derived

Summaries written by `experiments/derive_summaries.py` from the results files of Q1-Q5 and of the tuning step.
They hold the numbers that need more than a single cell or a plain aggregation of a results file (counts under a
condition, censoring-aware medians, maxima of absolute changes). `experiments/make_numbers.py` turns them into
macros of `paper/numbers.tex` with the file, filter and aggregation recorded in `paper/numbers.json`, and
`experiments/check_consistency.py` recomputes every such macro. Run `derive_summaries.py` before
`make_numbers.py` (stage `numbers` of `run_all.sh`).

Every file has filter columns, a `statistic` column and a `value` column; further columns are descriptive.
Reporting splits 1-4 only: split 0 is dropped wherever a source still holds it, except in
`tuning_grid_edges.csv`, which describes the split-0 selection itself, and `q2_k22_tree_svd.csv`, which keeps one
row per split so that the macro filters the splits explicitly.

## Censoring of sign costs

`b95` is the smallest probe size from which at least 95% of 200 random probe orders orient a detector correctly.
It is right-censored when it is missing or equal to the probe pool (the share of correct orientations did not stay
at or above 0.95 before the full pool). Censored detectors count as needing more labels than the pool: medians and
quartiles are order statistics over all detectors (censored ones ranked above every measured one, linear
interpolation as in pandas) and are left empty when they would depend on a censored detector. Ratios to the
bounds use the measured (uncensored) detectors only.

## Files

| File | Source | Rows (filter columns) | Statistics (`value`) |
|---|---|---|---|
| `q1_feature_flips.csv` | `results/q1/feature_auc.csv` | one per tier and feature (`tier`, `feature`) | `strong_flip`: 1 when the univariate AUC, averaged over splits 1-4 per capture, is above 0.6 on one capture and below 0.4 on another; `max_auc`, `min_auc` and the captures attaining them are given alongside |
| `q1_retrain_inversions.csv` | `results/q1/trainsize_rows.csv` | one per retraining variant of the tier-R members (`tier`, `variant`; splits 1-2) | `n_cases`: learner-newcomer pair-split cases (48); `n_inverted`: cases with evaluation AUC below 0.5 |
| `q2_k22_tree_svd.csv` | `results/q2/k22_check.csv` | one per two-member coalition and split (`tier`, `split`, `newcomer`, `coalition`) | `tree_svd_disagree`: 1 when the fit index from spanning-tree signs (`phi_raw`) is below the singular-vector value (`phi_svd`) by more than 1e-9; `phi_drop`: `phi_svd - phi_raw` |
| `q3_sign_cost_summary.csv` | `results/q3_signcost/sign_cost.csv` | `tier` (R, Rnf, H, all), `rate` (natural, 0.01), `kind` (inverted detector: one row per detector-newcomer-split case; all signs: one row per full coalition and split, every member detector with \|u\| >= 0.02 oriented at once) | `n`, `n_censored`, `median_b95`, `q25_b95`, `q75_b95` (censoring as above); for inverted detectors also `median_upper_over_b95` (upper bound 2 log(4/eps)/(p u^2) divided by b95) and `median_b95_over_lower` (b95 divided by the two-point lower bound, detectors with a defined lower bound); column `n` gives the number of units entering each statistic |
| `q5_retrain_resign_summary.csv` | `results/q5/retrain_resign.csv` | `tier` (R), `transition` (reseed, full size; full size -> 5,000 flows; new 5,000-flow sample) | `n_cases` (detector-newcomer-split cases), `n_changed` (orientation changed by the retraining), `n_censored` and `median_b95` (labels to re-orient the changed detectors, censoring as above) |
| `q4_heldout_family_counts.csv` | `results/q4/summary_heldout_family_gaps.csv` | `tier` (R, Rnf, H, all), `budget` (20, 50, 200; `all` for the pair counts) | `n_pairs`: newcomer-family pairs held out of the probe; `n_seen`: pairs whose family some member of the full coalition trained on; `n_gain` / `n_loss`: pairs on which the certified joint head minus the newcomer-only head (full coalition, AUC, mean over the splits in which the family was held out) is above +0.05 / below -0.05; `n_gain_seen`, `n_loss_seen`: the same restricted to seen families |
| `q5_threat_maxabs.csv` | `results/q5/summary_threats.csv` | `condition`, `metric`, `tier`, `system` (`all systems` for the pooled T2 AUC row), `budgets` | `max_abs_delta`: largest absolute change relative to the clean coalition over the listed budgets (T1 AUC and T2 family recall at FPR 1% over b = 20, 50, 200 per system; T2 AUC over all systems and b = 0-200) |
| `tuning_grid_edges.csv` | `results/tuning/split0_choices.json` | one per head-learning system and free setting (`system`, `parameter`) | `at_edge`: 1 when the value selected on split 0 is the smallest or largest value of its grid; `selected` and `grid` alongside |
