# Borrowed Detectors on a New Network: Orientation, Identifiability and the Measured Value of Collaboration in Collaborative Intrusion Detection

Software, data protocol and complete results for the article of the same title (submitted to *Future Generation
Computer Systems*). Every number, table and figure of the article is regenerated from the files in this repository,
and every result upstream of them is rebuilt from the public datasets with `run_all.sh`.

## Repository layout

| Folder | Content |
|---|---|
| `src/` | data builders, member detectors, the systems compared, statistics, results store |
| `experiments/` | one script per experiment (Q1-Q5, positive controls, operating points, statistics, figures, macros, consistency check) |
| `scripts/` | data download, role export, compact tables, figure index, README defaults |
| `theory/` | numerical checks of the identities and bounds of Section 3 and the appendix |
| `tests/` | unit tests (`python3 -m pytest -q tests/`) |
| `data/` | `MANIFEST.json` (SHA-256 of every raw file and every role index), feature lists, `roles/*.npz` (row indices of every split) |
| `results/` | every results file (CSV), the grid files and the results store, the PDF figures with `CAPTIONS.md` and `INDEX.md`, the theory checks |
| `paper/` | generated outputs the article inputs: `numbers.tex` (one macro per number quoted in the text, provenance in `numbers.json`) and `tables/*.tex` |

## What the study does

A network that joins a collaborative intrusion-detection coalition receives frozen detectors trained by the
other members on their own traffic. The study is an evaluation with theory, not a method paper. It asks five
questions and answers each with a dedicated experiment:

| Question | Experiments | Outputs |
|---|---|---|
| Q1. How often and why are borrowed detectors inverted (rank the newcomer's attacks below its benign flows)? | `exp_q1_inversion.py`, `exp_q1_trainsize.py`, `exp_q1_attribution.py` | `results/q1/` |
| Q2. What can the newcomer recover from unlabelled traffic? | `exp_q2_covariance.py`, `exp_q2_prevalence.py`, `exp_q2_zero_label.py`, `exp_q2_factorial.py` | `results/q2/` |
| Q3. What do labels buy, and does borrowing add value over the newcomer's own few-label model? | `run_grid.py` (main grid), `exp_sign_cost.py`, `exp_stats.py` | `results/grid/`, `results/store.parquet`, `results/q3_signcost/`, `results/stats/` |
| Q4. Where could borrowing help (held-out attack families, temporal drift, attack-free probes, low prevalence and probe design)? | `exp_q4_*.py` | `results/q4/` |
| Q5. Robustness to wrong probe labels, an inverted member (on every flow, or selectively on the newcomer's flows only, alone or with a second colluding member) and a backdoored member | `exp_q5_*.py` | `results/q5/` |

Systems are grouped as in the manuscript: coalition-only systems that keep the members' orientation (native
fusion, pooled detector, importance weighting, CORAL, DANN, MDAN, multi-source SHOT-IM, SML, SUMMA),
coalition-only systems oriented by probe labels (probe flip, probe-AUC weights, SUMMA + probe sign),
newcomer-only systems (newcomer-only head, Isolation Forest, local tree only) and joint heads that combine
borrowed and local channels (matched control, certified joint head, sign-constrained joint head, HTL with all
channels, SNI-CIDS as published and with local channels, pooled fine-tuning, DANN fine-tuned, FedAvg with a
personal head). The *certified joint head* is the default configuration of `src/vane.py` (named VANE in the
software and in the results store, `system == "VANE"`); it is one of the systems
studied, not a contribution of the paper. Its ablations appear in the store as `VANE <ablation>`.

## Hardware and software

All results were produced on 2 CPU cores with 7 GB of RAM and no GPU, with Python 3.13.18 and the exact
package versions in `requirements.txt` (PyTorch is the CPU wheel); at most two heavy processes ran at a time.
Every heavy step runs with `OMP_NUM_THREADS=1`.

```
pip install -r requirements.txt            # torch: --index-url https://download.pytorch.org/whl/cpu
sh run_all.sh                               # every stage in order
```

## Data

**Sources.** All corpora are public. The files are fetched from third-party mirrors on the Hugging Face Hub and
from the UCI repository by `scripts/download_data.sh`:

| Corpus | Mirror | Official record |
|---|---|---|
| NF-UNSW-NB15-v3, NF-BoT-IoT-v3, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3 | `keys-i/netFlow` (parquet conversion of the UQ release) | University of Queensland, DOIs 10.48610/6E0EDA1, 10.48610/73C4EBC, 10.48610/44D7C5E, 10.48610/ECE9B83 |
| NSL-KDD (KDDTrain+, KDDTest+) | `Mireu-Lab/NSL-KDD` (`Archives/KDD.zip`) | University of New Brunswick |
| UNSW-NB15 training and testing partitions | `Mireu-Lab/UNSW-NB15` | UNSW Canberra |
| CIC-IDS2017 (MachineLearningCVE files) | `c01dsnap/CIC-IDS2017` | University of New Brunswick |
| Heart disease, four hospitals (cross-domain check) | UCI repository, `processed.*.data` | UCI Machine Learning Repository |

Because the mirrors are not the publishers' own servers, the SHA-256 digest of every file used was recorded at
download time in `data/MANIFEST.json`, and `scripts/download_data.sh` verifies each downloaded file against it
(a mismatch stops the script). The NetFlow-v3 mirror states that the BagIt payload checksums of the four UQ
packages passed before conversion. Files obtained directly from the publishers are distributed as CSV and do
not match these digests; the builder reads the mirror formats.

**Data variants** (built by `python3 src/vane_data.py all`, `python3 src/vane_data.py variants` and
`python3 src/vane_data.py similar`):

* **R**: four captures in the NetFlow-v3 rendering, 46 shared features after removing addresses, ports and
  absolute timestamps.
* **Rnf**: tier R without MIN_TTL, MAX_TTL, TCP_WIN_MAX_IN, TCP_WIN_MAX_OUT and DNS_TTL_ANSWER (41 features),
  fields that can act as testbed fingerprints; it reads the tier-R files (`DATA_DIR` in `src/scorers.py`).
* **H**: NSL-KDD, UNSW-NB15 (Argus and Bro features), ToN-IoT (coarse fields of the same NetFlow-v3 records as
  tier R) and CIC-IDS2017, six coarse volume features. Tier H shares the UNSW-NB15 and ToN-IoT captures with
  tier R, and three tier-R captures come from the UNSW Canberra range, so the tiers are analysed separately.
* **Rc, Hc**: as R and H but with conflicting vectors kept: copies of the same (vector, label) pair are collapsed
  to one row and every distinct pair is kept, so a vector may appear once per label. The manifest separates
  flows removed as exact duplicates from flows that sit in vectors occurring with both labels.
* **Rt**: tier R with time-ordered newcomer roles: unlabelled sample and probe pool from the earliest 60% of
  the newcomer's trimmed time range, evaluation from the latest 40%; member roles unchanged.
* **Rs** (positive control, similar networks): the deduplicated tier-R pools of NF-UNSW-NB15-v3 and
  NF-ToN-IoT-v3 (the same rows that tier R's `idx_*` arrays index) are each split, for every reported split s,
  into four random parts stratified by label and attack family (`numpy.random.default_rng(1000 + s)`); the parts
  are the corpora `UNSW_P1`-`UNSW_P4` and `TON_P1`-`TON_P4`. Every part holds all five roles at the tier-R attack
  rates of its capture and plays the newcomer once; its coalitions are the 7 non-empty subsets of the other three
  parts of the same capture (56 configurations per split; parts of different captures never meet). Four parts do
  not fit the standard role sizes, so every role size, the probe pool included, is scaled by one factor per
  capture (0.69 for UNSW: 20,700 / 6,900 / 13,800 / 3,450 / 13,800 flows in train / hold / unl / probe / eval;
  0.15 for TON: 4,500 / 1,500 / 3,000 / 750 / 3,000). Splits 1-4 only (every system uses the frozen split-0
  settings). No feature vector of a newcomer part's unl, probe or eval role occurs in its members' train or hold
  roles (checked by row hashes for every split and logged in `data/MANIFEST.json`, `protocol.similar_Rs`).
  Statistics: the newcomer part is the unit within a capture (t interval on its four part means, df = 3); across
  the two captures only the mean of the capture means and their range are reported.
* **heart**: cross-domain clinical check of the positive controls.

In R and H, exact duplicate feature vectors are removed within each corpus before partitioning, and vectors
that occur with both labels are dropped with all their copies.

**Non-finite values.** Two NetFlow-v3 rate fields (SRC_TO_DST_SECOND_BYTES and DST_TO_SRC_SECOND_BYTES)
overflow float32 in the source files. On loading, `sanitize` in `src/scorers.py` clips every feature to
+-1e15 (positive and negative infinity become +-1e15) and sets NaN to 0, for every tier except the heart
check, whose missing clinical values are kept as NaN (trees handle them; the perceptron imputes the median of
the member's training role). When tier H is built, CIC-IDS2017 rows with non-finite or negative values are
dropped; their number is recorded in the manifest (`dropped_nonfinite_or_negative`).

**Protocol.** Five splits with `seed = 1000 + split`, disjoint roles per corpus (member roles: training and
hold-out; newcomer roles: unlabelled sample, probe pool, evaluation). Member roles have attack rates clipped to
[0.2, 0.8]; newcomer roles keep the natural attack rate clipped to [0.05, 0.5] (NSL-KDD uses its deduplicated
rate because the published rate is infeasible after deduplication). The probe pool holds 5,000 flows in a fixed
random order; the probe of budget b is its first b flows, so probes are nested and shared by every system.
Budgets: b in {0, 10, 20, 50, 100, 200, 500}. **Split 0 is used only for tuning and design decisions; splits 1-4
are reported.**

## Equal tuning and current defaults

Every head-learning system receives the same nine-setting grid on split 0 (Isolation Forest three settings),
selected by mean AUC over b in {10, 20, 50, 100, 200} with tiers R and H pooled, and frozen for every variant
and split (`experiments/tune_split0.py`). The "best published integration method" of the primary family is
fixed on split 0 by the same script, on the nine-setting grids. In a second step, every head-learning system received one further value beyond each selected edge of its grid
(`tune_split0.py extend`, same selection rule on the union; the hold-out weight 0 of SNI-CIDS is the bound of its
domain); pooled fine-tuning and DANN fine-tuned, whose first-step picks were again at the corner, received a second
step. The newcomer-only head, the matched control, pooled fine-tuning, the local tree, the Isolation Forest and DANN
fine-tuned moved to their extended-grid picks, which are now frozen and were rerun on every tier that carries them
(`experiments/rerun_system.py`); the method of P5 and P6 stays the nine-setting choice, and the method that the same
rule picks with the extended settings is recorded beside it (`results/tuning/split0_extended.json`,
`paper/tables/tab_tuning_extended.tex`).
The block below is written by `python3 scripts/update_readme.py` from
`results/tuning/split0_choices.json` and `src/vane.py`; the final consistency check fails when it is stale.

<!-- defaults:start -->

Settings selected on split 0 (tiers R and H pooled, mean AUC over b in {10, 20, 50, 100, 200}) by `experiments/tune_split0.py`, read from `results/tuning/split0_choices.json` and frozen for every variant and split:

| System | Selected setting |
|---|---|
| Newcomer-only head | lam_x=80, lam_loc=0.25 (split-0 mean AUC 0.851) |
| Certified joint head | lam_x=5, lam_dir=20 (split-0 mean AUC 0.823) |
| Sign-constrained joint head | lam_x=5, lam_dir=20 (split-0 mean AUC 0.823) |
| Matched control (all channels, no polarity) | lam=16, mult=1 (split-0 mean AUC 0.820) |
| HTL, all channels | lam_x=1, lam_s=0.25 (split-0 mean AUC 0.809) |
| SNI-CIDS as published | ridge=0.1, hold_w=0 (split-0 mean AUC 0.688) |
| SNI-CIDS + local channels | ridge=1, hold_w=0 (split-0 mean AUC 0.818) |
| Pooled fine-tuning | n_add=400, lr=0.2 (split-0 mean AUC 0.819) |
| Local tree only | depth=4, trees=600 (split-0 mean AUC 0.779) |
| Isolation Forest | max_samples=64 (split-0 mean AUC 0.744) |
| DANN fine-tuned | w_probe=16, epochs=160 (split-0 mean AUC 0.812) |
| FedAvg + personal head | lam=0.1, shrink=0.5 (split-0 mean AUC 0.795) |

Best published integration method at b = 20 on split 0 (primary comparisons P5 and P6): SNI-CIDS + local channels.

Defaults of the certified joint head (`src/vane.py`, `DEFAULTS`; the tuned values above override them where they differ):

```
head=gated
transform=rank
sync=True
prior=True
gate=True
pooled=True
local=True
lin=True
sign=False
nonneg_scorers=False
lam_int=0.01
lam_scale=0.5
lam_dir=20
lam_loc=1
lam_x=5
phi0=0.5
fr_max=0.1
tetrad_rel=0.25
n_boot=100
```

<!-- defaults:end -->

## Statistics

Tiers are analysed separately. Unit = newcomer-split mean over coalitions; cluster = newcomer (one capture
within a tier); tier-level 95% interval = t interval on the four cluster means (df = 3); cells with fewer than
three clusters are reported as not estimable. Six pre-specified primary comparisons (joint head minus
newcomer-only head) are tested one-sided with Holm's adjustment; everything else is descriptive
(`experiments/exp_stats.py`, `src/stats.py`; coverage study `experiments/coverage_sim.py`). The positive
control (tier Rs) never enters the primary family: its newcomers are parts of two captures, so the cluster is the
capture and the newcomer part is the unit within it (`stats.capture_summary`; per-capture t interval on four part
means, df = 3; across captures the mean of the two capture means and their range, never a t interval).

## One command per stage

`sh run_all.sh` runs every stage in order; `sh run_all.sh <stage> ...` runs selected stages.

| Stage | Command(s) | Output |
|---|---|---|
| data | `sh scripts/download_data.sh [RAW_DIR]` | raw files in `RAW_DIR`, else `$VANE_RAW`, else `<repository>/data_raw` (the default of `src/vane_data.py`, which also honours `VANE_RAW` and `VANE_ROOT`), SHA-256 verified |
| tiers | `python3 src/vane_data.py all`; `python3 src/vane_data.py variants`; `python3 src/vane_data.py similar` | `data/{R,H,Rc,Hc,Rt,Rs,heart}/`, `data/MANIFEST.json` |
| roles | `python3 scripts/export_roles.py` (`--check` verifies) | `data/roles/<tier>_split<s>.npz`: int32 row indices of every role of every corpus (members' train/hold, newcomer's unl/probe in probe order/eval; Rnf uses R), what they index and their SHA-256 in `data/MANIFEST.json` (`roles`); stored in this repository |
| scorers | `python3 src/scorers.py TIER SPLIT`; `python3 experiments/build_local.py TIER SPLIT` | `cache/{tier}/split{s}/` (frozen member and pooled detectors, cross-fitted tree channel) |
| tune | `python3 experiments/tune_split0.py run {vane,base,deep}`; `python3 experiments/tune_split0.py extend [--tag=NAME] [SYSTEM ...]` (one value beyond every selected edge, two steps for pooled and DANN fine-tuning; resumable; disjoint system lists with different tags may run in parallel); `python3 experiments/tune_split0.py select` | `results/tuning/split0_rows_*.csv`, `split0_choices.json`, `split0_extended.json`, `paper/tables/tab_tuning.tex`, `tab_tuning_extended.tex` |
| rerun one system | `python3 experiments/rerun_system.py "SYSTEM[;SYSTEM...]" [TIER ...]` (drops the systems' grid rows and reruns it with the current frozen setting; resumable through `logs/rerun_<system>.state`); then `python3 src/store.py` | updated `results/grid/*.parquet` |
| grid | `python3 experiments/run_grid.py TIER SPLIT {vane,base,deep}` for R, Rnf, H; `python3 src/store.py` | `results/grid/*.parquet`, `results/store.parquet`, `results/repro/results_catalog.csv` |
| variants | `run_grid.py` for Rc, Hc, Rt (groups in `GROUPS_VARIANT`, default `vane base`) | reduced grids in the store |
| positive | `sh experiments/build_rs.sh` (scorers, tree channel and `run_grid.py Rs SPLIT reduced` with ceilings, splits 1-4; resumable); `python3 src/store.py`; `python3 experiments/exp_positive_control.py` | Rs rows in the store, `results/positive_control/`, `results/figures/fig_positive_control.pdf`; `exp_stats.py` adds `results/stats/borrowing_rs.csv` |
| heart | scorers, tree channel and `run_grid.py heart SPLIT vane` | clinical rows in the store |
| theory | `python3 theory/verify_theory.py` | `results/theory_checks/` |
| unit tests | `python3 -m pytest -q tests/` | eight assertion-based checks of the rank identity, synchronisation, the K2,2 fit index, bounded logistic fits, Platt orientation and the newcomer-only zero-label path |
| q1 | `exp_q1_inversion.py`, `exp_q1_trainsize.py`, `exp_q1_attribution.py` | `results/q1/` |
| q2 | `exp_q2_covariance.py`, `exp_q2_prevalence.py R Rnf`, `exp_q2_zero_label.py`, `exp_q2_factorial.py` | `results/q2/` |
| q3 | `exp_sign_cost.py` | `results/q3_signcost/` |
| q4, q5 | `sh experiments/exp_q4_run_all.sh` (held-out families R, Rnf, H; prevalence and probe design R, H; label flips; threats T1, T1s, T1c, T2 on R and H and T1, T1s, T1c on the positive-control tier Rs; temporal R and Rt; then `exp_q4_summary.py` and `exp_q4_figures.py`; every script is resumable and skips finished units; `python3 experiments/exp_q4_common.py drop SYSTEM ...` deletes a system's rows so that only it is recomputed); `python3 experiments/verify_q4_fallback.py` (rows with a twin in the store equal it; the newcomer-only head never prints the certified head's fallback) | `results/q4/`, `results/q5/`, `results/q4/verify_fallback.csv`, `fig_heldout_family`, `fig_temporal`, `fig_prevalence_probe`, `fig_label_flips`, `fig_threats` |
| primary metrics | `python3 experiments/build_eval_multiplicity.py` (pool multiplicity of every R/H newcomer row, rebuilt from the raw pools and checked against the stored roles); `python3 experiments/exp_primary_metrics.py` (seven systems of the primary comparisons, every configuration, splits 1-4, R, Rnf, H: AUC checked against the store, F1, TPR at FPR 1% and 0.1%, multiplicity-weighted AUC and F1, probe case; resumable) | `cache/mult/`, `results/primary_metrics/eval_multiplicity.csv`, `results/primary_metrics/rows.csv` |
| operating point | `python3 experiments/exp_operating_point.py TIER ...` (R, Rnf, H, Rs; resumable; the six heads of the primary comparisons and the two newcomer-fallback joint heads score U and the evaluation flows with one fitted model; evaluation AUC checked against the store; label-free thresholds at the 99th and 99.9th percentile of the U scores and at the (1 - probe prevalence) quantile); `python3 experiments/exp_operating_point.py --summary` | `results/operating_point/rows_<tier>.csv`, `rows.csv`, `summary.csv` |
| stats | `exp_stats.py`, `coverage_sim.py`, `exp_sensitivity.py`, `exp_synth_main.py` (each also has a `--tables` mode that rewrites its table from the saved CSV) | `results/stats/`, `paper/tables/tab_*.tex` |
| stats, sensitivity analyses | `python3 experiments/exp_stats_extra.py` (after `exp_stats.py` and `coverage_sim.py`; reads results only: fallback versions of P1-P6 and of every joint-head contrast, minimum detectable differences, calibrated upper bounds, the secondary Holm family, post hoc published methods, F1 and, when `results/primary_metrics/rows.csv` exists, its operating-point metrics, the normal approximation to the label cost, upper bounds calibrated at the estimated variance components, the cells in which a joint head leads, contrasts by coalition size, sign correction without the newcomer's channels, the positive control by capture, the resemblance statistic from the scorer cache and probe labels with the onboarding protocols, and, when `results/operating_point/rows.csv` exists, operating-point contrasts; rerun after the store, the tuning record or either rows file changes); macros by `experiments/make_numbers_stats.py`, called from `make_numbers.py` | `results/stats_extra/`, `paper/tables/tab_{fallback,mde,secondary,published,f1,calibration,leads,coalition_size,protocol,operating}.tex`, `paper/macro_notes/new_macros_stats.md` |
| partial identification, sample size | `python3 experiments/exp_identification_power.py` (reads results only: share of cross-member pairs whose within-class share of the rank covariance is below one half, the condition of Proposition 4, and the newcomers that P1-P6 would need for power 0.8) | `results/q2/partial_id.csv`, `results/stats_extra/sample_size.csv` |
| figures | `python3 experiments/exp_q1_figures.py`, `exp_q2_figures.py`, `exp_q4_figures.py` (`exp_stats.py`, `exp_positive_control.py` and `exp_q2_factorial.py --figure` draw the others); every figure is in colour from the palette of `src/palette.py`, with line styles and markers that also separate the systems in grey print; `python3 scripts/make_figure_index.py` | `results/figures/`, `results/figures/INDEX.md` |
| numbers | `python3 experiments/derive_summaries.py`; `python3 experiments/make_numbers.py`; `python3 scripts/make_compact_tables.py`; `python3 scripts/update_readme.py` | `results/derived/` (summaries behind some macros, described in `results/derived/README.md`), `paper/numbers.tex` (+ `numbers.json`), README defaults |
| check | `python3 experiments/check_consistency.py --no-rebuild --final` (from a fresh clone: `--final --out PATH`, read-only, see "Reproducing from this repository") | `results/repro/consistency_report.txt` |

`results/figures/INDEX.md` lists every PDF figure with the script that produces it and the figure number it carries in the article.

## One results store, provenance and checks

Every grid row is keyed by (tier, split, newcomer, coalition, system, budget) and stored once in
`results/store.parquet` (`src/store.py` refuses conflicting duplicates). Every table under `paper/tables`
declares its provenance in its first line: `% source: cells (<stem>.cells.json)` (each printed value with the
store query or results-file cell it came from, recorded by `store.CellLog`), `% source: script <path>` (the
table is regenerated and compared), `% source: data (...)` (rebuilt from the data files) or `% source: none`
(no computed value). Every number quoted in the prose is a macro in `paper/numbers.tex` whose provenance is in
`paper/numbers.json`. `experiments/check_consistency.py --final` recomputes every macro and table cell, fails
when a printed value differs from its source or when the same quantity is printed with different values, and
also checks budgets against probe pools, store coverage, the manifest against the data files, the results
catalogue, the figure index and the README defaults block.

## Reproducing from this repository

The repository holds the software, every results file (CSV, the grid files under `results/grid` and the results
store `results/store.parquet`, the PDF figures, `results/data/table_data.tex`), `data/MANIFEST.json`, the feature
lists and the role indices `data/roles/*.npz` (integers only). The raw files, the processed data arrays
(`data/<tier>/split<s>/*.npz`), the scorer cache (`cache/`) and the member retraining scores of Q1 are not stored;
they are rebuilt from the public mirrors with the stages above. What needs the raw data is everything upstream of the
stored results: building the role pools and data arrays, training and scoring the member detectors, the tuning
grids, the system runs of every tier and the Q1 retraining, Q4 and Q5 runs. `scripts/download_data.sh` fetches the
mirrors and checks each file against `data/MANIFEST.json`, and `scripts/export_roles.py --check` confirms that the
rebuilt pools match the stored role indices, which index the seeded, deduplicated pools that `src/vane_data.py`
forms from the mirrored files (not rows of the files themselves).

The commands below rebuild the tables, the macros and the figures from the stored results without the
data. Scripts that need the data arrays or the scorer cache fall back to the stored intermediate files
(`results/stats_extra/probe_member_auc.csv`, `results/positive_control/zero_shot.csv`, the cache macros recorded in
`paper/numbers.json`) or stop with exit code 3 before writing anything; every results file is written to a temporary
file and renamed, and an empty table never replaces a non-empty one (`src/release.py`). Paths follow `VANE_ROOT`
(default: the repository) and `VANE_RAW` (default `<repository>/data_raw`).

```
pip install -r requirements.txt
export OMP_NUM_THREADS=1 SOURCE_DATE_EPOCH=1796169600      # fixed PDF creation date: figures byte-identical
python3 -m pytest -q tests/                                  # 8 passed
python3 experiments/check_consistency.py --final --out /tmp/report.txt   # read-only
for s in experiments/exp_stats.py src/store.py experiments/derive_summaries.py experiments/exp_stats_extra.py \
         experiments/exp_identification_power.py \
         experiments/exp_positive_control.py experiments/exp_q1_figures.py experiments/exp_q2_figures.py \
         experiments/exp_q4_figures.py experiments/make_numbers.py scripts/make_compact_tables.py \
         scripts/update_readme.py scripts/make_figure_index.py; do python3 $s; done
```

Without the data arrays and the scorer cache the consistency check runs in read-only mode: it writes nothing inside
the repository, reads the store as stored and compares it with a rebuild from the grid files, recomputes every
store-based macro and table cell, reruns the generator scripts of the script-sourced tables in a scratch copy and
compares their outputs, checks the role indices against their SHA-256 in `MANIFEST.json`, and reports what needs
unstored inputs as SKIP. On this repository it ends with

```
SUMMARY: 0 FAIL, 0 WARN, 4 SKIP
```

(the SKIPs: probe pools not recounted from data arrays; 120 cache macros; 132 processed data files; 2 unstored
retraining-score files.) The scripts of the loop then reproduce every stored file byte for byte; they add only the macro
documentation under `paper/macro_notes/`, which is not tracked.

## Licence

MIT for the software (see `LICENSE`). The datasets are not redistributed; each keeps the terms of use set by its
publisher (University of Queensland, UNSW Canberra, University of New Brunswick, UCI Machine Learning
Repository).
