# Caption keys for results/figures

Each entry gives the visual encodings that a figure's caption must explain. Wording can be merged into the
manuscript captions as needed. All figures: sans-serif (Inter, DejaVu Sans for mathematical symbols), text 7–8 pt,
3.4 in (single column) or 7.0 in (double column) wide. Series are distinguished by colour from the Okabe–Ito
palette (`src/palette.py`, readable with the common forms of colour-vision deficiency) and, in addition, by marker,
line style or hatching, so every figure still reads when printed in grey.

## Shared system encoding (line figures)
Used by fig_budget_curves, fig_value_of_borrowing, fig_heldout_family, fig_temporal, fig_prevalence_probe,
fig_threats, fig_label_flips, fig_positive_control and every `_full` version, so a system looks the same in every
figure. Main-text figures draw at most five systems, chosen by what the text compares; the newcomer-only head is
always the reference. The extended `_full` version of a figure (same producer, same file name with suffix
`_full`) draws every system of the earlier, crowded figure.
- Newcomer-only head: black solid line (the thickest line), filled black circles. Reference in every figure.
- Certified joint head: vermilion (#D55E00) dashed line, open squares.
- Matched control (all channels, no polarity): blue (#0072B2) dotted line, open diamonds.
- SNI-CIDS + local channels (the pre-specified best published integration method): bluish green (#009E73) dash-dot
  line, filled downward triangles.
- SNI-CIDS as published: reddish purple (#CC79A7) thin solid line, open upward triangles.
- Native fusion (coalition-only output): orange (#E69F00) dash-dot-dot line, crosses (×).
- `_full` versions only: sign-constrained joint head, sky blue (#56B4E9) short-dashed line, filled plus signs; local
  tree only, brown (#8C510A) long-dashed line, filled stars; pooled fine-tuning, wine (#882255) dashed line, open
  left-pointing triangles; probe flip, dark green (#117733) dash-dot line, filled bold crosses; HTL, all channels,
  teal (#44AA99) loosely dotted line, filled right-pointing triangles; DANN fine-tuned, indigo (#332288) long dash-dot
  line, open hexagons; FedAvg + personal head, gray (#7F7F7F) evenly dashed line, filled pentagons; Isolation Forest,
  orange loosely dotted line, thin plus signs.
- Points of different systems at the same budget are offset slightly along the x axis so that coinciding markers
  stay apart (categorical axes: 0.06 category widths between neighbouring systems in fig_budget_curves, 0.08 in
  fig_value_of_borrowing, 0.075 and 0.07 in their `_full` versions; logarithmic axes: a factor of exp(0.035) between
  neighbours, exp(0.045) in fig_threats). The offsets do not change any value.

## fig_budget_curves
Producer: `experiments/exp_stats.py` (`_budget_figure`, called from `figures`; data `results/stats/means.csv`).
Width 7.0 in, three panels (tiers R, Rnf, H) sharing the y axis. Main-text version.
- Systems (shared encoding): newcomer-only head, certified joint head, matched control, SNI-CIDS + local channels,
  SNI-CIDS as published. Native fusion, local tree only, pooled fine-tuning and probe flip are in
  fig_budget_curves_full.
- Lines and markers: mean of the four newcomer cluster means over splits 1–4 (AUC). The x axis is categorical
  (b = 0, 10, 20, 50, 200, 500 labeled newcomer flows).
- Light gray band: 95% t interval of the newcomer-only head on its four cluster means (3 degrees of freedom),
  truncated at AUC 1 (upper end equal to 1 at most budgets). It is the only interval drawn; the paired differences
  to the newcomer-only head and their intervals are in fig_value_of_borrowing, the intervals of every system in
  fig_budget_curves_full and Tables tab_main_R/Rnf/H.
- The y axis runs from 0.4 to 1.0 (gridlines every 0.1, fainter every 0.05). At b = 0 the band extends below the
  axis: its lower ends are 0.00 (R), 0.00 (Rnf) and 0.04 (H).
- At b = 0 the newcomer-only head is represented by its Isolation Forest fallback and the joint heads by their
  zero-label outputs. Dotted horizontal line: AUC = 0.5.

## fig_budget_curves_full
Producer: `experiments/exp_stats.py` (`_budget_figure`, full=True). Extended version, not printed in the article. Width 7.0 in, three panels (tiers R,
Rnf, H), y axis 0 to 1.
- Systems (shared encoding): newcomer-only head, certified joint head, matched control, SNI-CIDS + local channels,
  SNI-CIDS as published, local tree only, pooled fine-tuning, probe flip, native fusion.
- Markers: mean of the four newcomer cluster means; vertical error bars with small caps, in the system's colour:
  95% t interval on the four cluster means (3 degrees of freedom), truncated to [0, 1]. Systems are offset along the
  x axis so that their bars do not overlap. Local tree only returns a constant below three probe flows per class.
  Dotted horizontal line: AUC = 0.5.

## fig_value_of_borrowing
Producer: `experiments/exp_stats.py` (`_borrow_figure`, called from `figures`; data `results/stats/borrowing.csv`).
Width 7.0 in, six panels (tiers R, Rnf, H; variants Rc, Hc, Rt). Main-text version.
- Thick black solid line at zero: the newcomer-only head, the reference (every value is a joint head minus the
  newcomer-only head, paired within configurations; below zero favors the newcomer-only head).
- Systems (shared encoding): certified joint head, matched control, SNI-CIDS + local channels, SNI-CIDS as
  published. SNI-CIDS + local channels was not run on the variants Rc and Hc, so it is absent from those panels.
  The other joint heads are in fig_value_of_borrowing_full.
- Markers: mean of the four newcomer cluster means (splits 1–4); x axis categorical, b = 10, 20, 50, 100, 200, 500.
- Pale vermilion band: 95% t interval (3 degrees of freedom) of the certified joint head minus the newcomer-only head, the
  only interval drawn (intervals of the other heads: Table tab_value_borrowing and fig_value_of_borrowing_full).
- Thin gray lines at ±0.01: the equivalence margin.
- All six panels share one y axis, from -0.40 to +0.15 (labels every 0.1, gridlines every 0.05), so the tiers can
  be compared by height. The range covers every plotted mean and every band end within 0.1 AUC
  of the means' range. The one band end further out, the upper end of the certified joint head's interval at b = 10
  in tier Rt (+0.191), is clipped at the top of the axis and marked by an upward vermilion arrow with its value.

## fig_value_of_borrowing_full
Producer: `experiments/exp_stats.py` (`_borrow_figure`, full=True). Extended version, not printed in the article. Same six panels and x axis as
fig_value_of_borrowing, but each panel has its own y range (gridlines every 0.05 AUC); compare panels through the
tick labels.
- Systems (shared encoding): every joint head: certified joint head, matched control, SNI-CIDS + local channels,
  SNI-CIDS as published, sign-constrained joint head, HTL (all channels), pooled fine-tuning, DANN fine-tuned,
  FedAvg + personal head. Thick black line at zero: newcomer-only head; thin gray lines at ±0.01: equivalence margin.
- Error bars with small caps, in the system's colour: 95% t intervals of the certified joint head and the matched
  control, offset along the x axis.

## fig_inversion_heatmap
Producer: `experiments/exp_q1_figures.py` (`heatmap`).
- Cell value and colour: mean zero-shot AUC over reporting splits 1–4 on a diverging red–white–blue scale (matplotlib
  `RdBu`): red cells are inverted detectors (AUC 0), white cells are uninformative (AUC 0.5), blue cells are oriented
  detectors (AUC 1). A colour bar on the right gives the scale.
- Bold value inside a frame (black frame on pale cells, white frame on saturated cells): mean AUC below 0.5, i.e. the member detector is inverted on that newcomer.
- Hatched cell: the member's own capture (member = newcomer), not evaluated.
- The split ranges are no longer printed in the cells (they could not be set at 7 pt or larger). The per-split values and ranges of every pair are in fig_inversion_stability.

## fig_inversion_stability
Producer: `experiments/exp_q1_figures.py` (`stability`).
- Markers: AUC in each reporting split, coloured and shaped by split (orange circle = split 1, sky-blue square = split 2, green triangle = split 3, purple diamond = split 4).
- Short black vertical tick: mean over splits 1–4.
- Horizontal line: range over the four splits; thick vermilion when the range crosses 0.5 (orientation changes across splits), thin pale blue when it stays on one side.
- Dotted vertical line: AUC = 0.5. Pairs are sorted by their mean AUC within each tier.

## fig_feature_flips
Producer: `experiments/exp_q1_figures.py` (`feature_flips`).
- Markers: univariate AUC of the feature on each capture (blue circle = UNSW, vermilion square = BOT, green triangle = TON, purple diamond = C18).
- Gray horizontal line: range across the four captures. Dotted vertical line: AUC = 0.5.
- Dagger (†) after a feature name: field removed in tier Rnf (TTL and TCP-window fingerprint fields: MIN_TTL, MAX_TTL, TCP_WIN_MAX_IN, TCP_WIN_MAX_OUT, DNS_TTL_ANSWER; only MIN_TTL and MAX_TTL are among the 15 features shown).

## fig_ci_violation
Producer: `experiments/exp_q2_figures.py` (`ci_violation`).
- (a) Bars: within-class share of the absolute rank covariance over reporting splits 1–4 (hatched vermilion = cross-member pairs, sky blue = within-member, blue = pooled-member); error bars give the range over splits 1–4.
- (b) Thick lines with filled markers: class share of the cross-member covariance; thin lines with open markers: cosine with the oracle utilities. Blue solid lines with circles = tier R, vermilion dashed lines with squares = tier Rnf. Pale band in the tier's colour: range of the class share over newcomers. Gray dotted line: a curve proportional to π(1 − π), scaled for reference. The y axis carries both quantities (both lie in [0, 1]).

## fig_factorial
Producer: `experiments/exp_q2_factorial.py` (`figure`; regenerate from `results/q2/factorial_summary.csv` without rerunning the experiment by calling `figure(pd.read_csv(...))`).
- Bars per direction, left to right: unlabeled anchor (orange, `///` hatch), probe sign with b = 10 (pale blue, plain), b = 20 (sky blue, `\\\` hatch), b = 50 (blue, white horizontal hatch), oracle sign (bluish green, plain).
- Error bars: 95% t intervals over the four newcomer cluster means (df = 3).
- Short black horizontal marks: the same direction with every detector oriented by an oracle (oracle per-detector signs, oracle global sign).
- Dotted line: AUC = 0.5. The y axis starts at 0.25, so bars are truncated at the bottom.
- Direction names alternate between two rows (longer ticks lead to the lower row); "oracle u" is the direction given by the oracle utilities.

## fig_sign_cost
Producer: `experiments/exp_q4_figures.py` (`fig_sign_cost`).
- Circles: measured number of random labels at which the probe orients the inverted detector correctly in at least 95% of 200 random orders; filled blue = natural prevalence, open vermilion = prevalence 1%.
- Square with an upward arrow: censored detector. The share of correct orientations did not stay at or above 0.95 before the full probe pool (b95 missing, or b95 equal to the pool size), so the true count is at least the pool size; the square is drawn at the pool size, in the colour of its prevalence. Filled = natural prevalence (5 detectors, pool 5,000), open = prevalence 1% (9 detectors, pools 2,525–4,778).
- Green solid line: upper bound 2 log(4/ε)/(p u²) with ε = 0.05 (Proposition 3). Purple dashed line: 3 log(1/(4ε))/(128 p u²) = 3 log 5/(128 p u²), which lies below the lower bound of Proposition 4, 3 log(1/(4ε))/(128 p(1−p) u²), at every point because 1 − p ≤ 1.
- Axes are logarithmic; tick labels use k = 10³, M = 10⁶.

## fig_heldout_family
Producer: `experiments/exp_q4_figures.py` (`fig_heldout_family`; data `results/q4/heldout_family_{R,Rnf,H}.csv`).
Width 7.0 in; columns tiers R, Rnf, H (full coalitions); top row AUC on the benign flows and the held-out family,
bottom row recall at FPR 1%. Main-text version.
- Systems (shared encoding): newcomer-only head, certified joint head, matched control, SNI-CIDS as published,
  native fusion. The sign-constrained joint head is in fig_heldout_family_full.
- Lines: capture-cluster means over splits 1–4 at b = 20, 50, 200 (logarithmic x axis). No intervals are drawn.
- The y axes differ between panels (each panel is scaled to its own range; AUC panels have gridlines every 0.05);
  compare values across panels by the tick labels, not by height.

## fig_heldout_family_full
Producer: `experiments/exp_q4_figures.py` (`fig_heldout_family`, full=True). Extended version, not printed in the article. Same layout and axes
conventions as fig_heldout_family, with six systems: newcomer-only head, certified joint head, matched control,
SNI-CIDS as published, native fusion, sign-constrained joint head (shared encoding).

## fig_temporal
Producer: `experiments/exp_q4_figures.py` (`fig_temporal`; data `results/q4/temporal_{R,Rt}.csv`). Width 7.0 in,
four panels in one row: (a) AUC, random roles (tier R); (b) AUC, temporal roles (tier Rt); (c) TPR at FPR 1%,
random roles; (d) TPR at FPR 1%, temporal roles. Main-text version.
- Systems (shared encoding): newcomer-only head, certified joint head, matched control, SNI-CIDS as published. The
  Isolation Forest is in fig_temporal_full.
- Panels (a) and (b) share one y axis, and panels (c) and (d) another, so the loss from random to temporal roles is
  read as a drop in height between neighbouring panels. AUC panels have gridlines every 0.05.
- Lines: capture-cluster means over splits 1–4 at b = 20, 50, 200 (logarithmic x axis); no intervals are drawn.

## fig_temporal_full
Producer: `experiments/exp_q4_figures.py` (`fig_temporal`, full=True). Extended version, not printed in the article. Same four panels and axes as
fig_temporal, with five systems: newcomer-only head, certified joint head, matched control, SNI-CIDS as published,
Isolation Forest (shared encoding).

## fig_prevalence_probe
Producer: `experiments/exp_q4_figures.py` (`fig_prevalence_probe`; data `results/q4/prevalence_probe_{R,H}.csv`).
Width 7.0 in, 3 × 3 panels: rows attack rate of the newcomer's unlabeled sample, probe pool and evaluation flows
(natural, 0.05, 0.01); columns probe design (random, attack-enriched, alert-driven by the coalition's native fusion
score). Full coalitions of tiers R and H, capture-cluster means. Main-text version.
- AUC only. The true-positive rate at FPR 1% is in fig_prevalence_probe_full.
- Systems (shared encoding): newcomer-only head, certified joint head, matched control, SNI-CIDS as published. The
  Isolation Forest is in fig_prevalence_probe_full.
- One y axis for all nine panels, AUC 0.5 to 1.0 (gridlines every 0.1, fainter every 0.05); logarithmic x axis
  (b = 20, 50, 200, 500). No intervals are drawn.
- Where a probe holds one class, the newcomer-only head is represented by its Isolation Forest fallback.

## fig_prevalence_probe_full
Producer: `experiments/exp_q4_figures.py` (`fig_prevalence_probe`, full=True). Extended version, not printed in the article. Width 7.0 in, 6 × 3
panels: for each attack rate (natural, 0.05, 0.01) one row of AUC and, below it, one row of TPR at FPR 1%; columns
probe design as in fig_prevalence_probe.
- Systems (shared encoding): newcomer-only head, certified joint head, matched control, SNI-CIDS as published,
  Isolation Forest. All AUC rows share one y axis, all TPR rows another.

## fig_threats
Producer: `experiments/exp_q4_figures.py` (`fig_threats`; data `results/q5/threats.csv`). Width 7.0 in, four panels:
(a) T1, one member inverts every output, hold-outs included; (b) T1s, one member inverts on the newcomer's flows
only; (c) T1c, two of three members invert on the newcomer's flows only; (d) T2, one member scores one attack family
as benign. Main-text version.
- Values: paired change against the clean coalition, mean of capture-cluster means over tiers R and H; (a)–(c)
  change in AUC on one shared y axis, (d) change in the recall of the backdoored family at FPR 1%.
- Systems (shared encoding): newcomer-only head, certified joint head, matched control, SNI-CIDS as published,
  native fusion. The sign-constrained joint head is in fig_threats_full.
- The newcomer-only head uses no member output, so its line lies on zero and marks no change from the clean coalition; markers of other systems with no change sit on it.
- The x axis is logarithmic in b + 1, so b = 0 can be shown. Gridlines every 0.05, fainter every 0.025. No intervals.

## fig_threats_full
Producer: `experiments/exp_q4_figures.py` (`fig_threats`, full=True). Extended version, not printed in the article. Same four panels and axes as
fig_threats, with six systems: newcomer-only head, certified joint head, matched control, SNI-CIDS as published,
native fusion, sign-constrained joint head (shared encoding).

## fig_zero_label_orientation, fig_label_flips
Producers: `experiments/exp_q2_figures.py` (`zero_label`), `experiments/exp_q4_figures.py` (`fig_label_flips`).
- fig_zero_label_orientation: marker = mean over splits 1–4, vertical line = range over splits; dotted line: AUC = 0.5.
- fig_label_flips: lines follow the shared system encoding (newcomer-only head, certified joint head, matched
  control, SNI-CIDS as published, local tree only); capture-cluster means, attack-enriched probe, b = 20 and 50.

## fig_positive_control
Producer: `experiments/exp_positive_control.py` (`figure`; data `results/positive_control/summary_auc.csv`; regenerate
without the store by calling `figure(pd.read_csv(...), path)`). Width 7.0 in, three panels in one row, each with its
own y axis.
- (a) Tier Rs, ToN-IoT parts; (b) tier Rs, UNSW-NB15 parts. The deduplicated tier-R pool of each capture is split,
  per reported split, into four random parts stratified by label and attack family; each part is the newcomer once
  and the other three parts of its capture are the members (coalitions of one to three parts). (c) Tier R: the
  members are the other three captures.
- Systems (shared encoding): newcomer-only head (black solid line, filled circles), certified joint head (vermilion
  dashed, open squares), matched control (blue dotted, open diamonds), SNI-CIDS + local channels (bluish green
  dash-dot, filled downward triangles), SNI-CIDS as published (reddish purple thin solid, open upward triangles). Points
  of the five systems are offset slightly along the x axis so that their bars do not overlap.
- Panels (a) and (b): marker = mean of the capture's four newcomer-part means (a part's mean over its coalitions and
  splits 1–4); vertical bar = 95% t interval on those four part means (3 degrees of freedom), truncated to [0, 1].
  The parts of one capture share data, so these intervals treat dependent units as independent. Panel (c): marker =
  mean of the four newcomer cluster means; bar = 95% t interval on them (3 degrees of freedom), truncated to [0, 1].
- Orange star in the separate column "pool": coalition ceiling, a head over the coalition's detectors alone fitted on the
  whole probe pool (750 flows for ToN-IoT parts, 3,450 for UNSW-NB15 parts, 5,000 in tier R), with the same kind of
  interval as the panel.
- Y ranges (chosen so that differences of 0.02 AUC are visible): (a) 0.65 to 0.98, gridlines every 0.05, fainter
  every 0.025; (b) 0.93 to 1.004, gridlines every 0.01; (c) 0.4 to 1.004, gridlines every 0.1, fainter every 0.05.
- Arrow with a value in (a): the newcomer-only head at b = 0 on ToN-IoT parts (its Isolation Forest fallback,
  0.20 [0.19, 0.21]) lies far below the axis; it is left out of the line. In (c) the bars at b = 0 run below the
  axis (lower ends 0.00 newcomer-only head, 0.31 certified joint head, 0.29 matched control, 0.33 SNI-CIDS + local
  channels, 0.33 SNI-CIDS as published) and the upper ends of most bars are truncated at AUC 1.
- The x axis is categorical (b = 0, 10, 20, 50, 100, 200, 500 labeled probe flows, then "pool", set off by a thin
  vertical line). At b = 0, and whenever the probe holds a single class, the newcomer-only head returns its Isolation
  Forest fitted on the unlabeled sample. Dotted horizontal line in (c): AUC = 0.5.
- Role sizes in tier Rs are the protocol's sizes scaled by 0.69 (UNSW-NB15 parts) and 0.15 (ToN-IoT parts), so that
  each part holds all five roles. All systems use the frozen split-0 settings.
- Data note: the tier-R rows of SNI-CIDS as published were appended at the end of summary_auc.csv (seven rows,
  b = 0 to 500); every earlier row is unchanged.
