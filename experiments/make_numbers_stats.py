"""Macros for the statistical sensitivity analyses (experiments/exp_stats_extra.py).

stats_macros(M) is called by experiments/make_numbers.py right after extra_file_macros(M).  Every macro is a
file macro (kind 'file' or 'file_text') over a CSV in results/stats_extra/ or results/stats/coverage_sim.csv,
so experiments/check_consistency.py recomputes each one from its path, filter, column and aggregation.  The
meaning of every macro is written to paper/macro_notes/new_macros_stats.md by the same call.

Run experiments/coverage_sim.py and experiments/exp_stats_extra.py before experiments/make_numbers.py.
Conventions (src/stats.py): unit = newcomer-split mean over coalitions, cluster mean = mean over splits 1-4,
95% t interval on the cluster means with clusters - 1 degrees of freedom.  Fallback versions: Spec = as
specified (all configurations), Fitted = configurations whose probe holds both classes, Shared = all
configurations with the difference set to zero where the probe holds one class.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from store import fmt_value, load_table, recompute_file  # noqa: E402

SX = "results/stats_extra"
COV = "results/stats/coverage_sim.csv"
DOC = os.path.join(ROOT, "paper", "macro_notes", "new_macros_stats.md")
TIERS = ["R", "Rnf", "H"]
NUM_WORD = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
            9: "nine"}
BUDGET_WORD = {10: "ten", 20: "twenty", 50: "fifty", 100: "hundred", 200: "twohundred", 500: "fivehundred"}
VWORD = {"spec": "Spec", "fitted": "Fitted", "shared": "Shared"}
VDESC = {"spec": "as specified (all configurations)",
         "fitted": "fitted only (configurations whose probe holds both classes)",
         "shared": "shared fallback (difference set to zero on configurations whose probe holds one class)"}
RATE_WORD = {"natural": "Nat", "0.01": "One"}
PLABEL = {f"P{i}": NUM_WORD[i] for i in range(1, 7)}
NEW = []          # (section, name, text, meaning, source) for paper/macro_notes/new_macros_stats.md


def macro_name(system):
    """Same rule as make_numbers.macro_name: 'HTL, all channels' -> 'HtlAllChannels'."""
    s = system.replace("+", " plus ").replace("-AUC", " auc").replace("F1", "Fone")
    s = re.sub(r"(^|\s)-(\w)", lambda m: m.group(1) + "no " + m.group(2), s)
    s = re.sub(r"\d", lambda m: " " + NUM_WORD[int(m.group(0))] + " ", s)
    return "".join(w[0].upper() + w[1:].lower() for w in re.findall(r"[A-Za-z]+", s))


def letters(s):
    s = re.sub(r"\d", lambda m: NUM_WORD[int(m.group(0))], str(s))
    return "".join(w[0].upper() + w[1:].lower() for w in re.findall(r"[A-Za-z]+", s))


def _src(path, where, col, agg):
    w = ", ".join(f"{k}={v}" for k, v in (where or {}).items())
    return f"`{path}` [{w}] `{col}` ({agg})"


def fm(M, section, name, meaning, path, where, col, agg="value", digits=3, scale=1.0, signed=False, sep=False):
    """File macro (kind 'file'), as make_numbers.file_macro, recording its meaning."""
    if not os.path.exists(os.path.join(ROOT, path)):
        return False
    try:
        v = recompute_file(path, where, col, agg) * scale
    except (KeyError, ValueError) as e:
        print(f"stats macro {name}: {e}")
        return False
    if not np.isfinite(v):
        print(f"stats macro {name}: not finite ({path} {where} {col} {agg})")
        return False
    spec = dict(path=path, where=where, col=col, agg=agg, digits=digits, scale=scale, signed=signed)
    if sep:
        spec["sep"] = True
    text = fmt_value(v, digits, signed=signed, sep=sep)
    M.add(name, text, "file", spec)
    NEW.append((section, name, text, meaning, _src(path, where, col, agg)))
    return True


def ft(M, section, name, meaning, path, where, col):
    """Text macro (kind 'file_text'): first row matching `where` (string comparison, as the checker does)."""
    if not os.path.exists(os.path.join(ROOT, path)):
        return False
    d = load_table(path)
    for c, v in where.items():
        d = d[d[c].astype(str) == str(v)]
    if not len(d):
        print(f"stats macro {name}: no row of {path} matches {where}")
        return False
    text = str(d[col].iloc[0])
    M.add(name, text, "file_text", dict(path=path, where=where, col=col))
    NEW.append((section, name, text, meaning, _src(path, where, col, "text")))
    return True


def ci(M, section, name, meaning, path, where, cols=("mean", "lo95", "hi95"), digits=3):
    est, lo, hi = cols
    fm(M, section, name + "Diff", meaning, path, where, est, digits=digits, signed=True)
    fm(M, section, name + "Lo", f"lower end of the 95% t interval of \\{name}Diff", path, where, lo, digits=digits,
       signed=True)
    fm(M, section, name + "Hi", f"upper end of the 95% t interval of \\{name}Diff (largest compatible benefit)",
       path, where, hi, digits=digits, signed=True)


def _primary_rows():
    p = os.path.join(ROOT, SX, "fallback_primary.csv")
    if not os.path.exists(p):
        return []
    d = load_table(f"{SX}/fallback_primary.csv")
    d = d[d.version == "spec"]
    return [(r.label, r.system, r.tier, int(r.b)) for r in d.itertuples(index=False)]


# --------------------------------------------------------------------------- 1. fallback sensitivity
def m_fallback(M):
    S = "1. Fallback sensitivity"
    fp = f"{SX}/fallback_primary.csv"
    for lab, sysn, tier, b in _primary_rows():
        pw = PLABEL[lab]
        for v in ("spec", "fitted", "shared"):
            w = {"label": lab, "version": v}
            ctx = f"{lab} ({sysn} minus newcomer-only head, AUC, tier {tier}, b = {b}), {VDESC[v]}"
            ci(M, S, f"FallbackP{pw}{VWORD[v]}", f"mean of newcomer cluster means of the paired difference, {ctx}", fp, w)
            fm(M, S, f"FallbackP{pw}{VWORD[v]}Pholm", f"Holm-adjusted one-sided p (H1: difference > 0) over P1-P6 "
               f"within the version, {ctx}", fp, w, "p_holm", digits=3)
            fm(M, S, f"FallbackP{pw}{VWORD[v]}Clusters", f"newcomer clusters entering the interval, {ctx}", fp, w,
               "n_clusters", digits=0)
        w = {"label": lab, "version": "spec"}
        fm(M, S, f"FallbackP{pw}OneClass", f"configurations of the {lab} cell whose probe holds one class", fp, w,
           "n_one_class", digits=0)
        fm(M, S, f"FallbackP{pw}Configs", f"configurations of the {lab} cell (newcomer x split x coalition)", fp, w,
           "n_cfg_all", digits=0)
    oc = f"{SX}/one_class_summary.csv"
    d = load_table(oc) if os.path.exists(os.path.join(ROOT, oc)) else None
    for tier in TIERS:
        for b in (10, 20):
            bw = BUDGET_WORD[b]
            w = {"tier": tier, "b": b}
            fm(M, S, f"OneClassCfg{tier}{bw}", f"configurations whose probe holds one class (n1 = 0 or n1 = b), tier "
               f"{tier}, b = {b}, splits 1-4", oc, w, "n_one_class", digits=0)
            fm(M, S, f"OneClassCfgTotal{tier}{bw}", f"configurations in all, tier {tier}, b = {b}", oc, w, "n_cfg",
               digits=0)
            fm(M, S, f"OneClassPct{tier}{bw}", f"percentage of configurations whose probe holds one class, tier {tier}, "
               f"b = {b}", oc, w, "pct_one_class", digits=1)
            fm(M, S, f"OneClassUnits{tier}{bw}", f"newcomer-split units (of 16) whose probe holds one class, tier "
               f"{tier}, b = {b} (the probe does not depend on the coalition)", oc, w, "n_units_one_class", digits=0)
            ft(M, S, f"NoFitted{tier}{bw}", f"captures whose probes hold one class in all four splits, so that no head "
               f"is fitted for them at all, tier {tier}, b = {b} ('none' if every newcomer has a fitted head)", oc, w,
               "captures_without_fitted_head")
            if d is not None and len(d[(d.tier == tier) & (d.b == b) & (d.n_one_class > 0)]):
                for col, nm, desc in (("auc_newcomer_fallback", "If", "newcomer-only head, i.e. its Isolation Forest "
                                       "fallback fitted on the newcomer's unlabeled flows"),
                                      ("auc_certified_fallback", "Coal", "certified joint head, i.e. the coalition's "
                                       "zero-label output"),
                                      ("auc_matched_fallback", "Matched", "matched control, i.e. its equal-weight "
                                       "coalition fallback")):
                    fm(M, S, f"OneClassAuc{nm}{tier}{bw}", f"mean AUC over the one-class configurations of the {desc}, "
                       f"tier {tier}, b = {b} (plain mean over configurations)", oc, w, col, digits=3)
    fc = f"{SX}/fallback_contrasts.csv"
    cells = [(sysn, tier, b) for sysn in ("Certified joint head", "Matched control")
             for tier, b in (("R", 10), ("Rnf", 10), ("H", 10), ("H", 20))]
    cells += [(sysn, "H", 20) for sysn in ("SNI-CIDS + local channels", "Pooled fine-tuning")]
    for sysn, tier, b in cells:
        for v in ("fitted", "shared"):
            w = {"version": v, "tier": tier, "system": sysn, "b": b}
            ci(M, S, f"Fallback{macro_name(sysn)}{tier}{BUDGET_WORD[b]}{VWORD[v]}",
               f"{sysn} minus newcomer-only head (AUC), tier {tier}, b = {b}, {VDESC[v]}; mean of newcomer cluster "
               "means", fc, w)
    nm_ = f"{SX}/newcomer_means.csv"
    for tier in TIERS:
        for b in (10, 20):
            bw = BUDGET_WORD[b]
            for v, vw, desc in (("spec", "Spec", "as specified"),
                                ("fitted", "Fitted", "over configurations whose probe holds both classes"),
                                ("coalition_fallback", "CoalFb", "with the coalition's zero-label output (the certified "
                                 "joint head's) in place of the Isolation Forest on one-class configurations")):
                fm(M, S, f"NewcomerMean{tier}{bw}{vw}", f"mean AUC of the newcomer-only head, tier {tier}, b = {b}, "
                   f"{desc} (mean of newcomer cluster means)", nm_,
                   {"tier": tier, "b": b, "system": "Newcomer-only head", "version": v}, "mean", digits=3)
            fm(M, S, f"CertifiedMean{tier}{bw}Fitted", f"mean AUC of the certified joint head, tier {tier}, b = {b}, over "
               "configurations whose probe holds both classes (mean of newcomer cluster means)", nm_,
               {"tier": tier, "b": b, "system": "Certified joint head", "version": "fitted"}, "mean", digits=3)


# --------------------------------------------------------------------------- 2-3. test sensitivity and calibration
def m_mde(M):
    S = "2. Sensitivity of the tests"
    md = f"{SX}/mde.csv"
    for lab, sysn, tier, b in _primary_rows():
        pw = PLABEL[lab]
        for v in ("spec", "fitted", "shared"):
            w = {"label": lab, "version": v}
            ctx = f"{lab} ({sysn}, tier {tier}, b = {b}), {VDESC[v]}, at the observed spread of the cluster differences"
            fm(M, S, f"MdeHolmP{pw}{VWORD[v]}", f"smallest observed mean difference significant at the first Holm step "
               f"(one-sided t, alpha 0.05/6), {ctx}", md, w, "mde_holm")
            fm(M, S, f"MdeAlphaP{pw}{VWORD[v]}", f"smallest observed mean difference significant at one-sided alpha 0.05 "
               f"without adjustment, {ctx}", md, w, "mde_alpha")
            fm(M, S, f"PowerHolmP{pw}{VWORD[v]}", f"true benefit detected with probability 0.8 at the first Holm step "
               f"(noncentral t), {ctx}", md, w, "power80_holm")
            fm(M, S, f"PowerAlphaP{pw}{VWORD[v]}", f"true benefit detected with probability 0.8 at one-sided alpha 0.05, "
               f"{ctx}", md, w, "power80_alpha")
        fm(M, S, f"SeP{pw}Spec", f"standard error of the mean of the four cluster differences, {lab} as specified", md,
           {"label": lab, "version": "spec"}, "se")
    w = {"version": "spec"}
    for col, nm, desc in (("mde_holm", "MdeHolm", "minimum detectable difference at the first Holm step"),
                          ("mde_alpha", "MdeAlpha", "minimum detectable difference at alpha 0.05"),
                          ("power80_holm", "PowerHolm", "80%-power effect at the first Holm step"),
                          ("power80_alpha", "PowerAlpha", "80%-power effect at alpha 0.05")):
        for agg in ("min", "max"):
            fm(M, S, f"{nm}{agg.capitalize()}Spec", f"{'smallest' if agg == 'min' else 'largest'} {desc} over P1-P6, as "
               "specified", md, w, col, agg=agg)
    fm(M, S, "TcritHolm", "one-sided critical value t_3 at alpha 0.05/6 (first Holm step of six tests)", md,
       {"label": "P1", "version": "spec"}, "t_crit_holm", digits=2)
    fm(M, S, "TcritAlpha", "one-sided critical value t_3 at alpha 0.05", md, {"label": "P1", "version": "spec"},
       "t_crit_alpha", digits=2)


def m_calibration(M):
    S = "3. Interval calibration under the crossed design"
    cr, ne = {"crossed_member_effect": 1}, {"crossed_member_effect": 0}
    fm(M, S, "CoverageMmax", "m_max: largest multiplier of the 95% t half-width needed for exact 95% coverage over the 12 "
       "simulated settings with crossed member effects (experiments/coverage_sim.py, 20,000 replicates each)", COV, cr,
       "m_cover95", agg="max", digits=2)
    fm(M, S, "CoverageMminCrossed", "smallest such multiplier over the 12 crossed settings", COV, cr, "m_cover95",
       agg="min", digits=2)
    fm(M, S, "CoverageMmaxNested", "largest such multiplier over the 12 settings without member effects", COV, ne,
       "m_cover95", agg="max", digits=2)
    fm(M, S, "CoverageMninetyMax", "largest multiplier of the 90% t half-width needed for exact 90% coverage over the "
       "crossed settings (used for the calibrated equivalence test)", COV, cr, "m_cover90", agg="max", digits=2)
    fm(M, S, "CoverageSizeMinCrossed", "smallest one-sided size of the nominal 0.05 t test over the crossed settings",
       COV, cr, "size_one_sided05", agg="min", digits=3)
    fm(M, S, "CoverageSizeMaxCrossed", "largest one-sided size of the nominal 0.05 t test over the crossed settings",
       COV, cr, "size_one_sided05", agg="max", digits=3)
    fm(M, S, "CoverageSizeHolmMaxCrossed", "largest one-sided size at the first Holm step (nominal 0.05/6 = 0.0083) "
       "over the crossed settings", COV, cr, "size_holm_first", agg="max", digits=3)
    md = f"{SX}/mde.csv"
    for lab, sysn, tier, b in _primary_rows():
        for v in ("spec", "fitted", "shared"):
            fm(M, S, f"CalibHiP{PLABEL[lab]}{VWORD[v]}", f"calibrated upper bound diff + m_max (hi - diff) with m_max "
               f"the largest one-sided multiplier of the equal-effects simulation (\\CoverageMupMax; generic), {lab} "
               f"({sysn}, tier {tier}, b = {b}), {VDESC[v]}", md, {"label": lab, "version": v}, "calibrated_hi95",
               signed=True)
    for agg in ("min", "max"):
        fm(M, S, f"CalibHi{agg.capitalize()}Spec", f"{'smallest' if agg == 'min' else 'largest'} calibrated upper bound "
           "over P1-P6, as specified", md, {"version": "spec"}, "calibrated_hi95", agg=agg, signed=True)


# --------------------------------------------------------------------------- 4. secondary family
def m_secondary(M):
    S = "4. Secondary family (every joint head, every budget, tiers R, Rnf, H)"
    ss = f"{SX}/secondary_summary.csv"
    stats_ = (("n_cells", "Cells", "cells in the family (9 joint heads x 6 budgets x 3 tiers)", 0),
              ("n_holm_sig", "HolmSig", "cells whose two-sided t test is significant after Holm's adjustment over the "
               "family", 0),
              ("n_holm_sig_joint_higher", "HolmSigPos", "Holm-significant cells with the joint head higher", 0),
              ("n_holm_sig_newcomer_higher", "HolmSigNeg", "Holm-significant cells with the newcomer-only head higher", 0),
              ("n_raw_sig", "RawSig", "cells with unadjusted two-sided p < 0.05", 0),
              ("n_raw_sig_joint_higher", "RawSigPos", "unadjusted significant cells with the joint head higher", 0),
              ("n_raw_sig_newcomer_higher", "RawSigNeg", "unadjusted significant cells with the newcomer-only head "
               "higher", 0),
              ("n_equivalent_tost", "Tost", "cells equivalent within +-0.01 AUC by TOST at 0.05 without adjustment "
               "(90% t interval inside +-0.01)", 0),
              ("n_equivalent_tost_holm", "TostHolm", "cells equivalent by TOST after Holm's adjustment of the TOST p "
               "values over the family", 0),
              ("n_equivalent_calibrated", "TostCalib", "cells whose 90% interval, widened by the largest crossed "
               "multiplier m_cover90, lies inside +-0.01", 0),
              ("n_positive_mean", "Positive", "cells with a positive mean difference", 0),
              ("min_p_holm", "MinPholm", "smallest Holm-adjusted two-sided p in the family", 3),
              ("max_hi95", "MaxHi", "largest upper 95% bound in the family", 3))
    for v in ("spec", "fitted", "shared"):
        for stat, nm, desc, dg in stats_:
            fm(M, S, f"Secondary{nm}{VWORD[v]}", f"{desc}; {VDESC[v]}", ss, {"version": v, "statistic": stat}, "value",
               digits=dg, signed=(stat == "max_hi95"))
    sc = f"{SX}/secondary.csv"
    for sysn in ("Certified joint head", "Matched control"):
        for tier in TIERS:
            w = {"version": "spec", "tier": tier, "system": sysn, "b": 20}
            fm(M, S, f"SecondaryPtwo{macro_name(sysn)}{tier}twenty", f"unadjusted two-sided p, {sysn} minus newcomer-only "
               f"head, tier {tier}, b = 20 (the budget absent from P1-P4), as specified", sc, w, "p_two", digits=3)
            fm(M, S, f"SecondaryPholm{macro_name(sysn)}{tier}twenty", f"Holm-adjusted two-sided p over the 162 cells, "
               f"{sysn}, tier {tier}, b = 20, as specified", sc, w, "p_holm", digits=3)


# --------------------------------------------------------------------------- 5. post hoc published method
def m_published(M):
    S = "5. Post hoc choice of the published integration method"
    pb = f"{SX}/published.csv"
    for tier in TIERS:
        ft(M, S, f"PosthocTierChoice{tier}", f"published method with the highest split-0 mean AUC at b = 20 in tier {tier} "
           "alone (among the five split-0 candidates)", pb, {"tier": tier, "b": 20, "chosen_split0_tier": True}, "system")
        for b in (20, 50):
            bw = BUDGET_WORD[b]
            w = {"tier": tier, "b": b}
            fm(M, S, f"PosthocMaxHi{tier}{bw}", f"largest upper 95% bound over the six published integration methods "
               f"minus the newcomer-only head, tier {tier}, b = {b} (choice after the fact)", pb, w, "hi95", agg="max",
               signed=True)
            ft(M, S, f"PosthocMaxHiSystem{tier}{bw}", f"method with that largest upper bound, tier {tier}, b = {b}", pb,
               dict(w, posthoc_max_hi=True), "system")
            fm(M, S, f"PosthocTierChoiceHi{tier}{bw}", f"upper 95% bound of the per-tier split-0 choice minus the "
               f"newcomer-only head, tier {tier}, b = {b}", pb, dict(w, chosen_split0_tier=True), "hi95", signed=True)
            fm(M, S, f"PosthocPooledChoiceHi{tier}{bw}", f"upper 95% bound of the method fixed on split 0 with tiers "
               f"pooled (the P5/P6 method) minus the newcomer-only head, tier {tier}, b = {b}", pb,
               dict(w, chosen_split0_pooled=True), "hi95", signed=True)


# --------------------------------------------------------------------------- 6. F1 and operating-point metrics
def m_f1(M):
    S = "6. F1 and operating-point metrics"
    f1 = f"{SX}/f1_contrasts.csv"
    for lab, sysn, tier, b in _primary_rows():
        for v in ("spec", "fitted"):
            ci(M, S, f"FoneP{PLABEL[lab]}{VWORD[v]}", f"F1 at each system's own 0.5 threshold, {lab} ({sysn} minus "
               f"newcomer-only head, tier {tier}, b = {b}), {VDESC[v]}; mean of newcomer cluster means", f1,
               {"metric": "f1", "label": lab, "version": v})
    pm = f"{SX}/primary_metrics_contrasts.csv"
    if not os.path.exists(os.path.join(ROOT, pm)):
        return
    d = load_table(pm)
    word = {"tpr_at_fpr1": "TprOnePct", "tpr_at_fpr01": "TprPointOnePct"}
    for met in sorted(m for m in d.metric.astype(str).unique() if m != "f1"):   # F1 has its own macros above
        mw = word.get(met, letters(met))
        for lab, sysn, tier, b in _primary_rows():
            for v in ("spec", "fitted"):
                w = {"metric": met, "label": lab, "version": v}
                if not len(d[(d.metric.astype(str) == met) & (d.label == lab) & (d.version == v)]):
                    continue
                ci(M, S, f"{mw}P{PLABEL[lab]}{VWORD[v]}", f"{met} (results/primary_metrics/rows.csv), {lab} ({sysn} "
                   f"minus newcomer-only head, tier {tier}, b = {b}), {VDESC[v]}; mean of newcomer cluster means", pm, w)


# --------------------------------------------------------------------------- 7. label-cost planning
def m_normal(M):
    S = "7. Label-cost planning: normal approximation to the Mann-Whitney statistic"
    na = f"{SX}/normal_approx_summary.csv"
    for rate, rw in RATE_WORD.items():
        rd = "natural prevalence" if rate == "natural" else "attack rate 0.01"
        for pred, pw, pdesc in (("simple", "", "b = z_0.95^2 / (12 pi (1 - pi) u^2) (null variance 1/(12 n0 n1 / (n0 + n1)), "
                                 "large b)"),
                                ("refined_null", "Refined", "the refined approximation (null variance (n0 + n1 + 1) / "
                                 "(12 n0 n1), finite-pool correction (N - b)/(N - 1), probability that the probe holds "
                                 "both classes)")):
            w = {"tier": "all", "rate": rate, "predictor": pred}
            fm(M, S, f"NormApprox{pw}Median{rw}", f"median of measured b95 / predicted labels over the uncensored "
               f"inverted member detectors of tiers R, Rnf and H (splits 1-4), {rd}; prediction {pdesc}", na,
               dict(w, statistic="median_ratio"), "value", digits=2)
            fm(M, S, f"NormApprox{pw}Qlow{rw}", f"25th percentile of the same ratio, {rd}, {pred}", na,
               dict(w, statistic="q25_ratio"), "value", digits=2)
            fm(M, S, f"NormApprox{pw}Qhigh{rw}", f"75th percentile of the same ratio, {rd}, {pred}", na,
               dict(w, statistic="q75_ratio"), "value", digits=2)
            fm(M, S, f"NormApprox{pw}WithinTwoPct{rw}", f"percentage of uncensored detectors whose ratio lies within a "
               f"factor 2 (0.5 to 2), {rd}, {pred}", na, dict(w, statistic="pct_within_factor2"), "value", digits=0)
        w = {"tier": "all", "rate": rate, "predictor": "simple"}
        fm(M, S, f"NormApproxCases{rw}", f"uncensored inverted detector cases compared, {rd}", na,
           dict(w, statistic="n_uncensored"), "value", digits=0)
        fm(M, S, f"NormApproxCensored{rw}", f"censored cases (b95 missing or equal to the pool), {rd}", na,
           dict(w, statistic="n_censored"), "value", digits=0)
        fm(M, S, f"NormApproxCensoredWrongSide{rw}", f"censored cases whose probe-pool AUC lies on the wrong side of 1/2 "
           f"(no probe drawn from the pool can orient them), {rd}", na, dict(w, statistic="n_censored_pool_side_wrong"),
           "value", digits=0)
        for tier in TIERS:
            fm(M, S, f"NormApproxMedian{tier}{rw}", f"median ratio measured b95 / simple prediction, tier {tier}, {rd}",
               na, {"tier": tier, "rate": rate, "predictor": "simple", "statistic": "median_ratio"}, "value", digits=2)



# --------------------------------------------------------------------------- 8. calibration at estimated components
PW = {f"P{i}": NUM_WORD[i] for i in range(1, 7)}


def m_calibration_est(M):
    S = "8. Calibration of the upper bounds at the estimated variance components"
    cb = f"{SX}/calibration_bounds.csv"
    for lab, sysn, tier, b in _primary_rows():
        for v in ("spec", "fitted", "shared"):
            w = {"label": lab, "version": v}
            ctx = f"{lab} ({sysn}, tier {tier}, b = {b}), {VDESC[v]}"
            V, p = VWORD[v], PW[lab]
            fm(M, S, f"CalibRatioP{p}{V}", f"ratio of the SD of member effects to the SD of newcomer effects from the "
               f"fixed-effect decomposition with averaged member effects (plain components), {ctx}", cb, w,
               "ratio_member_newcomer", digits=2)
            fm(M, S, f"CalibNoiseP{p}{V}", f"ratio of the SD of split effects within newcomers to the SD of newcomer "
               f"effects (same decomposition), {ctx}", cb, w, "ratio_split_newcomer", digits=2)
            fm(M, S, f"CalibMmatchP{p}{V}", f"one-sided multiplier of the upper half of the 95% interval at the "
               f"estimated components (averaged members, plain components, Gaussian effects), {ctx}", cb, w, "m_match",
               digits=2)
            fm(M, S, f"CalibHiMatchP{p}{V}", f"calibrated upper bound diff + m (hi - diff) with that multiplier, {ctx}",
               cb, w, "hi_match", signed=True)
            fm(M, S, f"CalibMconsP{p}{V}", f"largest one-sided multiplier over the eight model variants at the "
               f"estimated components (averaged or additive members x plain or noise-corrected components x "
               f"Gaussian or t3 effects), {ctx}", cb, w, "m_cons", digits=2)
            ft(M, S, f"CalibConsVariantP{p}{V}", f"variant giving that largest multiplier, {ctx}", cb, w, "cons_variant")
            fm(M, S, f"CalibHiConsP{p}{V}", f"calibrated upper bound with the largest multiplier of the eight variants, "
               f"{ctx}", cb, w, "hi_cons", signed=True)
            fm(M, S, f"CalibHiMostP{p}{V}", f"most conservative calibrated upper bound: the larger of the eight-variant "
               f"bound and the equal-effects bound (\\CoverageMupMax), {ctx}", cb, w, "hi_most", signed=True)
    rest = ["P2", "P3", "P4", "P5", "P6"]
    for col, nm, desc in (("hi_match", "HiMatch", "matching calibrated upper bound"),
                          ("hi_cons", "HiCons", "eight-variant calibrated upper bound"),
                          ("hi_most", "HiMost", "most conservative calibrated upper bound")):
        for agg in ("min", "max"):
            fm(M, S, f"Calib{nm}{agg.capitalize()}Spec", f"{'smallest' if agg == 'min' else 'largest'} {desc} over "
               "P1-P6, as specified", cb, {"version": "spec"}, col, agg=agg, signed=True)
    for agg in ("min", "max"):
        fm(M, S, f"CalibRatioRest{agg.capitalize()}Spec", f"{'smallest' if agg == 'min' else 'largest'} member/newcomer "
           "SD ratio over P2-P6, as specified", cb, {"version": "spec", "label": rest}, "ratio_member_newcomer", agg=agg,
           digits=2)
        fm(M, S, f"CalibMmatchRest{agg.capitalize()}Spec", f"{'smallest' if agg == 'min' else 'largest'} matching "
           "multiplier over P2-P6, as specified", cb, {"version": "spec", "label": rest}, "m_match", agg=agg, digits=2)
        fm(M, S, f"CalibMconsRest{agg.capitalize()}Spec", f"{'smallest' if agg == 'min' else 'largest'} eight-variant "
           "multiplier over P2-P6, as specified", cb, {"version": "spec", "label": rest}, "m_cons", agg=agg, digits=2)
    cg = f"{SX}/calibration_grid.csv"
    for model, nm, desc in (("averaged", "Averaged", "member effects averaged within a coalition (lambda = 1, the "
                             "generator of experiments/coverage_sim.py)"),
                            ("additive", "Additive", "member effects added within a coalition (lambda = 12/7)"),
                            ("stress", "Stress", "lambda = 2")):
        w = {"model": f"coverage_sim settings, {model}"}
        for col, cw in (("m95", "Mtwo"), ("m_up", "Mup")):
            for agg in ("min", "max"):
                fm(M, S, f"CalibGrid{nm}{cw}{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} "
                   f"{'two-sided multiplier m95' if col == 'm95' else 'one-sided multiplier of the upper bound'} over the "
                   f"12 crossed settings of experiments/coverage_sim.py (member SD = newcomer SD), {desc}", cg, w, col,
                   agg=agg, digits=2)
    fm(M, S, "CoverageMupMax", "largest one-sided multiplier of the upper half of the 95% interval (upper bound alone "
       "holds with probability 0.975) over the 12 crossed settings of experiments/coverage_sim.py; the generic "
       "multiplier of \\CalibHiP...", COV, {"crossed_member_effect": 1}, "m_upper975", agg="max", digits=2)


# --------------------------------------------------------------------------- 9. leads
def m_leads(M):
    S = "9. Cells in which a joint head leads the newcomer-only head"
    ls = f"{SX}/leads_summary.csv"
    for v in ("spec", "fitted", "shared"):
        for scope, sw in (("matched control", "Mc"), ("any joint head", "Any"),
                          ("matched control, R and Rnf, b <= 20", "McSmall")):
            for stat, nm, desc in (("n_positive", "Positive", "cells with a positive mean difference"),
                                   ("n_excludes_zero", "Excl", "of these, cells whose unadjusted 95% interval lies "
                                    "above zero"),
                                   ("n_touches_zero", "Touch", "cells whose lower bound prints as 0.000")):
                fm(M, S, f"Leads{nm}{sw}{VWORD[v]}", f"{desc}; scope {scope} (secondary family, 162 cells), {VDESC[v]}",
                   ls, {"version": v, "scope": scope, "statistic": stat}, "value", digits=0)
    sc = f"{SX}/secondary.csv"
    for tier in ("R", "Rnf", "H"):
        for b in (10, 20):
            for v in ("spec", "fitted", "shared"):
                ci(M, S, f"LeadMatchedControl{tier}{BUDGET_WORD[b]}{VWORD[v]}", f"matched control minus newcomer-only "
                   f"head (AUC), tier {tier}, b = {b}, {VDESC[v]}; unadjusted 95% t interval", sc,
                   {"version": v, "tier": tier, "system": "Matched control", "b": b})
    ss = f"{SX}/secondary_summary.csv"
    fm(M, S, "SecondaryHolmTcrit", "absolute t (3 degrees of freedom) needed at the first Holm step of the 162 two-sided "
       "tests of the secondary family", ss, {"version": "spec", "statistic": "holm_t_crit"}, "value", digits=1)
    fm(M, S, "SecondaryMaxAbsT", "largest absolute t statistic in the secondary family (as specified)", ss,
       {"version": "spec", "statistic": "max_abs_t"}, "value", digits=1)
    ft(M, S, "SecondaryMaxAbsTCell", "cell with that largest absolute t", ss, {"version": "spec",
       "statistic": "max_abs_t_cell"}, "value")


# --------------------------------------------------------------------------- 10. coalition size
KWORD = {1: "One", 2: "Two", 3: "Three"}


def m_coalsize(M):
    S = "10. Joint head minus newcomer-only head by coalition size"
    cs = f"{SX}/coalition_size.csv"
    cells = [(lab, sysn, tier, b) for lab, sysn, tier, b in _primary_rows()]
    for lab, sysn, tier, b in cells:
        for k in (1, 2, 3):
            ci(M, S, f"CoalSizeP{PW[lab]}K{KWORD[k]}", f"{lab} contrast ({sysn} minus newcomer-only head, tier {tier}, "
               f"b = {b}) restricted to coalitions of {k} member(s), as specified; mean of newcomer cluster means", cs,
               {"version": "spec", "tier": tier, "system": sysn, "b": b, "k": k})
    for tier in ("R", "Rnf"):
        for k in (1, 2, 3):
            ci(M, S, f"CoalSizeMatchedControl{tier}twentyK{KWORD[k]}", f"matched control minus newcomer-only head, tier "
               f"{tier}, b = 20, coalitions of {k} member(s), as specified", cs,
               {"version": "spec", "tier": tier, "system": "Matched control", "b": 20, "k": k})


# --------------------------------------------------------------------------- 11. sign correction without channels
def m_signfix(M):
    S = "11. Sign correction without the newcomer's channels"
    sc = f"{SX}/sign_correction.csv"
    for sysn, other, nm in (("Probe flip", "Native fusion", "ProbeFlip"), ("SUMMA + probe sign", "SUMMA", "SummaSign")):
        for tier in ("R", "Rnf", "H"):
            for b in (10, 20, 50, 100, 200, 500):
                ci(M, S, f"SignFix{nm}{tier}{BUDGET_WORD[b]}", f"{sysn} minus {other} (AUC), tier {tier}, b = {b}, as "
                   "specified; mean of newcomer cluster means", sc,
                   {"version": "spec", "tier": tier, "system": sysn, "b": b})
            w = {"version": "spec", "tier": tier, "system": sysn, "b": [20, 50, 100, 200, 500]}
            for agg in ("min", "max"):
                fm(M, S, f"SignFix{nm}{tier}{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} mean of "
                   f"{sysn} minus {other}, tier {tier}, over b = 20-500", sc, w, "mean", agg=agg, signed=True)


# --------------------------------------------------------------------------- 12. positive control by capture
PC_NAME = [("SNI-CIDS as published", "Newcomer-only head", "SniPub"),
           ("SNI-CIDS + local channels", "Newcomer-only head", "SniLocal"),
           ("Certified joint head", "Newcomer-only head", "Certified"),
           ("Sign-constrained joint head", "Newcomer-only head", "SignConstrained"),
           ("Matched control", "Newcomer-only head", "Matched"),
           ("SNI-CIDS as published", "Certified joint head", "SniPubVsCertified")]
CAPWORD = {"TON": "Ton", "UNSW": "Unsw", "both": "Both"}
PCB = {0: "zero", 10: "ten", 20: "twenty", 50: "fifty", 100: "hundred", 200: "twohundred", 500: "fivehundred"}


def m_pc(M):
    S = "12. Positive control (tier Rs) by capture"
    pc = f"{SX}/positive_control.csv"
    for sysn, other, nm in PC_NAME:
        for cap, cw in CAPWORD.items():
            for b, bw in PCB.items():
                w = {"system": sysn, "other": other, "b": b, "capture": cap}
                base = f"Pc{nm}{cw}{bw}"
                if cap == "both":
                    desc = (f"{sysn} minus {other} (AUC), tier Rs, b = {b}: mean of the two capture means (ToN-IoT and "
                            "UNSW-NB15 parts)")
                    fm(M, S, base, desc, pc, w, "mean", signed=True)
                    fm(M, S, base + "RangeLo", f"smaller of the two capture means of \\{base}", pc, w, "range_lo",
                       signed=True)
                    fm(M, S, base + "RangeHi", f"larger of the two capture means of \\{base}", pc, w, "range_hi",
                       signed=True)
                else:
                    desc = (f"{sysn} minus {other} (AUC), tier Rs, {cap} parts, b = {b}: mean of the four part means "
                            "(unit = newcomer part, mean over its coalitions and splits 1-4); interval: t on the four "
                            "part means, df = 3, descriptive because parts of one capture are dependent")
                    ci(M, S, base, desc, pc, w)
                    fm(M, S, base + "NegUnits", f"part-split units (of 16) with a negative difference, {base}", pc, w,
                       "n_units_negative", digits=0)


# --------------------------------------------------------------------------- 13. protocol
PT = {"R": "R", "Rnf": "Rnf", "H": "H", "Rt": "Rt", "Rs": "Rs", "heart": "Heart", "R+Rnf+H": "Het"}
PB = {10: "ten", 20: "twenty", 50: "fifty", 200: "twohundred"}
SELB = [20, 50, 200]          # budgets of the round-3 range macros (b = 10 has its own cell macros)
GATED_P = (("P-switch", "", "Switch", "P-default (matched control with the newcomer fallback)"),
           ("P-switchN", "N", "SwitchN", "the newcomer-only head with its own fallback"),
           ("P-member", "M", "Member", "the newcomer-only head; SNI-CIDS as published runs on the sub-coalition of "
            "members whose own probe AUC reaches tau"))


def _budgets(tier):
    return [10, 20, 50] if tier in ("heart", "Heart") else [10, 20, 50, 200]


def m_protocol(M):
    S = "13. Resemblance check and onboarding protocols"
    pt = f"{SX}/protocol_tau.csv"
    pr = f"{SX}/protocol_rates.csv"
    for proto, nw, _, fallback in GATED_P:
        w0 = {"protocol": proto, "selected": True}
        fm(M, S, f"ProtoTau{nw}", f"threshold tau of {proto} (gate passed: SNI-CIDS as published; otherwise {fallback}) "
           "chosen on split 0 (tiers R, Rnf, H, Rt; grid 0.60-0.95; highest mean AUC over tiers and b = 20, 50, 200; "
           "smallest tau among ties)", pt, w0, "tau", digits=2)
        fm(M, S, f"ProtoTau{nw}FiresSplitZero", f"configurations of split 0 (tiers R, Rnf, H, Rt, b = 20, 50, 200; 336 in "
           f"all) in which {proto} fires at its chosen tau", pt, w0, "fires_split0", digits=0)
        for tier, tw in PT.items():
            for b in _budgets(tier):
                fm(M, S, f"ProtoFire{nw}{tw}{PB[b]}", f"percentage of configurations (splits 1-4) in which {proto} uses "
                   f"SNI-CIDS as published, tier {tier}, b = {b}", pr, {"protocol": proto, "tier": tier, "b": b},
                   "pct_fires", digits=1)
                if proto == "P-member":
                    fm(M, S, f"ProtoMembersPassing{tw}{PB[b]}", f"percentage of coalition members whose own probe AUC "
                       f"reaches tau_M, tier {tier}, b = {b}", pr, {"protocol": proto, "tier": tier, "b": b},
                       "pct_members_passing", digits=1)
        for tier, tw in (("R+Rnf+H", "Het"), ("Rt", "Rt"), ("Rs", "Rs"), ("heart", "Heart")):
            bsel = [b for b in SELB if b in _budgets(tier)]
            for agg in ("min", "max"):
                fm(M, S, f"ProtoFire{nw}{tw}{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} firing "
                   f"percentage of {proto} over b = {', '.join(map(str, bsel))}, tier {tier}", pr,
                   {"protocol": proto, "tier": tier, "b": bsel}, "pct_fires", agg=agg, digits=1)
    pc = f"{SX}/protocol_contrasts.csv"
    protos = [(p, pw) for p, _, pw, _ in GATED_P] + [("P-default", "Default")]
    for proto, pw in protos:
        for other, ow in (("Newcomer-only head", "Newcomer"), ("SNI-CIDS as published", "SniPub"),
                          ("Certified joint head", "Certified"), (None, "Best")):
            if proto == "P-default" and ow == "Best":
                continue
            for tier in ("R", "Rnf", "H", "Rt", "Rs", "heart"):
                caps = [("all", "")] if tier != "Rs" else [("TON", "Ton"), ("UNSW", "Unsw"), ("both", "Both")]
                for cap, cw in caps:
                    for b in _budgets(tier):
                        if ow == "Certified" and tier != "heart":
                            continue
                        w = {"protocol": proto, "tier": tier, "b": b, "capture": cap}
                        w.update({"other_is_best_fixed": True} if other is None else {"other": other})
                        oname = "the best fixed system of the cell (chosen after the fact)" if other is None else other
                        base = f"Proto{pw}Vs{ow}{PT[tier]}{cw}{PB[b]}"
                        desc = (f"{proto} minus {oname} (AUC), tier {tier}"
                                f"{', ' + cap + ' parts' if cap in ('TON', 'UNSW') else ''}, b = {b}")
                        if cap == "both":
                            fm(M, S, base, desc + ": mean of the two capture means", pc, w, "mean", signed=True)
                            fm(M, S, base + "RangeLo", f"smaller capture mean of \\{base}", pc, w, "range_lo", signed=True)
                            fm(M, S, base + "RangeHi", f"larger capture mean of \\{base}", pc, w, "range_hi", signed=True)
                        else:
                            ci(M, S, base, desc + ("; mean of newcomer cluster means, 95% t interval (df = 3)" if cap ==
                                                   "all" else "; t on the four part means (descriptive)"), pc, w)
    for proto, pw in protos:
        for other, ow in (("Newcomer-only head", "Newcomer"), (None, "Best")):
            if proto == "P-default" and ow == "Best":
                continue
            for tiers, tw, cap in ((["R", "Rnf", "H"], "Het", "all"), (["Rt"], "Rt", "all"), (["Rs"], "Rs", "both"),
                                   (["heart"], "Heart", "all")):
                for bsel, bw in ((SELB, ""), ([10, 20, 50, 200], "AllB")):
                    w = {"protocol": proto, "tier": tiers, "capture": cap, "b": bsel}
                    w.update({"other_is_best_fixed": True} if other is None else {"other": other})
                    for agg in ("min", "max"):
                        fm(M, S, f"Proto{pw}Vs{ow}{tw}{bw}{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} "
                           f"mean difference {proto} minus {'the best fixed system' if other is None else other} over "
                           f"tier(s) {', '.join(tiers)}{' (mean of the two capture means)' if cap == 'both' else ''} and "
                           f"b = {', '.join(map(str, bsel))} (budgets present)", pc, w, "mean", agg=agg, signed=True)
    pm = f"{SX}/protocol_means.csv"
    for tier in ("R", "Rnf", "H", "Rt", "Rs", "heart"):
        for b in _budgets(tier):
            ft(M, S, f"ProtoBest{PT[tier]}{PB[b]}", f"best fixed system (highest mean AUC) in tier {tier}, b = {b}", pm,
               {"tier": tier, "b": b, "best_fixed": True}, "system")
    for b in _budgets("heart"):
        for sysn, sw in (("Newcomer-only head", "Newcomer"), ("Certified joint head", "Certified"),
                         ("SNI-CIDS as published", "SniPub"), ("P-switchN", "SwitchN"), ("P-member", "Member"),
                         ("Sign-constrained joint head", "SignConstrained"), ("Matched control", "Matched")):
            fm(M, S, f"HeartMean{sw}{PB[b]}", f"mean AUC of {sysn} on the clinical sites (mean of the four site means "
               f"over splits 1-4, equal to the plain mean over configurations), b = {b}", pm,
               {"tier": "heart", "b": b, "system": sysn}, "mean")
    rs = f"{SX}/resemblance_summary.csv"
    for tier in ("R", "Rnf", "H", "Rt", "Rs", "heart"):
        for b in _budgets(tier):
            for col, nm in (("min", "Min"), ("median", "Median"), ("q90", "Qninety"), ("max", "Max"),
                            ("pct_defined", "Defined")):
                fm(M, S, f"Resemb{nm}{PT[tier]}{PB[b]}", f"{col} of the resemblance statistic (mean probe AUC of the "
                   f"coalition's member detectors on the first b probe flows) over configurations with a two-class "
                   f"probe, tier {tier}, b = {b}, splits 1-4", rs, {"tier": tier, "b": b}, col,
                   digits=0 if col == "pct_defined" else 2)


def m_protocol_checks(M):
    S = "15. Protocol checks: tau curve, leave-one-capture-out, per-member gate under threats"
    cv = f"{SX}/protocol_tau_curve.csv"
    for proto, pw in (("P-switchN", "SwitchN"), ("P-member", "Member")):
        for tier in ("R", "Rnf", "H", "Rt", "Rs", "heart"):
            cap = "both" if tier == "Rs" else "all"
            for b in _budgets(tier):
                for tau in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
                    tw = "Tau" + letters(f"{int(round(tau * 100))}")
                    w = {"protocol": proto, "tier": tier, "b": b, "capture": cap, "tau": tau}
                    base = f"Curve{pw}{PT[tier]}{PB[b]}{tw}"
                    fm(M, S, base, f"{proto} at tau = {tau:.2f} minus the newcomer-only head (AUC), tier {tier}, b = {b}"
                       f"{' (mean of the two capture means)' if cap == 'both' else ' (mean of newcomer cluster means)'}",
                       cv, w, "mean", signed=True)
                    fm(M, S, base + "Fire", f"percentage of configurations in which {proto} borrows at tau = {tau:.2f}, "
                       f"tier {tier}, b = {b}", cv, w, "pct_fires", digits=0)
        w = {"protocol": proto, "tier": ["R", "Rnf", "H", "Rt", "heart"], "capture": "all"}
        for agg in ("min", "max"):
            fm(M, S, f"Curve{pw}NonRs{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} mean difference of "
               f"{proto} minus the newcomer-only head over tau in 0.60-0.95, tiers R, Rnf, H, Rt and the clinical sites, "
               "every budget", cv, w, "mean", agg=agg, signed=True)
    for tier in ("R", "Rnf", "H", "Rt", "heart"):
        w = {"protocol": "P-switchN", "tier": tier, "capture": "all"}
        for agg in ("min", "max"):
            fm(M, S, f"CurveSwitchN{PT[tier]}{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} mean "
               f"difference of P-switchN minus the newcomer-only head over tau in 0.60-0.95 and every budget, tier "
               f"{tier}", cv, w, "mean", agg=agg, signed=True)
    lo = f"{SX}/protocol_loco.csv"
    ls = f"{SX}/protocol_loco_selection.csv"
    lh = f"{SX}/protocol_loco_heads.csv"
    for train, test, tw in (("UNSW", "TON", "UnswToTon"), ("TON", "UNSW", "TonToUnsw")):
        ft(M, S, f"Loco{tw}Head", f"switch head chosen on the {train} parts of tier Rs (highest mean AUC of P-switchN over "
           "b = 20, 50, 200 among the joint heads of the Rs grid)", ls, {"train": train}, "head")
        fm(M, S, f"Loco{tw}Tau", f"tau chosen on the {train} parts (smallest among ties)", ls, {"train": train}, "tau",
           digits=2)
        for b in (10, 20, 50, 200):
            w = {"train": train, "b": b, "other": "Newcomer-only head"}
            ci(M, S, f"Loco{tw}VsNewcomer{PB[b]}", f"P-switchN with the head and tau chosen on the {train} parts minus "
               f"the newcomer-only head on the {test} parts (AUC), b = {b}; t on the four part means (descriptive)", lo, w)
            fm(M, S, f"Loco{tw}VsBest{PB[b]}", f"the same protocol minus the best fixed system of the {test} parts, "
               f"b = {b}", lo, {"train": train, "b": b, "other_is_best_fixed": True}, "mean", signed=True)
    for cap, cw in (("UNSW", "Unsw"), ("TON", "Ton")):
        for sysn, sw in (("SNI-CIDS as published", "SniPub"), ("SNI-CIDS + local channels", "SniLocal"),
                         ("Certified joint head", "Certified"), ("Matched control", "Matched")):
            fm(M, S, f"LocoHead{sw}{cw}", f"mean AUC of {sysn} on the {cap} parts over b = 20, 50, 200 (splits 1-4)", lh,
               {"capture": cap, "system": sysn}, "mean_auc_20_50_200", digits=5)
    th = f"{SX}/protocol_threats.csv"
    cw_ = {"clean": "Clean", "T1 inverted member": "Tone", "T1s selective inversion": "Tones",
           "T1c two colluding members": "Tonec"}
    for proto, pw in (("P-member", "Member"), ("P-switchN", "SwitchN")):
        for tier, caps in (("R", [("all", "")]), ("H", [("all", "")]),
                           ("Rs", [("TON", "Ton"), ("UNSW", "Unsw"), ("both", "Both")])):
            for cond, cdw in cw_.items():
                for b in (20, 50, 200):
                    for cap, cpw in caps:
                        w = {"protocol": proto, "tier": tier, "condition": cond, "b": b, "capture": cap}
                        base = f"Threat{pw}{cdw}{tier}{cpw}{PB[b]}"
                        desc = (f"{proto} minus the newcomer-only head (AUC) under {cond}, full coalitions, tier {tier}"
                                f"{', ' + cap + ' parts' if cap in ('TON', 'UNSW') else ''}, b = {b}")
                        if cap == "both":
                            fm(M, S, base, desc + " (mean of the two capture means)", th, w, "mean", signed=True)
                        else:
                            ci(M, S, base, desc, th, w)
                        if cap in ("all", "both"):
                            fm(M, S, base + "Fire", f"percentage of configurations in which {proto} borrows, {cond}, "
                               f"tier {tier}, b = {b}", th, w, "pct_fires", digits=0)
    tr = f"{SX}/protocol_threat_rows.csv"
    fm(M, S, "ThreatMemberNotExact", "threat configurations (tiers R, H, Rs; b = 20, 50, 200) in which an attacked member "
       "passed the per-member gate on a proper sub-coalition, so that no exact stored value exists (excluded)", tr,
       {"exactness": "not available"}, "b", agg="count", digits=0)
    fm(M, S, "ThreatMemberExact", "threat configurations in which every attacked member was excluded by the per-member "
       "gate (value exact from the clean store)", tr, {"exactness": "exact (attacked members excluded)"}, "b",
       agg="count", digits=0)


def m_calibration_ul(M):
    S = "16. Calibration at the upper confidence limit of the variance ratio"
    cb = f"{SX}/calibration_bounds.csv"
    for lab, sysn, tier, b in _primary_rows():
        for v in ("spec", "fitted", "shared"):
            w = {"label": lab, "version": v}
            ctx = f"{lab} ({sysn}, tier {tier}, b = {b}), {VDESC[v]}"
            V, p = VWORD[v], PW[lab]
            fm(M, S, f"CalibRatioUlP{p}{V}", f"one-sided 95% upper confidence limit of the member/newcomer SD ratio "
               f"(estimate times sqrt(F_0.95(3, 3))), {ctx}", cb, w, "ratio_upper95", digits=2)
            fm(M, S, f"CalibMulP{p}{V}", f"largest one-sided multiplier (averaged or additive members, Gaussian or t3) at "
               f"that ratio, split component at its estimate, {ctx}", cb, w, "m_ul", digits=2)
            fm(M, S, f"CalibHiUlP{p}{V}", f"calibrated upper bound at the upper-limit ratio, {ctx}", cb, w, "hi_ul",
               signed=True)
            fm(M, S, f"CalibHiMostUlP{p}{V}", f"larger of the upper-limit bound and the equal-effects bound, {ctx}", cb, w,
               "hi_most_ul", signed=True)
    for col, nm in (("hi_ul", "HiUl"), ("hi_most_ul", "HiMostUl")):
        for agg in ("min", "max"):
            fm(M, S, f"Calib{nm}{agg.capitalize()}Spec", f"{'smallest' if agg == 'min' else 'largest'} {col} over P1-P6, "
               "as specified", cb, {"version": "spec"}, col, agg=agg, signed=True)
    fm(M, S, "CalibFupper", "sqrt of the 0.95 quantile of F(3, 3), the factor from an estimated to an upper-limit SD ratio",
       cb, {"label": "P2", "version": "spec"}, "f_factor_ul", digits=2)


# --------------------------------------------------------------------------- 14. operating point
OPW = {"tpr_q99": "Tpr", "precision_q99": "Precision", "f1_q99": "Fone", "tpr_prev": "TprPrev",
       "precision_prev": "PrecisionPrev", "f1_prev": "FonePrev"}
OPDESC = {"tpr_q99": "true-positive rate at the 99th percentile of the system's own scores on U",
          "precision_q99": "precision at the 99th percentile of the system's own scores on U",
          "f1_q99": "F1 at the 99th percentile of the system's own scores on U",
          "tpr_prev": "true-positive rate at the prevalence-matched threshold (alert rate on U equal to the probe's "
                      "attack rate (n1 + 1)/(b + 2))",
          "precision_prev": "precision at the prevalence-matched threshold",
          "f1_prev": "F1 at the prevalence-matched threshold"}
OPSYS = [("Certified joint head", "Certified"), ("Certified joint head, newcomer fallback", "CertifiedFb"),
         ("Matched control", "Matched"), ("Matched control, newcomer fallback", "MatchedFb"),
         ("SNI-CIDS + local channels", "SniLocal"), ("SNI-CIDS as published", "SniPub")]


def m_operating(M):
    S = "14. Operating point (label-free thresholds of results/operating_point/rows.csv)"
    oc = f"{SX}/operating_point_contrasts.csv"
    if not os.path.exists(os.path.join(ROOT, oc)):
        return
    for met, mw in OPW.items():
        mdesc = OPDESC[met]
        for sysn, sw in OPSYS:
            for tier in ("R", "Rnf", "H", "Rs"):
                cap = "both" if tier == "Rs" else "all"
                for b in (10, 20, 50, 200):
                    w = {"metric": met, "tier": tier, "b": b, "system": sysn, "capture": cap}
                    base = f"Op{mw}{sw}{tier}{BUDGET_WORD[b]}"
                    desc = f"{mdesc}, {sysn} minus newcomer-only head, tier {tier}, b = {b}"
                    if tier == "Rs":
                        fm(M, S, base, desc + " (mean of the two capture means)", oc, w, "mean", signed=True)
                        fm(M, S, base + "RangeLo", f"smaller capture mean of \\{base}", oc, w, "range_lo", signed=True)
                        fm(M, S, base + "RangeHi", f"larger capture mean of \\{base}", oc, w, "range_hi", signed=True)
                    else:
                        ci(M, S, base, desc + "; mean of newcomer cluster means, 95% t interval (df = 3)", oc, w)
    opp = f"{SX}/operating_point_protocol.csv"
    for met, mw in OPW.items():
        for proto, pw in (("P-default", "Default"), ("P-switch", "Switch"), ("P-switchN", "SwitchN"),
                          ("P-member", "Member")):
            for tier in ("R", "Rnf", "H", "Rs"):
                cap = "both" if tier == "Rs" else "all"
                for b, bw in PB.items():
                    w = {"metric": met, "protocol": proto, "tier": tier, "b": b, "capture": cap}
                    base = f"OpProto{pw}{mw}{tier}{bw}"
                    desc = f"{OPDESC[met]}: {proto} minus newcomer-only head, tier {tier}, b = {b}"
                    if tier == "Rs":
                        fm(M, S, base, desc + " (mean of the two capture means)", opp, w, "mean", signed=True)
                        fm(M, S, base + "RangeLo", f"smaller capture mean of \\{base}", opp, w, "range_lo", signed=True)
                        fm(M, S, base + "RangeHi", f"larger capture mean of \\{base}", opp, w, "range_hi", signed=True)
                    else:
                        ci(M, S, base, desc, opp, w)

    ce = f"{SX}/operating_point_tpr_ceiling.csv"
    for tier in ("R", "H"):
        for T in (("UNSW", "BOT", "TON", "C18") if tier == "R" else ("NSL", "UNSW", "TON", "C17")):
            fm(M, S, f"OpTprCeiling{tier}{letters(T)}", f"largest possible TPR at the 99th percentile of U, 0.01/pi with pi "
               f"the evaluation attack rate of newcomer {T} in tier {tier} (mean over splits 1-4)", ce,
               {"tier": tier, "T": T}, "tpr_ceiling_q99", digits=3)
    for cap, cw in (("TON", "Ton"), ("UNSW", "Unsw")):
        fm(M, S, f"OpTprCeilingRs{cw}", f"largest possible TPR at the 99th percentile of U for the {cap} parts of tier Rs",
           ce, {"tier": "Rs", "T": [f"{cap}_P{j}" for j in range(1, 5)]}, "tpr_ceiling_q99", agg="mean", digits=3)


def write_doc():
    lines = ["# Macros of the statistical sensitivity analyses",
             "",
             "Generated by `experiments/make_numbers_stats.py` (called from `experiments/make_numbers.py`); do not edit "
             "by hand. Every macro is recomputed by `experiments/check_consistency.py` from the file, filter, column and "
             "aggregation given in the Source column. The CSV files are written by `experiments/exp_stats_extra.py` and "
             "`experiments/coverage_sim.py`.",
             "",
             "Conventions. A configuration is (tier, split, newcomer, coalition); a paired difference is averaged over "
             "coalitions to a newcomer-split unit and over splits 1-4 to a newcomer cluster mean; estimates are the mean "
             "of the cluster means and intervals are 95% t intervals on the cluster means with clusters - 1 degrees of "
             "freedom (3 with four clusters). AUC differences are joint head minus newcomer-only head. A probe is "
             "one-class when it holds no attack (n1 = 0) or only attacks (n1 = b); then the newcomer-only head returns "
             "the newcomer's Isolation Forest and every joint head the coalition's zero-label output. Versions: Spec = "
             "as specified (all configurations, identical to the published analysis); Fitted = configurations whose "
             "probe holds both classes (a newcomer without any two-class probe drops out); Shared = all configurations, "
             "difference set to zero where the probe holds one class. Fallback versions agree at every budget without "
             "one-class probes (b >= 50 in all tiers, b = 20 in tiers R and Rnf).",
             "",
             "Calibration (sections 3 and 8). Upper bounds are widened as diff + m (hi - diff), with m the one-sided "
             "multiplier for the upper bound alone to hold with probability 0.975 (m_upper975; the two-sided m95 of "
             "\\CoverageMmax applies to two-sided intervals only). Generic: the largest m of the equal-effects "
             "simulation (\\CoverageMupMax). Matching: m at the variance components estimated for the comparison "
             "(averaged member effects, plain fixed-effect SDs, Gaussian effects). Conservative: the largest m over eight "
             "variants at the estimated components. Most conservative: the larger of the conservative and generic "
             "bounds.",
             "",
             "Tier Rs (sections 12-14). Unit = newcomer part (mean over its coalitions and splits 1-4); per capture "
             "(ToN-IoT parts, UNSW-NB15 parts) the mean of the four part means with a t interval on them (df = 3), "
             "descriptive because parts of one capture are dependent; 'Both' = mean of the two capture means, with "
             "their range (RangeLo, RangeHi) and no interval. Protocols (section 13): resemblance = mean probe AUC of "
             "the coalition's member detectors on the first b probe flows (probe labels only); P-default = matched "
             "control with the newcomer's Isolation Forest fallback on one-class probes; P-switch = SNI-CIDS as "
             "published when the resemblance is at least \\ProtoTau, otherwise P-default; P-switchN = SNI-CIDS as "
             "published when the resemblance is at least \\ProtoTauN, otherwise the newcomer-only head (its own "
             "fallback on one-class probes); P-member = SNI-CIDS as published on the stored sub-coalition of the members "
             "whose own probe AUC is at least \\ProtoTauM, otherwise the newcomer-only head; each tau chosen on split 0 "
             "(tiers R, Rnf, H, Rt; b = 20, 50, 200) by the same rule. Tier names: Het = R, Rnf and H together; Heart = "
             "the four clinical sites (t on four site means). Budget words: ten, twenty, fifty, twohundred (the clinical "
             "grid has no b = 200). Threat macros (section 15) use the full coalitions of results/q5/threats.csv; "
             "conditions Clean, Tone (T1), Tones (T1s), Tonec (T1c).",
             ""]
    sec = None
    for s, name, text, meaning, src in NEW:
        if s != sec:
            lines += ["", f"## {s}", "", "| Macro | Value | Meaning | Source |", "|---|---|---|---|"]
            sec = s
        lines.append(f"| `\\{name}` | {text} | {meaning} | {src} |")
    os.makedirs(os.path.dirname(DOC), exist_ok=True)
    with open(DOC, "w") as f:
        f.write("\n".join(lines) + "\n")

def m_identification(M):
    """Proposition 2 (results/q2/partial_id.csv) and the sample size of the primary family
    (results/stats_extra/sample_size.csv), both written by experiments/exp_identification_power.py."""
    S = "16. Partial identification of relative orientations; sample size of the primary comparisons"
    pid = "results/q2/partial_id.csv"
    for t in TIERS:
        fm(M, S, f"PidIdentPct{t}", f"percentage of cross-member pairs of tier {t} (splits 1-4) whose within-class "
           f"share is below one half (Proposition 2: covariance sign = product of orientations)", pid, {"tier": t},
           "share_identified", digits=0, scale=100.0)
        fm(M, S, f"PidAgreeIdent{t}", f"sign agreement of covariance and class part, pairs with share below one half, "
           f"tier {t}", pid, {"tier": t}, "sign_agree_identified", digits=2)
        fm(M, S, f"PidAgreeUnident{t}", f"sign agreement of covariance and class part, pairs with share at least one "
           f"half, tier {t}", pid, {"tier": t}, "sign_agree_unidentified", digits=2)
        fm(M, S, f"PidMedianRho{t}", f"median within-class share of the cross-member pairs, tier {t}", pid,
           {"tier": t}, "median_rho", digits=2)
        fm(M, S, f"PidConnPct{t}", f"percentage of coalition configurations of tier {t} whose scorers are all joined "
           f"by cross-member pairs with share below one half", pid, {"tier": t}, "share_configs_connected", digits=0,
           scale=100.0)
    fm(M, S, "PidConfigsR", "coalition configurations per tier (splits 1-4)", pid, {"tier": "R"}, "n_configs",
       digits=0)
    ss = f"{SX}/sample_size.csv"
    for agg, w in (("min", "Min"), ("max", "Max")):
        fm(M, S, f"SsPowerEighty{w}", f"{agg} over P1-P6 of the true benefit detected with power 0.8 at the first "
           f"Holm step with four newcomers", ss, {}, "power80_holm", agg=agg, digits=3)
        for key, kw in (("02", "Two"), ("05", "Five"), ("01", "One")):
            fm(M, S, f"SsPlain{kw}{w}", f"{agg} over P1-P6 of the newcomers needed to detect 0.{key} AUC with power 0.8 "
               f"at the first Holm step, newcomer variability alone", ss, {}, f"n_plain_{key}", agg=agg, digits=0)
            fm(M, S, f"SsCrossed{kw}{w}", f"{agg} over P1-P6 of the newcomers needed to detect 0.{key} AUC with power "
               f"0.8 at the first Holm step, standard deviation times the crossed-layout factor", ss, {},
               f"n_crossed_{key}", agg=agg, digits=0)



def stats_macros(M):
    """All macros of experiments/exp_stats_extra.py and the coverage calibration; writes the documentation."""
    NEW.clear()
    if not os.path.isdir(os.path.join(ROOT, SX)):
        print("results/stats_extra missing: run python3 experiments/exp_stats_extra.py; stats macros skipped")
        return
    for f in (m_fallback, m_mde, m_calibration, m_secondary, m_published, m_f1, m_normal, m_calibration_est, m_leads,
              m_coalsize, m_signfix, m_pc, m_protocol, m_operating, m_protocol_checks, m_calibration_ul,
              m_identification):
        f(M)
    write_doc()
    print(f"stats macros: {len(NEW)} (documented in {os.path.relpath(DOC, ROOT)})")
