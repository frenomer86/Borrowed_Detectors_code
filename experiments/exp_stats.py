"""Regenerate every statistical output of the paper from the results store.

usage: python3 experiments/exp_stats.py [--wait] [--no-figures]

Tiers are analysed separately; unit = (tier, newcomer, split) mean over coalitions; tier interval = t on
the four newcomer cluster means (df = 3); cells with fewer than three clusters are not estimable; pooled
cross-tier figures are descriptive (six capture clusters, df = 5).  Every printed store number is logged
in a CellLog sidecar so that experiments/check_consistency.py recomputes it.

Tier Rs (positive control) is a data variant: never in the primary family or the main tables; its
clusters are the two captures (newcomer part = unit within a capture), so its rows in borrowing.csv and
contrasts.csv carry no t interval; results/stats/borrowing_rs.csv gives per-capture t intervals over the four
newcomer parts (df = 3) and the range of the two capture means.

Outputs
  results/stats/{means,contrasts,primary,pooled_descriptive,mixed,borrowing,borrowing_rs,newcomer}.csv
  paper/tables/tab_primary.tex, tab_main_{R,Rnf,H}.tex, tab_value_borrowing.tex,
  tab_supp_{ap,tpr1,ece}.tex, tab_supp_ablation.tex, tab_supp_newcomer.tex, tab_supp_dev.tex,
  tab_supp_variants.tex, tab_supp_contrasts.tex, tab_supp_mixed.tex (+ .cells.json sidecars)
  results/figures/fig_budget_curves.pdf, fig_value_of_borrowing.pdf (main text: the systems the text compares)
  results/figures/fig_budget_curves_full.pdf, fig_value_of_borrowing_full.pdf (extended versions: every system)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import stats as st  # noqa: E402
import palette as pal  # noqa: E402
from store import CellLog, recompute  # noqa: E402

OUT = os.path.join(ROOT, "results", "stats")
TAB = os.path.join(ROOT, "paper", "tables")
FIG = os.path.join(ROOT, "results", "figures")
SPL = [1, 2, 3, 4]
MAIN_TIERS = ["R", "Rnf", "H"]
SUPP_TIERS = ["Rc", "Hc", "Rt", "Rs"]
VARIANT_TABLE_TIERS = ["Rc", "Hc", "Rt"]   # tab_supp_variants and fig_value_of_borrowing; Rs (positive control,
                                            # similar networks) has its own outputs: results/stats/borrowing_rs.csv,
                                            # results/positive_control/ (experiments/exp_positive_control.py)
MAIN_B = [0, 10, 20, 50, 200, 500]
BORROW_B = [10, 20, 50, 100, 200, 500]
RS_B = [0] + BORROW_B                       # tier Rs: the zero-label outputs are compared as well
TIER_TITLE = {"R": "Tier R (NetFlow-v3, 46 features)", "Rnf": "Tier Rnf (tier R without TTL and window fields, 41 features)",
              "H": "Tier H (heterogeneous captures, 6 features)", "Rc": "Tier Rc (tier R, conflicting vectors kept)",
              "Hc": "Tier Hc (tier H, conflicting vectors kept)", "Rt": "Tier Rt (tier R, temporal newcomer roles)",
              "Rs": "Tier Rs (positive control: four random parts of one capture as members)"}

# display name -> candidate store names (first one present wins)
ALIASES = {
    "Certified joint head": ["Certified joint head", "VANE"],
    "Sign-constrained joint head": ["Sign-constrained joint head", "VANE sign-constrained"],
    "Matched control": ["Matched control", "Matched control (all channels, no polarity)"],
    "Local tree only": ["Local tree only", "Local only"],
    "HTL, all channels": ["HTL, all channels", "HTL all channels", "HTL (all channels)"],
    "Coalition ceiling": ["Coalition ceiling"],
    "Local ceiling": ["Local ceiling"],
}
FAMILIES = [
    ("Coalition only, orientation preserving",
     ["Native fusion", "Pooled", "Importance weighting", "CORAL", "DANN", "MDAN", "Multi-source SHOT-IM", "SML", "SUMMA"]),
    ("Coalition only, label oriented", ["Probe flip", "Probe-AUC weights", "SUMMA + probe sign"]),
    ("Newcomer only", ["Newcomer-only head", "Isolation Forest", "Local tree only"]),
    ("Joint heads", ["Matched control", "Certified joint head", "Sign-constrained joint head", "HTL, all channels",
                     "SNI-CIDS as published", "SNI-CIDS + local channels", "Pooled fine-tuning", "DANN fine-tuned",
                     "FedAvg + personal head"]),
]
JOINT = FAMILIES[3][1]
PUBLISHED = ["SNI-CIDS as published", "SNI-CIDS + local channels", "FedAvg + personal head", "HTL, all channels",
             "Pooled fine-tuning"]
CURVE_SYSTEMS = ["Certified joint head", "Matched control", "Newcomer-only head", "Local tree only",
                 "SNI-CIDS as published", "Pooled fine-tuning", "Probe flip", "Native fusion"]
NEWCOMER_SYSTEMS = ["Certified joint head", "Matched control", "Newcomer-only head", "Local tree only",
                    "SNI-CIDS as published"]
METRIC_NAME = {"auc": "AUC", "ap": "average precision", "tpr1": "true-positive rate at a 1\\% false-positive rate",
               "ece": "expected calibration error (lower is better)", "f1": "F1"}
LIMITS = {"auc": (0.0, 1.0), "ap": (0.0, 1.0), "tpr1": (0.0, 1.0), "tpr01": (0.0, 1.0), "ece": (0.0, 1.0), "f1": (0.0, 1.0)}


# --------------------------------------------------------------------------- helpers
def fmt(v, digits=3, signed=False):
    """Identical to check_consistency.fmt_val."""
    if not np.isfinite(v):
        return "n/a"
    t = f"{v:.{digits}f}"
    if signed and v > 0:
        t = "+" + t
    return t


def esc(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


class Ctx:
    def __init__(self, df):
        self.df = df
        self.systems = set(df.system.unique())
        self.tiers = [t for t in MAIN_TIERS + SUPP_TIERS if t in set(df.tier.unique())]
        self.mismatch = []

    def name(self, display):
        for c in ALIASES.get(display, [display]):
            if c in self.systems:
                return c
        return None

    def present(self, displays):
        return [d for d in displays if self.name(d) is not None]


def metric_columns(df):
    cols = set(df.columns)
    m = {"auc": "auc", "ap": "ap", "ece": "ece", "f1": "f1"}
    for cand in ("tpr1", "tpr_1", "tpr_fpr1", "tpr_fpr_1", "tpr_at_fpr1", "tpr@1", "tpr_fpr0.01", "tpr_fpr001", "tpr100"):
        if cand in cols:
            m["tpr1"] = cand
            break
    for cand in ("tpr01", "tpr_01", "tpr_fpr01", "tpr_fpr_01", "tpr_at_fpr01", "tpr@0.1", "tpr_fpr0.001", "tpr1000"):
        if cand in cols:
            m["tpr01"] = cand
            break
    return {k: v for k, v in m.items() if v in cols}


def load(wait=False, timeout_s=4 * 3600):
    from store import load_store
    need = [f"{t}_{s}_{g}.parquet" for t in ("R", "Rnf", "H") for s in range(5) for g in ("vane", "base", "deep")]
    t0 = time.time()
    while True:
        have = {os.path.basename(f) for f in glob.glob(os.path.join(ROOT, "results", "grid", "*.parquet"))}
        missing = [f for f in need if f not in have]
        if not wait or not missing:
            break
        if time.time() - t0 > timeout_s:
            print("timeout waiting for", missing[:5])
            break
        print(f"waiting for {len(missing)} grid files, e.g. {missing[:3]}", flush=True)
        time.sleep(120)
    df = load_store()
    df = df[df.tier != "heart"].copy()
    return df, missing


# --------------------------------------------------------------------------- core cells
def mean_cell(C, tier, display, metric, b, mcol, splits=SPL, level=0.95):
    s = C.name(display)
    if s is None:
        return None
    u = st.unit_values(C.df, s, mcol, tier, b, splits)
    if u.empty:
        return None
    cm = st.cluster_means(u)
    r = st.t_interval(cm.values, level)
    lo, hi, tr = st.clip_range(r["lo"], r["hi"], *LIMITS.get(metric, (-np.inf, np.inf)))
    r.update(lo=lo, hi=hi, truncated=tr, store=s, units=len(u), cm=cm.to_dict())
    return r


def diff_cell(C, tier, a_disp, b_disp, metric, b, mcol, splits=SPL):
    a, o = C.name(a_disp), C.name(b_disp)
    if a is None or o is None:
        return None
    u = st.unit_diffs(C.df, a, o, mcol, tier, b, splits)
    if u.empty:
        return None
    cm = st.cluster_means(u)
    r = st.t_interval(cm.values, 0.95)
    r90 = st.t_interval(cm.values, 0.90)
    lo, hi, tr = st.clip_range(r["lo"], r["hi"], -1.0, 1.0)
    r.update(lo=lo, hi=hi, truncated=tr, lo90=r90["lo"], hi90=r90["hi"], equivalent=st.equivalent(cm.values),
             p_one=st.one_sided_p(cm.values), store=a, other=o, units=len(u), n_cfg=int(u.n_cfg.sum()),
             cm=cm.to_dict(), u=u)
    return r


def log_mean(C, log, r, tier, metric, mcol, b, splits=SPL, T=None):
    """Record a printed mean; agg unit_mean reproduces the cluster-mean average when units are complete."""
    txt = fmt(r["mean"])
    q = dict(tier=tier, system=r["store"], b=int(b), splits=list(splits))
    if T is not None:
        q["T"] = T
    v = recompute(C.df, mcol, q, "unit_mean")
    agg = "unit_mean"
    if fmt(v) != txt:
        C.mismatch.append((log.stem, q, txt, fmt(v)))
        agg = "skip"
    log.add(txt, mcol, q, agg=agg, digits=3)
    return txt


def log_diff(C, log, r, tier, mcol, b, splits=SPL):
    txt = fmt(r["mean"], signed=True)
    q = dict(tier=tier, system=r["store"], other=r["other"], b=int(b), splits=list(splits))
    v = recompute(C.df, mcol, q, "paired_diff")
    agg = "paired_diff"
    if fmt(v, signed=True) != txt:
        C.mismatch.append((log.stem, q, txt, fmt(v, signed=True)))
        agg = "skip"
    log.add(txt, mcol, q, agg=agg, digits=3, signed=True)
    return txt


def interval_txt(log, mcol, lo, hi, signed=False):
    a, b_ = fmt(lo, signed=signed), fmt(hi, signed=signed)
    log.add(a, mcol, {}, agg="skip", digits=3, signed=signed)
    log.add(b_, mcol, {}, agg="skip", digits=3, signed=signed)
    return f"[{a}, {b_}]"


def write(stem, lines):
    with open(os.path.join(TAB, f"{stem}.tex"), "w") as f:
        f.write(CellLog.header(stem) + "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- tables
UNIT_NOTE = (r"Each entry is the mean of the four newcomer cluster means (a newcomer's mean over its coalitions "
             r"and splits 1--4); brackets give the 95\% $t$ interval on the four cluster means (3 degrees of "
             r"freedom), truncated to the range of the metric. ``n.e.'' marks cells with fewer than three "
             r"clusters, where no interval is estimable.")
LOCAL_NOTE = (r" Local tree only returns the probe's attack rate as a constant score when the probe holds fewer than "
              r"three flows of either class.")


def means_table(C, stem, label, metric, mcol, tiers, budgets, caption, systems_by_family=FAMILIES, ceilings=True):
    log = CellLog(stem)
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{l{'c' * len(budgets)}}}",
             r"\toprule", "System & " + " & ".join(f"$b={b}$" for b in budgets) + r" \\", r"\midrule"]
    rows = []
    for ti, tier in enumerate(tiers):
        if len(tiers) > 1:
            lines.append(rf"\multicolumn{{{len(budgets) + 1}}}{{l}}{{\textbf{{{esc(TIER_TITLE.get(tier, tier))}}}}} \\")
        for fam, names in systems_by_family:
            names = C.present(names)
            if not names:
                continue
            if fam:
                lines.append(rf"\multicolumn{{{len(budgets) + 1}}}{{l}}{{\textit{{{esc(fam)}}}}} \\")
            for disp in names:
                cells = []
                anyv = False
                for b in budgets:
                    r = mean_cell(C, tier, disp, metric, b, mcol)
                    if r is None:
                        cells.append("--")
                        continue
                    anyv = True
                    rows.append(dict(tier=tier, system=disp, store=r["store"], metric=metric, b=b, mean=r["mean"],
                                     lo=r["lo"], hi=r["hi"], n_clusters=r["n"], truncated=r["truncated"]))
                    if not r["estimable"]:
                        cells.append(rf"n.e.\,{{\tiny({r['n']})}}")
                        continue
                    m = log_mean(C, log, r, tier, metric, mcol, b)
                    cells.append(m + r"\,{\tiny" + interval_txt(log, mcol, r["lo"], r["hi"]) + "}")
                if anyv:
                    lines.append(esc(disp) + " & " + " & ".join(cells) + r" \\")
        if ceilings:
            parts = []
            for disp in ("Coalition ceiling", "Local ceiling"):
                r = mean_cell(C, tier, disp, metric, 5000, mcol)
                if r is None:
                    continue
                if r["estimable"]:
                    parts.append(f"{disp.lower()} " + log_mean(C, log, r, tier, metric, mcol, 5000) + r"\,{\tiny"
                                 + interval_txt(log, mcol, r["lo"], r["hi"]) + "}")
                rows.append(dict(tier=tier, system=disp, store=r["store"], metric=metric, b=5000, mean=r["mean"],
                                 lo=r["lo"], hi=r["hi"], n_clusters=r["n"], truncated=r["truncated"]))
            if parts:
                lines.append(rf"\multicolumn{{{len(budgets) + 1}}}{{l}}{{\quad Whole probe pool (5{{,}}000 labels): "
                             + "; ".join(parts) + r"} \\")
        lines.append(r"\bottomrule" if ti == len(tiers) - 1 else r"\midrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    write(stem, lines)
    log.save(TAB)
    return rows


def _m90_crossed():
    """Largest 90%-interval multiplier over the crossed settings of the coverage simulation."""
    path = os.path.join(ROOT, "results", "stats", "coverage_sim.csv")
    cs = pd.read_csv(path)
    return float(cs[cs.crossed_member_effect > 0].m_cover90.max())


M90_CROSSED = None


def borrowing_table(C, mcol, tiers, budgets):
    global M90_CROSSED
    if M90_CROSSED is None:
        M90_CROSSED = _m90_crossed()
    stem = "tab_value_borrowing"
    log = CellLog(stem)
    ref = "Newcomer-only head"
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Value of borrowing: AUC of each joint head minus the newcomer-only head, paired within each "
             r"configuration and averaged to newcomer cluster means over splits 1--4. Brackets give the 95\% $t$ "
             r"interval on the four cluster means (3 degrees of freedom). Intervals are unadjusted and not calibrated for "
             r"the crossed design, so their upper ends are not the largest benefit compatible with the data; the "
             r"calibrated bounds of the primary comparisons are in the calibration table. "
             r"$\approx$ marks differences whose 90\% interval lies inside $\pm0.01$ AUC even after widening by the "
             r"largest crossed-layout multiplier of the coverage simulation; $\sim$ marks differences whose 90\% "
             r"interval lies inside $\pm0.01$ only before that widening; ``n.e.'' marks cells with fewer than three "
             r"clusters.}",
             r"\label{tab:borrowing}", rf"\begin{{tabular}}{{l{'c' * len(budgets)}}}", r"\toprule",
             "Joint head & " + " & ".join(f"$b={b}$" for b in budgets) + r" \\", r"\midrule"]
    rows = []
    for ti, tier in enumerate(tiers):
        lines.append(rf"\multicolumn{{{len(budgets) + 1}}}{{l}}{{\textbf{{{esc(TIER_TITLE.get(tier, tier))}}}}} \\")
        for disp in C.present(JOINT):
            cells = []
            anyv = False
            for b in budgets:
                r = diff_cell(C, tier, disp, ref, "auc", b, mcol)
                if r is None:
                    cells.append("--")
                    continue
                anyv = True
                rows.append(dict(tier=tier, system=disp, b=b, mean=r["mean"], lo=r["lo"], hi=r["hi"], lo90=r["lo90"],
                                 hi90=r["hi90"], equivalent=r["equivalent"], n_clusters=r["n"], n_cfg=r["n_cfg"],
                                 largest_benefit=r["hi"] if r["estimable"] else np.nan))
                if not r["estimable"]:
                    cells.append(rf"n.e.\,{{\tiny({r['n']})}}")
                    continue
                txt = log_diff(C, log, r, tier, mcol, b) + r"\,{\tiny" + interval_txt(log, mcol, r["lo"], r["hi"], True) + "}"
                if r["equivalent"]:
                    h90 = (r["hi90"] - r["lo90"]) / 2
                    cal_ok = (r["mean"] - M90_CROSSED * h90 > -0.01) and (r["mean"] + M90_CROSSED * h90 < 0.01)
                    txt += r"\,$\approx$" if cal_ok else r"\,$\sim$"
                cells.append(txt)
            if anyv:
                lines.append(esc(disp) + " & " + " & ".join(cells) + r" \\")
        lines.append(r"\bottomrule" if ti == len(tiers) - 1 else r"\midrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    write(stem, lines)
    log.save(TAB)
    return rows


def best_published(C):
    """'Best published integration method' as fixed on split 0 by the systems agent."""
    path = os.path.join(ROOT, "results", "tuning", "split0_choices.json")
    if os.path.exists(path):
        j = json.load(open(path))

        def find(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    kl = k.lower()
                    if ("best" in kl and "publish" in kl) or kl in ("best_integration", "best_published_integration"):
                        if isinstance(v, str):
                            return v
                        if isinstance(v, dict):
                            for kk in ("system", "name", "method"):
                                if isinstance(v.get(kk), str):
                                    return v[kk]
                    r = find(v)
                    if r:
                        return r
            return None
        name = find(j)
        if name:
            for disp in PUBLISHED:
                if name == disp or name in ALIASES.get(disp, []):
                    return disp, "split0_choices.json"
            return name, "split0_choices.json"
    best, val = None, -np.inf
    for disp in PUBLISHED:
        s = C.name(disp)
        if s is None:
            continue
        d = C.df[(C.df.system == s) & (C.df.b == 20) & (C.df.split == 0) & C.df.tier.isin(["R", "H"])]
        if len(d) and d.auc.mean() > val:
            best, val = disp, d.auc.mean()
    return best, "computed from split 0 of the store (split0_choices.json missing)"


def primary(C, mcol):
    stem = "tab_primary"
    log = CellLog(stem)
    bp, src = best_published(C)
    spec = [("P1", "Certified joint head", "R", 10), ("P2", "Certified joint head", "R", 50),
            ("P3", "Certified joint head", "H", 10), ("P4", "Certified joint head", "H", 50),
            ("P5", bp, "R", 20), ("P6", bp, "H", 20)]
    rows = []
    for lab, disp, tier, b in spec:
        r = diff_cell(C, tier, disp, "Newcomer-only head", "auc", b, mcol) if disp else None
        rows.append(dict(label=lab, system=disp, tier=tier, b=b, r=r))
    ps = [x["r"]["p_one"] if x["r"] is not None else np.nan for x in rows]
    adj = st.holm(ps)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{Pre-specified primary comparisons (one-sided, H$_1$: joint head minus newcomer-only head "
             r"$>0$ AUC). The difference is paired within configurations and averaged to the four newcomer cluster "
             r"means of the tier over splits 1--4; the interval is the two-sided 95\% $t$ interval on those means "
             r"(3 degrees of freedom), whose upper end is not calibrated for the crossed design; the calibrated bounds "
             r"are given in Section~\ref{sec:res-q3}. $p$ is the "
             r"one-sided $t$ test, adjusted by Holm's procedure over the six comparisons. The best published "
             rf"integration method ({esc(bp or 'n/a')}) is the one with the highest mean AUC at $b=20$ on the "
             r"development split (split 0) under the original tuning grids; Table~\ref{tab:fallback} repeats the "
             r"comparisons with a shared fallback for one-class probes.}", r"\label{tab:primary}", r"\begin{tabular}{llccccccc}", r"\toprule",
             r"& Joint head & Tier & $b$ & Clusters & Difference & 95\% interval & $p$ & Holm $p$ \\", r"\midrule"]
    out = []
    for x, pa in zip(rows, adj):
        r = x["r"]
        if r is None:
            lines.append(f"{x['label']} & {esc(x['system'] or 'n/a')} & {x['tier']} & {x['b']} & 0 & -- & -- & -- & -- \\\\")
            out.append(dict(label=x["label"], system=x["system"], tier=x["tier"], b=x["b"], n_clusters=0))
            continue
        if not r["estimable"]:
            lines.append(f"{x['label']} & {esc(x['system'])} & {x['tier']} & {x['b']} & {r['n']} & n.e. & -- & -- & -- \\\\")
        else:
            d = log_diff(C, log, r, x["tier"], mcol, x["b"])
            iv = interval_txt(log, mcol, r["lo"], r["hi"], True)
            lines.append(f"{x['label']} & {esc(x['system'])} & {x['tier']} & {x['b']} & {r['n']} & {d} & {iv} & "
                         f"{r['p_one']:.3f} & {pa:.3f} \\\\")
        out.append(dict(label=x["label"], system=x["system"], store=r["store"], tier=x["tier"], b=x["b"],
                        n_clusters=r["n"], mean=r["mean"], lo95=r["lo"], hi95=r["hi"], largest_benefit=r["hi"],
                        lo90=r["lo90"], hi90=r["hi90"], equivalent=r["equivalent"], p_one_sided=r["p_one"],
                        p_holm=pa, supported=bool(np.isfinite(pa) and pa < 0.05), best_published_source=src))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write(stem, lines)
    log.save(TAB)
    return pd.DataFrame(out)


def ablation_table(C, mcol, tiers, budgets):
    """Certified joint head and its ablations; store names 'VANE <suffix>' are shown as 'Certified head <suffix>'."""
    disp = []
    for s_ in sorted(C.systems):
        for pre in ("VANE ", "Certified joint head "):
            if s_.startswith(pre) and s_ not in ("VANE sign-constrained",):
                d = "Certified head " + s_[len(pre):]
                ALIASES[d] = [s_]
                disp.append(d)
    fam = [("", C.present(["Certified joint head", "Sign-constrained joint head"]) + disp)]
    return means_table(C, "tab_supp_ablation", "tab:supp_ablation", "auc", mcol, tiers, budgets,
                       "AUC of the certified joint head and its ablations. -sync: no unlabeled synchronization; "
                       "-prior: uniform instead of coalition prior; -gate: no certification gate; -pooled: no pooled "
                       "detector; -local: no tree channel; -lin: no linear channel; explicit sign test: global sign "
                       "from a probe Mann-Whitney test; sign-pattern posterior: posterior over detector sign patterns; "
                       "z-score: z-scored logits instead of ranks. " + UNIT_NOTE, systems_by_family=fam,
                       ceilings=False)


def newcomer_table(C, mcol, tiers, budgets=(0, 20, 50, 200)):
    stem = "tab_supp_newcomer"
    log = CellLog(stem)
    systems = C.present(NEWCOMER_SYSTEMS)
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{AUC per newcomer: mean over the newcomer's coalitions and splits 1--4, with the range of the "
             r"four split means in brackets." + LOCAL_NOTE + "}", r"\label{tab:supp_newcomer}",
             rf"\begin{{tabular}}{{lll{'c' * len(budgets)}}}", r"\toprule",
             "Tier & Newcomer & System & " + " & ".join(f"$b={b}$" for b in budgets) + r" \\", r"\midrule"]
    rows = []
    for tier in tiers:
        Ts = sorted(C.df[C.df.tier == tier]["T"].unique(), key=lambda t: st.capture_of(tier, t))
        for T in Ts:
            first = True
            for disp in systems:
                s = C.name(disp)
                cells = []
                for b in budgets:
                    u = st.unit_values(C.df[C.df["T"] == T], s, mcol, tier, b)
                    if u.empty:
                        cells.append("--")
                        continue
                    r = dict(mean=float(u.v.mean()), store=s)
                    m = log_mean(C, log, r, tier, "auc", mcol, b, T=T)
                    lo, hi = fmt(u.v.min()), fmt(u.v.max())
                    log.add(lo, mcol, {}, agg="skip")
                    log.add(hi, mcol, {}, agg="skip")
                    cells.append(m + r"\,{\tiny[" + lo + ", " + hi + "]}")
                    rows.append(dict(tier=tier, T=T, system=disp, b=b, mean=r["mean"], min=u.v.min(), max=u.v.max()))
                lab = (tier, T) if first else ("", "")
                first = False
                lines.append(f"{lab[0]} & {lab[1]} & {esc(disp)} & " + " & ".join(cells) + r" \\")
            lines.append(r"\addlinespace[2pt]")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    write(stem, lines)
    log.save(TAB)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "newcomer.csv"), index=False)


def dev_table(C, mcol, tiers, budgets):
    stem = "tab_supp_dev"
    log = CellLog(stem)
    names = [d for fam, ds in FAMILIES for d in C.present(ds)]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Development split 0, used only to fix settings: mean AUC over the four newcomers and their "
             r"coalitions. One split per newcomer gives no basis for an interval." + LOCAL_NOTE + "}",
             r"\label{tab:supp_dev}", rf"\begin{{tabular}}{{l{'c' * (len(budgets) * len(tiers))}}}", r"\toprule",
             "System & " + " & ".join(rf"\multicolumn{{{len(budgets)}}}{{c}}{{{t}}}" for t in tiers) + r" \\",
             " & " + " & ".join(f"{b}" for _ in tiers for b in budgets) + r" \\", r"\midrule"]
    for disp in names:
        s = C.name(disp)
        cells = []
        for tier in tiers:
            for b in budgets:
                u = st.unit_values(C.df, s, mcol, tier, b, splits=[0])
                if u.empty:
                    cells.append("--")
                    continue
                cells.append(log_mean(C, log, dict(mean=float(u.v.mean()), store=s), tier, "auc", mcol, b, splits=[0]))
        lines.append(esc(disp) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write(stem, lines)
    log.save(TAB)


def contrasts(C, mcol, tiers, budgets):
    """Key contrasts of Q3 (CSV) and their extended table."""
    rows = []
    pairs = [(j, "Newcomer-only head") for j in JOINT] + \
            [("Certified joint head", "Sign-constrained joint head")] + \
            [("Newcomer-only head", p) for p in PUBLISHED]
    for tier in tiers:
        for a, o in pairs:
            for b in budgets:
                r = diff_cell(C, tier, a, o, "auc", b, mcol)
                if r is None:
                    continue
                mm = st.mixed_model(r["u"]) if tier in MAIN_TIERS else (np.nan,) * 3
                rows.append(dict(tier=tier, system=a, other=o, b=b, mean=r["mean"], lo95=r["lo"], hi95=r["hi"],
                                 lo90=r["lo90"], hi90=r["hi90"], equivalent=r["equivalent"], p_one=r["p_one"],
                                 n_clusters=r["n"], n_cfg=r["n_cfg"], truncated=r["truncated"],
                                 mm_est=mm[0], mm_lo=mm[1], mm_hi=mm[2]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    stem = "tab_supp_contrasts"
    log = CellLog(stem)
    show = [("Certified joint head", "Sign-constrained joint head")] + [("Newcomer-only head", p) for p in PUBLISHED]
    sb = [b for b in (10, 20, 50, 200) if b in budgets]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Further contrasts (AUC, paired within configurations, newcomer cluster means over splits 1--4, "
             r"95\% $t$ interval with 3 degrees of freedom). $\approx$: 90\% interval inside $\pm0.01$.}",
             r"\label{tab:supp_contrasts}", rf"\begin{{tabular}}{{ll{'c' * len(sb)}}}", r"\toprule",
             "Tier & Contrast & " + " & ".join(f"$b={b}$" for b in sb) + r" \\", r"\midrule"]
    tiers_shown = [t for t in tiers if t in MAIN_TIERS]
    for ti, tier in enumerate(tiers_shown):
        for a, o in show:
            if C.name(a) is None or C.name(o) is None:
                continue
            cells = []
            for b in sb:
                r = diff_cell(C, tier, a, o, "auc", b, mcol)
                if r is None:
                    cells.append("--")
                elif not r["estimable"]:
                    cells.append(rf"n.e.\,{{\tiny({r['n']})}}")
                else:
                    t = log_diff(C, log, r, tier, mcol, b) + r"\,{\tiny" + interval_txt(log, mcol, r["lo"], r["hi"], True) + "}"
                    cells.append(t + (r"\,$\approx$" if r["equivalent"] else ""))
            lines.append(f"{tier} & {esc(a)} $-$ {esc(o)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\bottomrule" if ti == len(tiers_shown) - 1 else r"\midrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    write(stem, lines)
    log.save(TAB)
    return df


def mixed_table(con, tiers):
    stem = "tab_supp_mixed"
    log = CellLog(stem)
    d = con[(con.other == "Newcomer-only head") & con.system.isin(["Certified joint head", "Matched control"])
            & con.b.isin([10, 20, 50, 200]) & con.tier.isin(tiers)]
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Sensitivity check: AUC difference to the newcomer-only head estimated by a linear mixed model "
             r"with random intercepts for the newcomer and for the split within the newcomer (REML, Wald 95\% "
             r"interval), next to the $t$ interval on cluster means used in the main text.}", r"\label{tab:supp_mixed}",
             r"\begin{tabular}{lllcc}", r"\toprule", r"Tier & Joint head & $b$ & Mixed model & $t$ on cluster means \\",
             r"\midrule"]
    for r in d.itertuples(index=False):
        mm = (f"{fmt(r.mm_est, signed=True)} [{fmt(r.mm_lo, signed=True)}, {fmt(r.mm_hi, signed=True)}]"
              if np.isfinite(r.mm_est) else "--")
        tt = (f"{fmt(r.mean, signed=True)} [{fmt(r.lo95, signed=True)}, {fmt(r.hi95, signed=True)}]"
              if r.n_clusters >= st.MIN_CLUSTERS else "n.e.")
        for t in (mm, tt):
            for piece in t.replace("[", " ").replace("]", " ").replace(",", " ").split():
                if piece not in ("--", "n.e."):
                    log.add(piece, "auc", {}, agg="skip", signed=True)
        lines.append(f"{r.tier} & {esc(r.system)} & {r.b} & {mm} & {tt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(stem, lines)
    log.save(TAB)


def pooled_descriptive(C, mcol_auc):
    """R and H pooled, clusters = six captures, t with df = 5; descriptive only (CSV)."""
    rows = []
    for disp in [d for _, ds in FAMILIES for d in ds]:
        s = C.name(disp)
        if s is None:
            continue
        for b in MAIN_B:
            parts = [st.unit_values(C.df, s, mcol_auc, t, b) for t in ("R", "H")]
            parts = [p for p in parts if not p.empty]
            if not parts:
                continue
            cm = st.cluster_means(pd.concat(parts), by_capture=True)
            r = st.t_interval(cm.values)
            rows.append(dict(kind="mean", system=disp, b=b, mean=r["mean"], lo=r["lo"], hi=r["hi"], n_clusters=r["n"]))
    for disp in JOINT:
        for b in BORROW_B:
            parts = [diff_cell(C, t, disp, "Newcomer-only head", "auc", b, mcol_auc) for t in ("R", "H")]
            parts = [p["u"] for p in parts if p is not None]
            if not parts:
                continue
            cm = st.cluster_means(pd.concat(parts), by_capture=True)
            r = st.t_interval(cm.values)
            rows.append(dict(kind="minus newcomer-only head", system=disp, b=b, mean=r["mean"], lo=r["lo"], hi=r["hi"],
                             n_clusters=r["n"]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pooled_descriptive.csv"), index=False)


def borrowing_rs(C, mcol):
    """Value of borrowing in the positive control (tier Rs): each joint head minus the newcomer-only head, paired
    within configurations.  Unit within a capture = newcomer part (mean over its coalitions and splits 1-4);
    per capture, t interval on the four part means (df = 3); across the two captures only the mean of the two
    capture means and their range are given (no t interval with fewer than three clusters)."""
    rows = []
    for disp in C.present(JOINT):
        for b in RS_B:
            r = diff_cell(C, "Rs", disp, "Newcomer-only head", "auc", b, mcol)
            if r is None:
                continue
            per, over = st.capture_summary(r["u"])
            for x in per + [over]:
                rows.append(dict(tier="Rs", system=disp, other="Newcomer-only head", b=b, metric="auc", **x))
    cols = ["tier", "system", "other", "b", "metric", "capture", "mean", "lo", "hi", "range_lo", "range_hi",
            "unit_min", "unit_max", "n_units", "n_cfg", "unit", "interval"]
    d = pd.DataFrame(rows)
    d = d[[c for c in cols if c in d.columns]]
    d.to_csv(os.path.join(OUT, "borrowing_rs.csv"), index=False)
    return d


# --------------------------------------------------------------------------- figures
# Main-text figures draw only the systems that the text compares, with the newcomer-only head as the black solid
# reference; the extended _full versions draw every system of the earlier figures.  Encoding (colour from
# src/palette.py, line style, line width, marker, filled marker) shared with experiments/exp_q4_figures.py; line
# styles and markers keep the systems apart in grey print as well.
FIG_CURVES_MAIN = ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS + local channels",
                   "SNI-CIDS as published"]
FIG_CURVES_FULL = ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS + local channels",
                   "SNI-CIDS as published", "Local tree only", "Pooled fine-tuning", "Probe flip", "Native fusion"]
FIG_BORROW_MAIN = ["Certified joint head", "Matched control", "SNI-CIDS + local channels", "SNI-CIDS as published"]
FIG_STYLE = {
    "Newcomer-only head": (pal.SYSTEM["Newcomer-only head"], "-", 1.5, "o", True),
    "Certified joint head": (pal.SYSTEM["Certified joint head"], (0, (4, 1.6)), 1.2, "s", False),
    "Matched control": (pal.SYSTEM["Matched control"], (0, (1, 1.2)), 1.3, "D", False),
    "SNI-CIDS + local channels": (pal.SYSTEM["SNI-CIDS + local channels"], (0, (5, 1.5, 1, 1.5)), 1.1, "v", True),
    "SNI-CIDS as published": (pal.SYSTEM["SNI-CIDS as published"], "-", 0.9, "^", False),
    "Native fusion": (pal.SYSTEM["Native fusion"], (0, (5, 1, 1, 1, 1, 1)), 0.9, "x", True),
    "Sign-constrained joint head": (pal.SYSTEM["Sign-constrained joint head"], (0, (2, 1)), 1.0, "P", True),
    "Local tree only": (pal.SYSTEM["Local tree only"], (0, (7, 2)), 1.0, "*", True),
    "Pooled fine-tuning": (pal.SYSTEM["Pooled fine-tuning"], (0, (3, 1.5)), 0.9, "<", False),
    "Probe flip": (pal.SYSTEM["Probe flip"], (0, (3, 1, 1, 1)), 0.9, "X", True),
    "HTL, all channels": (pal.SYSTEM["HTL, all channels"], (0, (1, 2)), 1.0, ">", True),
    "DANN fine-tuned": (pal.SYSTEM["DANN fine-tuned"], (0, (8, 1.5, 1, 1.5)), 0.9, "h", False),
    "FedAvg + personal head": (pal.SYSTEM["FedAvg + personal head"], (0, (2, 2)), 0.9, "p", True),
}


def _sys_line(ax, x, y, disp, ms=3.8, **kw):
    c, ls, lw, m, filled = FIG_STYLE.get(disp, (pal.GREY, "-", 1.0, "o", True))
    return ax.plot(x, y, color=c, ls=ls, lw=lw, marker=m, ms=ms, mfc=c if filled else "white", mec=c, mew=0.8,
                   label=disp, **kw)


def _sys_errorbar(ax, x, y, lo, hi, disp):
    c = FIG_STYLE.get(disp, (pal.GREY,))[0]
    ok = np.isfinite(lo) & np.isfinite(hi)
    ax.errorbar(np.asarray(x)[ok], np.asarray(y)[ok], yerr=[np.asarray(y)[ok] - lo[ok], hi[ok] - np.asarray(y)[ok]],
                fmt="none", ecolor=c, elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=1)


def _offsets(names, step):
    return {d: (i - (len(names) - 1) / 2) * step for i, d in enumerate(names)}


def _budget_figure(plt, M, tiers, systems, path, full):
    """fig_budget_curves.pdf (main: five systems, band = 95% t interval of the newcomer-only head) and
    fig_budget_curves_full.pdf (every system, dodged 95% t intervals as error bars)."""
    from matplotlib.patches import Patch
    ref = "Newcomer-only head"
    off = _offsets(systems, 0.075 if full else 0.06)
    fig, axes = plt.subplots(1, len(tiers), figsize=(7.0, 3.35 if full else 2.55), sharey=True)
    axes = np.atleast_1d(axes)
    lows = []
    for ax, tier in zip(axes, tiers):
        for disp in systems:
            q = M[(M.tier == tier) & (M.system == disp) & (M.metric == "auc") & (M.b < 5000)].sort_values("b")
            if q.empty:
                continue
            x = np.array([MAIN_B.index(b) for b in q.b], float) + off[disp]
            lows += list(q["mean"].values)
            if full:
                _sys_errorbar(ax, x, q["mean"].values, q.lo.values, q.hi.values, disp)
            elif disp == ref:
                ok = np.isfinite(q.lo.values)
                ax.fill_between((x - off[disp])[ok], q.lo.values[ok], q.hi.values[ok], color=pal.LIGHTGREY, lw=0, zorder=0)
            _sys_line(ax, x, q["mean"].values, disp, ms=3.4 if full else 3.8, zorder=3 if disp == ref else 2)
        ax.set_xticks(range(len(MAIN_B)))
        ax.set_xticklabels([str(b) for b in MAIN_B])
        ax.set_xlim(-0.45, len(MAIN_B) - 0.55)
        ax.axhline(0.5, color=pal.GREY, lw=0.7, ls=":", zorder=0)
        ax.set_title(TIER_TITLE.get(tier, tier).split(" (")[0])
        ax.set_xlabel("labeled newcomer flows $b$")
        ax.grid(axis="y", color=pal.GRID, lw=0.6, zorder=-1)
        ax.set_axisbelow(True)
    if full:
        axes[0].set_ylim(0.0, 1.02)
        axes[0].set_yticks(np.arange(0.0, 1.01, 0.2))
    else:
        y0 = np.floor((min(lows) - 0.02) / 0.05) * 0.05
        axes[0].set_ylim(y0, 1.005)
        axes[0].set_yticks(np.arange(np.ceil(y0 * 10) / 10, 1.001, 0.1))
        axes[0].set_yticks(np.arange(y0, 1.001, 0.05), minor=True)
        for ax in axes:
            ax.grid(axis="y", which="minor", color=pal.GRID, lw=0.5)
    axes[0].set_ylabel("AUC")
    h, l = axes[0].get_legend_handles_labels()
    if not full:
        h.append(Patch(facecolor=pal.LIGHTGREY, edgecolor="none"))
        l.append("95% $t$ interval, newcomer-only head")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, columnspacing=1.4, handlelength=3.2)
    fig.tight_layout(rect=(0, 0.2 if full else 0.175, 1, 1), w_pad=0.8)
    fig.savefig(path)
    return fig


def _borrow_figure(plt, B, tiers, systems, path, full):
    """fig_value_of_borrowing.pdf (main: four joint heads, band = 95% t interval of the certified joint head; one y
    axis shared by all panels so that the tiers can be compared) and fig_value_of_borrowing_full.pdf (every joint
    head; dodged 95% t intervals of the certified joint head and the matched control as error bars; each panel
    scaled to its own range)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    band = "Certified joint head"
    bars = ("Certified joint head", "Matched control")
    off = _offsets(systems, 0.07 if full else 0.08)
    ncol = min(3, len(tiers))
    nrow = int(np.ceil(len(tiers) / ncol))
    hrow, hleg = (2.25, 0.85) if full else (2.0, 0.6)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, hrow * nrow + hleg), squeeze=False)
    vals = {k: [0.0] for k in range(len(tiers))}
    means, bands = [0.0], []          # main version: plotted means; (panel, x, lo, hi) of the band
    for k, (ax, tier) in enumerate(zip(axes.ravel(), tiers)):
        ax.axhline(0.0, color=pal.BLACK, lw=1.5, zorder=2)
        for s in (-st.SESOI, st.SESOI):
            ax.axhline(s, color=pal.GREY, lw=0.5, zorder=1)
        for disp in systems:
            q = B[(B.tier == tier) & (B.system == disp) & B.b.isin(BORROW_B)].sort_values("b")
            if q.empty:
                continue
            x = np.array([BORROW_B.index(b) for b in q.b], float) + off[disp]
            vals[k] += list(q["mean"].values)
            means += list(q["mean"].values)
            if full and disp in bars:
                _sys_errorbar(ax, x, q["mean"].values, q.lo.values, q.hi.values, disp)
                vals[k] += [v for v in np.r_[q.lo.values, q.hi.values] if np.isfinite(v)]
            elif not full and disp == band:
                ok = np.isfinite(q.lo.values)
                ax.fill_between((x - off[disp])[ok], q.lo.values[ok], q.hi.values[ok], color=pal.light(pal.SYSTEM[band], 0.8), lw=0, zorder=0)
                vals[k] += [v for v in np.r_[q.lo.values, q.hi.values] if np.isfinite(v)]
                bands += [(k, xx, a, b_) for xx, a, b_ in zip((x - off[disp])[ok], q.lo.values[ok], q.hi.values[ok])]
            _sys_line(ax, x, q["mean"].values, disp, ms=3.4 if full else 3.8, zorder=3)
        ax.set_xticks(range(len(BORROW_B)))
        ax.set_xticklabels([str(b) for b in BORROW_B])
        ax.set_xlim(-0.45, len(BORROW_B) - 0.55)
        ax.set_title(TIER_TITLE.get(tier, tier).split(" (")[0])
        ax.set_xlabel("labeled newcomer flows $b$")
        ax.grid(axis="y", color=pal.GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes.ravel()[len(tiers):]:
        ax.axis("off")
    if not full:
        # main text: one y axis for every panel (labels every 0.1, gridlines every 0.05).  It covers every plotted
        # mean and every band end lying within 0.1 AUC of the means' range; band ends further out are clipped at the
        # axis and marked by an arrow with their value
        m_lo, m_hi = min(means), max(means)
        inner = [v for _, _, a, b_ in bands for v in (a, b_) if m_lo - 0.1 <= v <= m_hi + 0.1]
        y0 = np.floor((min([m_lo] + inner) - 0.012) / 0.05) * 0.05
        y1 = np.ceil((max([m_hi] + inner) + 0.012) / 0.05) * 0.05
        axl = axes.ravel()
        for k, xx, a, b_ in bands:
            for v, edge, sgn in ((a, y0, -1), (b_, y1, 1)):
                if (v < y0 and sgn < 0) or (v > y1 and sgn > 0):
                    axl[k].annotate("", xy=(xx, edge), xytext=(xx, edge - sgn * 0.09 * (y1 - y0)),
                                    arrowprops=dict(arrowstyle="-|>", color=pal.SYSTEM[band], lw=0.8, mutation_scale=7,
                                                    shrinkA=0, shrinkB=0), zorder=4)
                    axl[k].text(xx + 0.12, edge - sgn * 0.025 * (y1 - y0), fmt(v, signed=True), fontsize=7,
                                ha="left", va="top" if sgn > 0 else "bottom", color=pal.SYSTEM[band], zorder=4)
        for k, ax in enumerate(axes.ravel()[:len(tiers)]):
            ax.set_ylim(y0, y1)
            ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
            ax.grid(axis="y", which="minor", color=pal.GRID, lw=0.6)
            if k % ncol:
                ax.tick_params(axis="y", labelleft=False)
    # _full: each panel is scaled to its own range (gridlines every 0.05 AUC)
    for k, ax in enumerate(axes.ravel()[:len(tiers)] if full else []):
        lo_, hi_ = min(vals[k]) - 0.012, max(vals[k]) + 0.012
        ax.set_ylim(np.floor(lo_ / 0.05) * 0.05, np.ceil(hi_ / 0.05) * 0.05)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.05 if hi_ - lo_ <= 0.32 else 0.1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.grid(axis="y", which="minor", color=pal.GRID, lw=0.6)
    for row in axes:
        row[0].set_ylabel("AUC minus newcomer-only head")
    first = axes.ravel()[0]
    h, l = first.get_legend_handles_labels()
    h = [Line2D([], [], color=pal.BLACK, lw=1.5)] + h + [Line2D([], [], color=pal.GREY, lw=0.5)]
    l = ["Newcomer-only head (reference, zero line)"] + l + ["equivalence margin $\\pm$0.01"]
    if not full:
        h.append(Patch(facecolor=pal.light(pal.SYSTEM[band], 0.8), edgecolor="none"))
        l.append("95% $t$ interval, certified joint head")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, columnspacing=1.4, handlelength=3.2)
    fig.tight_layout(rect=(0, hleg / (hrow * nrow + hleg), 1, 1), w_pad=0.8, h_pad=0.8)
    fig.savefig(path)
    return fig


def figures(C, means_rows, borrow_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                         "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "Helvetica"],
                         "mathtext.fontset": "dejavusans", "axes.titlesize": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    M = pd.DataFrame(means_rows)
    tiers = [t for t in MAIN_TIERS if t in C.tiers]
    if not M.empty and tiers:
        fig = _budget_figure(plt, M, tiers, C.present(FIG_CURVES_MAIN), os.path.join(FIG, "fig_budget_curves.pdf"),
                             full=False)
        plt.close(fig)
        fig = _budget_figure(plt, M, tiers, C.present(FIG_CURVES_FULL),
                             os.path.join(FIG, "fig_budget_curves_full.pdf"), full=True)
        plt.close(fig)
    B = pd.DataFrame(borrow_rows)
    variants = [t for t in MAIN_TIERS + VARIANT_TABLE_TIERS if not B.empty and t in set(B.tier)]
    if variants:
        fig = _borrow_figure(plt, B, variants, C.present(FIG_BORROW_MAIN),
                             os.path.join(FIG, "fig_value_of_borrowing.pdf"), full=False)
        plt.close(fig)
        full_js = FIG_BORROW_MAIN + [j for j in JOINT if j not in FIG_BORROW_MAIN]
        fig = _borrow_figure(plt, B, variants, C.present(full_js), os.path.join(FIG, "fig_value_of_borrowing_full.pdf"),
                             full=True)
        plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true", help="poll until R, Rnf and H grids of splits 0-4 exist")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    for d in (OUT, TAB, FIG):
        os.makedirs(d, exist_ok=True)
    t0 = time.time()
    df, missing = load(args.wait)
    C = Ctx(df)
    MC = metric_columns(df)
    print("tiers:", C.tiers, "| metric columns:", MC, "| missing grid files:", len(missing), flush=True)
    print("systems:", sorted(C.systems), flush=True)
    main_tiers = [t for t in MAIN_TIERS if t in C.tiers]
    supp_tiers = [t for t in SUPP_TIERS if t in C.tiers]
    allrows = []

    for tier in main_tiers:
        cap = (rf"Mean AUC on the newcomer's evaluation flows, {esc(TIER_TITLE[tier])}, splits 1--4. "
               + UNIT_NOTE + LOCAL_NOTE)
        allrows += means_table(C, f"tab_main_{tier}", f"tab:main_{tier}", "auc", MC["auc"], [tier], MAIN_B, cap)
    for metric in ("ap", "tpr1", "ece"):
        if metric not in MC:
            print("metric column not found for", metric)
            continue
        cap = rf"Mean {METRIC_NAME[metric]} on the newcomer's evaluation flows, splits 1--4. " + UNIT_NOTE + LOCAL_NOTE
        allrows += means_table(C, f"tab_supp_{metric}", f"tab:supp_{metric}", metric, MC[metric], main_tiers, MAIN_B, cap)
    var_tiers = [t for t in VARIANT_TABLE_TIERS if t in C.tiers]
    if var_tiers:
        fam = [("", C.present(["Newcomer-only head", "Certified joint head", "Matched control", "Local tree only",
                               "SNI-CIDS as published"]))]
        cap = (r"Mean AUC on the data variants with conflicting vectors kept (Rc, Hc) and with temporal newcomer roles "
               r"(Rt), splits 1--4. " + UNIT_NOTE + LOCAL_NOTE)
        allrows += means_table(C, "tab_supp_variants", "tab:supp_variants", "auc", MC["auc"], var_tiers, MAIN_B, cap,
                               systems_by_family=fam, ceilings=False)
    if "tpr01" in MC:
        for tier in main_tiers:
            for _, ds in FAMILIES:
                for disp in C.present(ds):
                    for b in MAIN_B:
                        r = mean_cell(C, tier, disp, "tpr01", b, MC["tpr01"])
                        if r is not None:
                            allrows.append(dict(tier=tier, system=disp, store=r["store"], metric="tpr01", b=b,
                                                mean=r["mean"], lo=r["lo"], hi=r["hi"], n_clusters=r["n"],
                                                truncated=r["truncated"]))
    ablation_table(C, MC["auc"], main_tiers, MAIN_B)
    newcomer_table(C, MC["auc"], main_tiers)
    dev_table(C, MC["auc"], main_tiers, MAIN_B)
    pd.DataFrame(allrows).to_csv(os.path.join(OUT, "means.csv"), index=False)
    print(f"means done {time.time() - t0:.0f}s", flush=True)

    borrow = borrowing_table(C, MC["auc"], main_tiers, BORROW_B)
    bsupp = []
    for tier in supp_tiers:
        for disp in C.present(JOINT):
            for b in (RS_B if tier == "Rs" else BORROW_B):
                r = diff_cell(C, tier, disp, "Newcomer-only head", "auc", b, MC["auc"])
                if r is not None:
                    row = dict(tier=tier, system=disp, b=b, mean=r["mean"], lo=r["lo"], hi=r["hi"],
                               lo90=r["lo90"], hi90=r["hi90"], equivalent=r["equivalent"], n_clusters=r["n"],
                               n_cfg=r["n_cfg"], largest_benefit=r["hi"] if r["estimable"] else np.nan)
                    if tier in st.CAPTURE_CLUSTER_TIERS:   # two capture clusters: the range replaces the interval
                        _, over = st.capture_summary(r["u"])
                        row.update(range_lo=over["range_lo"], range_hi=over["range_hi"])
                    bsupp.append(row)
    pd.DataFrame(borrow + bsupp).to_csv(os.path.join(OUT, "borrowing.csv"), index=False)
    if "Rs" in supp_tiers:
        borrowing_rs(C, MC["auc"])
    prim = primary(C, MC["auc"])
    prim.to_csv(os.path.join(OUT, "primary.csv"), index=False)
    con = contrasts(C, MC["auc"], main_tiers + supp_tiers, BORROW_B)
    if not con.empty:
        con[["tier", "system", "other", "b", "mean", "lo95", "hi95", "mm_est", "mm_lo", "mm_hi", "n_clusters"]].to_csv(
            os.path.join(OUT, "mixed.csv"), index=False)
        mixed_table(con, main_tiers)
    pooled_descriptive(C, MC["auc"])
    if not args.no_figures:
        figures(C, allrows, borrow + bsupp)
    if C.mismatch:
        print(f"WARNING {len(C.mismatch)} printed means differ from the store recompute (incomplete units); "
              f"logged as skip, e.g. {C.mismatch[:3]}")
    cols = [c for c in ("label", "system", "tier", "b", "n_clusters", "mean", "lo95", "hi95", "p_one_sided", "p_holm",
                        "supported") if c in prim.columns]
    print(prim[cols].to_string())
    print(f"all done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
