"""Statistical sensitivity analyses of the primary comparisons (reads existing results only).

usage: python3 experiments/exp_stats_extra.py

Conventions are those of experiments/exp_stats.py and src/stats.py: tiers R, Rnf and H are
analysed separately; a configuration is (tier, split, newcomer T, coalition S); a paired difference is formed
per configuration, averaged over coalitions to a unit (newcomer, split), and units are averaged over the
reporting splits 1-4 to a cluster mean per newcomer (capture); intervals are t intervals on the cluster means
with clusters - 1 degrees of freedom; fewer than three clusters is "not estimable".

1. Fallback sensitivity.  When the probe holds one class (n1 == 0 or n1 == b in the store) the newcomer-only
   head falls back on the newcomer's Isolation Forest fitted on U, whereas every joint head falls back on the
   coalition's zero-label output.  Every joint head minus newcomer-only head contrast (P1-P6 and all budgets of
   tiers R, Rnf, H) is computed in three versions:
     spec    as specified: all configurations (the published analysis);
     fitted  configurations whose probe holds both classes only (a newcomer whose probes are all one-class
             drops out, leaving fewer clusters);
     shared  every configuration kept, the difference set to zero on one-class configurations (both systems
             receive the same fallback output there).
   Outputs: one_class.csv (per tier, budget, newcomer, split), one_class_summary.csv, fallback_contrasts.csv,
   fallback_primary.csv, fallback_units.csv, newcomer_means.csv; paper/tables/tab_fallback.tex.
2. Sensitivity of the tests: smallest observed difference significant at the first Holm step (one-sided
   alpha 0.05/6) and at alpha 0.05, and the effect with 80% power (noncentral t, df = clusters - 1), at the
   observed spread of the cluster means.  mde.csv; tab_mde.tex.
3. Interval calibration: m_max = largest m_upper975 (one-sided: the upper bound alone) over the crossed
   settings of results/stats/coverage_sim.csv (experiments/coverage_sim.py); calibrated upper bound
   diff + m_max * (hi - diff).  In mde.csv and tab_mde.tex.
4. Secondary family: every joint head minus the newcomer-only head, b in {10, 20, 50, 100, 200, 500}, tiers R,
   Rnf, H (162 cells per fallback version): two-sided t test, Holm over the 162 cells, TOST at +-0.01 (raw and
   Holm-adjusted, and with the 90% half-width calibrated by the largest crossed m_cover90), 95% bounds.
   secondary.csv (also the one-sided minimum detectable difference and 80%-power effect of every cell at
   alpha 0.05/6 and 0.05, as in item 2), secondary_summary.csv; tab_secondary.tex (as specified).
5. Post hoc published method: each published integration method minus the newcomer-only head at b = 20 and 50
   per tier; the method selected on split 0 with tiers pooled (tested in P5/P6), the per-tier split-0 choice
   and the largest upper bound over the six methods.  published.csv; tab_published.tex.
6. F1 (each system's own 0.5 threshold) for P1-P6 and all joint-head contrasts, and mean F1 of the main
   systems.  When results/primary_metrics/rows.csv exists (TPR at 1% and 0.1% FPR, weighted AUC per
   configuration, produced by another script), the same contrasts are added for its metric columns
   automatically.  f1_contrasts.csv, f1_means.csv, primary_metrics_contrasts.csv; tab_f1.tex.
7. Label-cost planning: normal approximation to the Mann-Whitney statistic for every inverted detector of
   results/q3_signcost/sign_cost.csv, against the measured b95 (censoring as in experiments/derive_summaries.py:
   b95 missing or equal to the probe pool).  normal_approx.csv, normal_approx_summary.csv.

8. Calibration at estimated variance components: a fixed-effect decomposition of each primary comparison's
   configuration differences into newcomer-split effects and member effects (averaged or additive within a
   coalition) gives the SDs of newcomer, member and split effects; the coverage generator of
   experiments/coverage_sim.py is rerun at those components (Gaussian or t3 effects, plain or noise-corrected
   components) and gives the multiplier of the upper half of the 95% interval for the upper bound alone to hold
   with probability 0.975 (one-sided; the equal-effects value, m_upper975 of coverage_sim.csv, is the generic
   multiplier).  Also the multiplier as a function of the member/newcomer SD ratio.  calibration_components.csv,
   calibration_bounds.csv, calibration_grid.csv; tab_calibration.tex.
9. Every secondary cell in which a joint head leads the newcomer-only head, per fallback version, with the
   unadjusted interval.  leads.csv, leads_summary.csv; tab_leads.tex.
10. Joint head minus newcomer-only head by coalition size k = 1, 2, 3 (tiers R, Rnf, H; b = 10, 20, 50, 200).
   coalition_size.csv; tab_coalition_size.tex.
11. Sign correction without the newcomer's channels: probe flip minus native fusion, SUMMA + probe sign minus
   SUMMA, tiers R, Rnf, H, every budget.  sign_correction.csv.
12. Positive control (tier Rs) by capture: SNI-CIDS as published, SNI-CIDS + local channels, certified,
   sign-constrained and matched control minus the newcomer-only head, and SNI-CIDS as published minus the
   certified head; unit = newcomer part, t on the four part means of a capture (descriptive: parts of one
   capture are dependent), both captures = mean of the two capture means with their range.
   positive_control.csv.
13. Resemblance statistic (mean probe AUC of the coalition's member detectors on the first b probe flows, from
   the scorer cache and the probe labels only; undefined for a one-class probe) for every configuration of R,
   Rnf, H, Rt, Rs at b = 20, 50, 200, and two onboarding protocols evaluated from the stored AUCs: P-default
   (matched control with the newcomer's fallback on one-class probes), P-switch(tau) (SNI-CIDS as published
   when the resemblance is >= tau, otherwise P-default) and P-switchN(tau) (SNI-CIDS as published when the
   resemblance is >= tau, otherwise the newcomer-only head with its own fallback), each tau chosen on split 0
   (tiers with a development split) from 0.60-0.95.  probe_member_auc.csv, resemblance.csv, resemblance_summary.csv, protocol_rows.csv,
   protocol_tau.csv, protocol_rates.csv, protocol_contrasts.csv, protocol_means.csv; tab_protocol.tex.
14. Operating point: when results/operating_point/rows.csv exists, every system minus the newcomer-only head on
   its operating-point columns (TPR, F1, precision at the stated threshold) and the protocols on those metrics
   (newcomer-fallback joint heads of the file used when present).  operating_point_contrasts.csv,
   operating_point_protocol.csv; tab_operating.tex and a panel of tab_protocol.tex.

All outputs go to results/stats_extra/ and paper/tables/tab_{fallback,mde,secondary,published,f1,calibration,
leads,coalition_size,protocol}.tex (and tab_operating.tex once results/operating_point/rows.csv exists); every
table starts with '% source: script experiments/exp_stats_extra.py', so experiments/check_consistency.py --final
regenerates and compares them.  The script is deterministic.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.optimize import brentq

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import stats as st  # noqa: E402
import exp_stats as es  # noqa: E402

OUT = os.path.join(ROOT, "results", "stats_extra")
TAB = os.path.join(ROOT, "paper", "tables")
STORE = os.path.join(ROOT, "results", "store.parquet")
COVERAGE = os.path.join(ROOT, "results", "stats", "coverage_sim.csv")
SIGN_COST = os.path.join(ROOT, "results", "q3_signcost", "sign_cost.csv")
PRIMARY_METRICS = os.path.join(ROOT, "results", "primary_metrics", "rows.csv")
HEADER = "% source: script experiments/exp_stats_extra.py\n"

SPL = [1, 2, 3, 4]
TIERS = ["R", "Rnf", "H"]
BUDGETS = [10, 20, 50, 100, 200, 500]
NEWC = "Newcomer-only head"
JOINT = ["Certified joint head", "Sign-constrained joint head", "Matched control", "HTL, all channels",
         "SNI-CIDS as published", "SNI-CIDS + local channels", "Pooled fine-tuning", "DANN fine-tuned",
         "FedAvg + personal head"]
PUBLISHED = ["SNI-CIDS as published", "SNI-CIDS + local channels", "Pooled fine-tuning", "DANN fine-tuned",
             "FedAvg + personal head", "HTL, all channels"]
SPLIT0_CANDIDATES = ["SNI-CIDS as published", "SNI-CIDS + local channels", "FedAvg + personal head",
                     "HTL, all channels", "Pooled fine-tuning"]   # DANN fine-tuned is not a candidate


def _split0_record():
    import json
    path = os.path.join(ROOT, "results", "tuning", "split0_choices.json")
    return json.load(open(path)) if os.path.exists(path) else {}


_REC = _split0_record()
if isinstance(_REC.get("published_at_b20"), dict) and _REC["published_at_b20"]:
    SPLIT0_CANDIDATES = [s for s in _REC["published_at_b20"] if s in PUBLISHED] or SPLIT0_CANDIDATES
VERSIONS = ["spec", "fitted", "shared"]
VNAME = {"spec": "As specified", "fitted": "Fitted only", "shared": "Shared fallback"}
ALPHA = 0.05
N_PRIMARY = 6
SESOI = st.SESOI
KEYCFG = ["tier", "split", "T", "S"]
CAPTURE_NAME = {"UNSW": "UNSW-NB15", "BOT": "BoT-IoT", "TON": "ToN-IoT", "C18": "CSE-CIC-IDS2018",
                "C17": "CIC-IDS2017", "NSL": "NSL-KDD"}
F1_SYSTEMS = ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS + local channels",
              "Pooled fine-tuning", "Isolation Forest", "Native fusion"]
F1_BUDGETS = [10, 20, 50, 200]
# sign-cost probe grid of experiments/exp_sign_cost.py (nested prefixes on a geometric grid)
SIGN_GRID = np.unique(np.round(np.geomspace(2, 5000, 46)).astype(int))


# --------------------------------------------------------------------------- formatting
fmt = es.fmt
esc = es.esc


def sfmt(v, digits=3):
    return fmt(v, digits, signed=True)


def cell(r, digits=3, show_n=True):
    """'diff [lo, hi]' for a summary dict; n.e. below three clusters."""
    if r is None:
        return "--"
    if not r["estimable"]:
        return rf"n.e.\,{{\tiny({r['n_clusters']})}}"
    t = sfmt(r["mean"], digits) + r"\,{\tiny[" + sfmt(r["lo95"], digits) + ", " + sfmt(r["hi95"], digits) + "]}"
    if show_n and r["n_clusters"] < 4:
        t += rf"\,{{\tiny({r['n_clusters']} cl.)}}"
    return t


def write_table(stem, lines):
    from release import write_text   # atomic: a table is replaced only once it is complete
    write_text(os.path.join(TAB, f"{stem}.tex"), HEADER + "\n".join(lines) + "\n")


def save(df, name):
    from release import write_csv    # atomic; an empty frame never replaces a non-empty shipped file
    write_csv(df, os.path.join(OUT, name), index=False)


# --------------------------------------------------------------------------- data and core statistics
def load():
    df = pd.read_parquet(STORE)      # read as written; never rebuilt here (no side effects on the store)
    df = df[df.tier.isin(TIERS) & df.split.isin(SPL + [0])].copy()
    df["S"] = df["S"].astype(str)
    return df, es.Ctx(df)


def paired_cfg(df, a, o, metric, tier, b):
    """Configuration-level paired difference a - o with the probe's attack count n1 and the one-class flag."""
    base = df[(df.tier == tier) & (df.b == b) & df.split.isin(SPL)]
    A = base[base.system == a][KEYCFG + [metric, "n1"] + (["k"] if "k" in base.columns else [])]
    B = base[base.system == o][KEYCFG + [metric]]
    m = A.merge(B, on=KEYCFG, suffixes=("_a", "_b"))
    m = m[np.isfinite(m[f"{metric}_a"].astype(float)) & np.isfinite(m[f"{metric}_b"].astype(float))].copy()
    m["d"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    m["one_class"] = (m["n1"] == 0) | (m["n1"] >= b)
    return m


def apply_version(m, version):
    if version == "fitted":
        return m[~m["one_class"]].copy()
    if version == "shared":
        m = m.copy()
        m.loc[m["one_class"], "d"] = 0.0
        return m
    return m


def to_units(m):
    if m.empty:
        return pd.DataFrame(columns=["tier", "T", "split", "v", "n_cfg"])
    g = m.groupby(["T", "split"])
    u = pd.DataFrame({"v": g["d"].mean(), "n_cfg": g.size()}).reset_index()
    u.insert(0, "tier", m["tier"].iloc[0])
    return u


def summarize(cm):
    """t statistics on cluster means (src/stats.py conventions) plus two-sided p and TOST at +-SESOI."""
    x = np.asarray(cm, dtype=float)
    x = x[np.isfinite(x)]
    r95, r90 = st.t_interval(x, 0.95), st.t_interval(x, 0.90)
    lo, hi, tr = st.clip_range(r95["lo"], r95["hi"], -1.0, 1.0)
    out = dict(mean=r95["mean"], lo95=lo, hi95=hi, lo95_raw=r95["lo"], hi95_raw=r95["hi"], lo90=r90["lo"],
               hi90=r90["hi"], se=r95["se"], df=r95["df"], n_clusters=r95["n"], estimable=r95["estimable"],
               truncated=tr, p_one=st.one_sided_p(x), p_two=np.nan, p_tost=np.nan,
               equivalent=st.equivalent(x))
    if r95["estimable"]:
        se, dof, mu = r95["se"], r95["df"], r95["mean"]
        if se > 0:
            out["p_two"] = float(2 * sps.t.sf(abs(mu) / se, dof))
            p_lower = float(sps.t.sf((mu + SESOI) / se, dof))      # H0: diff <= -SESOI
            p_upper = float(sps.t.cdf((mu - SESOI) / se, dof))     # H0: diff >= +SESOI
            out["p_tost"] = max(p_lower, p_upper)
        else:
            out["p_two"] = 0.0 if mu != 0 else 1.0
            out["p_tost"] = 0.0 if abs(mu) < SESOI else 1.0
    return out


def contrast(df, a, o, metric, tier, b, version):
    m = paired_cfg(df, a, o, metric, tier, b)
    if m.empty:
        return None, m
    mv = apply_version(m, version)
    u = to_units(mv)
    cm = st.cluster_means(u)
    r = summarize(cm.values)
    r.update(n_units=len(u), n_cfg=int(len(mv)), n_cfg_all=int(len(m)), n_one_class=int(m["one_class"].sum()),
             cm=cm.to_dict())
    return r, m


def holm(p):
    return st.holm(np.asarray(p, dtype=float))


# --------------------------------------------------------------------------- 1. fallback sensitivity
def primary_spec(C):
    bp, _ = es.best_published(C)
    return [("P1", "Certified joint head", "R", 10), ("P2", "Certified joint head", "R", 50),
            ("P3", "Certified joint head", "H", 10), ("P4", "Certified joint head", "H", 50),
            ("P5", bp, "R", 20), ("P6", bp, "H", 20)], bp


def one_class_tables(df, C):
    newc = C.name(NEWC)
    cj = C.name("Certified joint head")
    mc = C.name("Matched control")
    d = df[(df.system == newc) & df.split.isin(SPL) & df.b.isin(BUDGETS)]
    rows = []
    for (tier, b, T, s), g in d.groupby(["tier", "b", "T", "split"]):
        n1 = int(g["n1"].iloc[0])
        assert g["n1"].nunique() == 1, "probe attack count must not depend on the coalition"
        rows.append(dict(tier=tier, b=int(b), T=T, capture=CAPTURE_NAME.get(T, T), split=int(s), n1=n1,
                         one_class=bool(n1 == 0 or n1 >= b), n_cfg=len(g)))
    oc = pd.DataFrame(rows).sort_values(["tier", "b", "T", "split"]).reset_index(drop=True)
    oc["tier"] = pd.Categorical(oc["tier"], TIERS, ordered=True)
    oc = oc.sort_values(["tier", "b", "T", "split"]).reset_index(drop=True)
    oc["tier"] = oc["tier"].astype(str)
    summ = []
    for tier in TIERS:
        for b in BUDGETS:
            g = oc[(oc.tier == tier) & (oc.b == b)]
            ocu = g[g.one_class]
            per_T = g.groupby("T")["one_class"].all()
            no_fit = sorted(per_T[per_T].index.tolist())
            units = "; ".join(f"{T} split {','.join(str(s) for s in sorted(x.split))}"
                              for T, x in ocu.groupby("T"))
            r = dict(tier=tier, b=b, n_cfg=int(g.n_cfg.sum()), n_one_class=int(ocu.n_cfg.sum()),
                     pct_one_class=100.0 * ocu.n_cfg.sum() / g.n_cfg.sum(), n_units=len(g),
                     n_units_one_class=len(ocu), one_class_units=units or "none",
                     newcomers_without_fitted_head=",".join(no_fit) or "none",
                     captures_without_fitted_head=",".join(CAPTURE_NAME[t] for t in no_fit) or "none",
                     n_newcomers_without_fitted_head=len(no_fit))
            # mean AUC on the one-class configurations: Isolation Forest fallback vs coalition fallbacks
            for nm, sysn in (("auc_newcomer_fallback", newc), ("auc_certified_fallback", cj), ("auc_matched_fallback", mc)):
                x = df[(df.system == sysn) & (df.tier == tier) & (df.b == b) & df.split.isin(SPL)]
                x = x.merge(ocu[["T", "split"]], on=["T", "split"])
                r[nm] = float(x.auc.mean()) if len(x) else np.nan
            summ.append(r)
    return oc, pd.DataFrame(summ)


def newcomer_means(df, C):
    """Mean AUC (cluster-mean convention) of the newcomer-only head and the certified joint head at small
    budgets: as specified, over two-class probes only, and for the newcomer-only head with the coalition's
    fallback (the certified joint head's output) on one-class configurations."""
    newc, cj = C.name(NEWC), C.name("Certified joint head")
    rows = []
    for tier in TIERS:
        for b in (10, 20):
            m = paired_cfg(df, newc, cj, "auc", tier, b)          # auc_a = newcomer-only, auc_b = certified
            for sysn, col in ((NEWC, "auc_a"), ("Certified joint head", "auc_b")):
                for ver in ("spec", "fitted", "coalition_fallback"):
                    if ver == "coalition_fallback" and sysn != NEWC:
                        continue
                    mm = m.copy()
                    if ver == "fitted":
                        mm = mm[~mm.one_class]
                    mm["d"] = mm[col]
                    if ver == "coalition_fallback":
                        mm.loc[mm.one_class, "d"] = mm.loc[mm.one_class, "auc_b"]
                    cm = st.cluster_means(to_units(mm))
                    r = st.t_interval(cm.values)
                    lo, hi, _ = st.clip_range(r["lo"], r["hi"], 0.0, 1.0)
                    rows.append(dict(tier=tier, b=b, system=sysn, version=ver, mean=r["mean"], lo95=lo, hi95=hi,
                                     n_clusters=r["n"]))
    return pd.DataFrame(rows)


def fallback(df, C):
    spec, bp = primary_spec(C)
    newc = C.name(NEWC)
    # all joint-head contrasts, three versions
    rows = []
    for tier in TIERS:
        for disp in JOINT:
            s = C.name(disp)
            if s is None:
                continue
            for b in BUDGETS:
                for ver in VERSIONS:
                    r, _ = contrast(df, s, newc, "auc", tier, b, ver)
                    if r is None:
                        continue
                    rows.append(dict(version=ver, tier=tier, system=disp, store=s, b=b,
                                     **{k: v for k, v in r.items() if k != "cm"}))
    con = pd.DataFrame(rows)
    # primary family, three versions, Holm within each version
    prim, units = [], []
    for ver in VERSIONS:
        block = []
        for lab, disp, tier, b in spec:
            r, m = contrast(df, C.name(disp), newc, "auc", tier, b, ver)
            block.append(dict(label=lab, version=ver, system=disp, tier=tier, b=b,
                              **{k: v for k, v in r.items() if k != "cm"}))
            if ver == "spec":
                mu = to_units(m)
                oc_units = m[m.one_class].groupby(["T", "split"]).size().index
                for (T, s) in oc_units:
                    mm = m[(m["T"] == T) & (m.split == s)]
                    units.append(dict(label=lab, system=disp, tier=tier, b=b, T=T, capture=CAPTURE_NAME.get(T, T),
                                      split=int(s), n1=int(mm.n1.iloc[0]),
                                      auc_joint=float(mm.auc_a.mean()), auc_newcomer_only=float(mm.auc_b.mean()),
                                      unit_diff=float(mu[(mu["T"] == T) & (mu.split == s)].v.iloc[0])))
        adj = holm([x["p_one"] for x in block])
        for x, pa in zip(block, adj):
            x["p_holm"] = float(pa)
            x["supported"] = bool(np.isfinite(pa) and pa < ALPHA)
            x["share_one_class"] = x["n_one_class"] / x["n_cfg_all"]
        prim += block
    prim = pd.DataFrame(prim)
    return con, prim, pd.DataFrame(units), bp


def fallback_table(prim, con, summ):
    P = {(r.label, r.version): r for r in prim.itertuples(index=False)}
    lab = sorted(prim.label.unique())
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Fallback sensitivity of the AUC difference joint head minus newcomer-only head. When the "
             r"probe holds one class, the newcomer-only head returns the newcomer's Isolation Forest fitted on its "
             r"unlabeled flows, whereas every joint head returns the coalition's zero-label output. \emph{As "
             r"specified}: all configurations (the primary analysis); \emph{fitted only}: "
             r"configurations whose probe holds both classes, so that a newcomer whose probes all hold one class "
             r"drops out (cl.: clusters left); \emph{shared fallback}: all configurations, with the difference set "
             r"to zero where the probe holds one class, as if both systems shared one fallback. Entries are means "
             r"of newcomer cluster means over splits 1--4 with the 95\% $t$ interval on the cluster means "
             r"(clusters $-\,1$ degrees of freedom); one-class gives the configurations whose probe holds one "
             r"class out of all configurations of the cell. Holm-adjusted one-sided $p$ values are given within "
             r"each version over P1--P6.}",
             r"\label{tab:fallback}", r"\begin{tabular}{lllrr ccc ccc}", r"\toprule",
             r"& Joint head & Tier & $b$ & One-class & \multicolumn{3}{c}{Difference [95\% interval]} & "
             r"\multicolumn{3}{c}{Holm $p$} \\", r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"& & & & & As specified & Fitted only & Shared fallback & Spec. & Fitted & Shared \\", r"\midrule"]
    for L in lab:
        a = P[(L, "spec")]
        cells = [cell(P[(L, v)]._asdict()) for v in VERSIONS]
        ps = [f"{P[(L, v)].p_holm:.3f}" for v in VERSIONS]
        lines.append(f"{L} & {esc(a.system)} & {a.tier} & {a.b} & {a.n_one_class}/{a.n_cfg_all} & "
                     + " & ".join(cells) + " & " + " & ".join(ps) + r" \\")
    # other joint heads where one-class probes occur
    lines += [r"\midrule", r"\multicolumn{11}{l}{\textit{Further joint heads at the budgets with one-class probes (rows not shown "
              r"above)}} \\"]
    cells_with = summ[summ.n_one_class > 0][["tier", "b"]].itertuples(index=False)
    cells_with = sorted(cells_with, key=lambda x: (TIERS.index(x.tier), x.b))
    shown = {(r.system, r.tier, int(r.b)) for r in prim.itertuples(index=False)}
    for disp in ("Certified joint head", "Matched control"):
        for tier, b in cells_with:
            if (disp, tier, int(b)) in shown:
                continue
            sel = con[(con.system == disp) & (con.tier == tier) & (con.b == b)]
            if sel.empty:
                continue
            R = {r.version: r._asdict() for r in sel.itertuples(index=False)}
            a = R["spec"]
            lines.append(f" & {esc(disp)} & {tier} & {b} & {a['n_one_class']}/{a['n_cfg_all']} & "
                         + " & ".join(cell(R[v]) for v in VERSIONS) + r" & & & \\")
    lines += [r"\midrule",
              r"\multicolumn{11}{l}{\textit{One-class probes: newcomers without any fitted head and mean AUC of the "
              r"two fallbacks on the one-class configurations}} \\",
              r"& Tier & $b$ & Units & \multicolumn{3}{l}{No fitted head} & \multicolumn{2}{l}{Isolation Forest} & "
              r"\multicolumn{2}{l}{Coalition (certified)} \\"]
    for r in summ[summ.n_one_class > 0].itertuples(index=False):
        lines.append(f" & {r.tier} & {r.b} & {r.n_units_one_class}/{r.n_units} & "
                     rf"\multicolumn{{3}}{{l}}{{{esc(r.captures_without_fitted_head)}}} & "
                     rf"\multicolumn{{2}}{{l}}{{{fmt(r.auc_newcomer_fallback)}}} & "
                     rf"\multicolumn{{2}}{{l}}{{{fmt(r.auc_certified_fallback)}}} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_table("tab_fallback", lines)


# --------------------------------------------------------------------------- 2-3. test sensitivity and calibration
def power_effect(se, dof, tcrit, power=0.8):
    if not (np.isfinite(se) and se > 0 and dof >= 1):
        return np.nan
    ncp = brentq(lambda d: sps.nct.sf(tcrit, dof, d) - power, 0.0, 200.0, xtol=1e-12)
    return float(ncp * se)


def coverage_multipliers():
    cs = pd.read_csv(COVERAGE)
    if "m_cover95" not in cs.columns:
        raise SystemExit("results/stats/coverage_sim.csv lacks m_cover95: rerun python3 experiments/coverage_sim.py")
    cr = cs[cs.crossed_member_effect > 0]
    # m95: two-sided 95% interval; m_up: the upper 95% bound alone (one-sided 97.5%), used for every upper bound
    return dict(m95=float(cr.m_cover95.max()), m90=float(cr.m_cover90.max()), m_up=float(cr.m_upper975.max()),
                m95_nested=float(cs[cs.crossed_member_effect == 0].m_cover95.max()))


def mde(prim, cal):
    rows = []
    for r in prim.itertuples(index=False):
        dof, se = int(r.df), float(r.se)
        tc_h = float(sps.t.ppf(1 - ALPHA / N_PRIMARY, dof)) if dof >= 1 else np.nan
        tc_a = float(sps.t.ppf(1 - ALPHA, dof)) if dof >= 1 else np.nan
        half = r.hi95_raw - r.mean
        rows.append(dict(label=r.label, version=r.version, system=r.system, tier=r.tier, b=r.b,
                         n_clusters=r.n_clusters, df=dof, mean=r.mean, se=se, lo95=r.lo95, hi95=r.hi95,
                         t_crit_holm=tc_h, t_crit_alpha=tc_a, mde_holm=tc_h * se, mde_alpha=tc_a * se,
                         power80_holm=power_effect(se, dof, tc_h), power80_alpha=power_effect(se, dof, tc_a),
                         m_max=cal["m_up"], calibrated_hi95=r.mean + cal["m_up"] * half,
                         m_max_two_sided=cal["m95"], calibrated_lo95=r.mean - cal["m95"] * half,
                         calibrated_p_holm_reject=bool(r.mean > cal["m_up"] * tc_h * se)))
    return pd.DataFrame(rows)


def mde_table(md, cal):
    S = md[md.version == "spec"].set_index("label")
    small = md[md.n_clusters < 4]
    few = "".join(f" In {r.label} ({VNAME[r.version].lower()}) only {r.n_clusters} clusters remain ({r.df} degrees of "
                  "freedom)." for r in small.itertuples(index=False))
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Sensitivity of the six primary comparisons (AUC, joint head minus newcomer-only head). "
             r"SE is the standard error of the mean of the four cluster differences. The minimum detectable "
             r"difference is the smallest observed mean that the one-sided $t$ test (3 degrees of freedom) would "
             rf"have declared significant at the observed spread, at the first Holm step ($\alpha=0.05/6$, "
             rf"$t_3={md[md.version == 'spec'].t_crit_holm.iloc[0]:.2f}$) and at $\alpha=0.05$ without adjustment "
             rf"($t_3={md[md.version == 'spec'].t_crit_alpha.iloc[0]:.2f}$); the 80\% power column gives the true "
             r"benefit that the same test detects with probability 0.8 (noncentral $t$). The equal-effects bound "
             r"widens the upper half of the 95\% interval by the largest multiplier that the coverage simulation of "
             r"the crossed layout with member effects as large as newcomer effects (experiments/coverage\_sim.py) "
             r"requires for the upper bound alone to hold with probability 0.975 "
             rf"($m_{{\max}}={cal['m_up']:.2f}$): difference $+\,m_{{\max}}\times$(upper bound $-$ difference), "
             r"shown for the three fallback versions (as specified; fitted only, i.e. probes holding both classes; "
             r"shared fallback, i.e. difference set to zero on one-class probes). The bounds calibrated at the "
             r"variance components estimated for each comparison, which the article reports, are in the calibration "
             r"table." + few + "}",
             r"\label{tab:mde}", r"\begin{tabular}{lllr cc c cc cc ccc}", r"\toprule",
             r"& Joint head & Tier & $b$ & Difference & Upper 95\% & SE & \multicolumn{2}{c}{Minimum detectable} & "
             r"\multicolumn{2}{c}{80\% power} & \multicolumn{3}{c}{Equal-effects bound} \\",
             r"\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-14}",
             r"& & & & & & & Holm & $\alpha=0.05$ & Holm & $\alpha=0.05$ & Spec. & Fitted & Shared \\", r"\midrule"]
    for L in sorted(S.index):
        r = S.loc[L]
        calv = [md[(md.label == L) & (md.version == v)].calibrated_hi95.iloc[0] for v in VERSIONS]
        lines.append(f"{L} & {esc(r.system)} & {r.tier} & {r.b} & {sfmt(r['mean'])} & {sfmt(r.hi95)} & "
                     f"{fmt(r.se)} & {fmt(r.mde_holm)} & {fmt(r.mde_alpha)} & {fmt(r.power80_holm)} & "
                     f"{fmt(r.power80_alpha)} & " + " & ".join(sfmt(v) for v in calv) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_table("tab_mde", lines)


# --------------------------------------------------------------------------- 4. secondary family
def secondary(con, cal):
    rows = []
    for ver in VERSIONS:
        d = con[con.version == ver].copy()
        d["p_holm"] = holm(d.p_two.values)
        d["holm_sig"] = d.p_holm < ALPHA
        d["raw_sig"] = d.p_two < ALPHA
        d["direction"] = np.where(d["mean"] > 0, "joint head higher", "newcomer-only head higher")
        d["p_tost_holm"] = holm(d.p_tost.values)
        d["equivalent_tost"] = d.p_tost < ALPHA
        d["equivalent_tost_holm"] = d.p_tost_holm < ALPHA
        h90 = (d.hi90 - d.lo90) / 2
        d["lo90_cal"] = d["mean"] - cal["m90"] * h90
        d["hi90_cal"] = d["mean"] + cal["m90"] * h90
        d["equivalent_calibrated"] = (d.lo90_cal > -SESOI) & (d.hi90_cal < SESOI)
        h95 = d.hi95_raw - d["mean"]
        d["lo95_cal"] = d["mean"] - cal["m95"] * h95
        d["hi95_cal"] = d["mean"] + cal["m95"] * h95
        d["hi_upper_cal"] = d["mean"] + cal["m_up"] * h95           # one-sided calibrated upper bound
        d["t_stat"] = d["mean"] / d.se
        # one-sided sensitivity of every cell at its observed spread (same definitions as mde.csv)
        tch = [sps.t.ppf(1 - ALPHA / N_PRIMARY, int(k)) if k >= 1 else np.nan for k in d.df]
        tca = [sps.t.ppf(1 - ALPHA, int(k)) if k >= 1 else np.nan for k in d.df]
        d["mde_holm6"] = np.asarray(tch) * d.se
        d["mde_alpha"] = np.asarray(tca) * d.se
        d["power80_holm6"] = [power_effect(se, int(k), t) for se, k, t in zip(d.se, d.df, tch)]
        d["power80_alpha"] = [power_effect(se, int(k), t) for se, k, t in zip(d.se, d.df, tca)]
        rows.append(d)
    sec = pd.concat(rows, ignore_index=True)
    cols = ["version", "tier", "system", "store", "b", "n_clusters", "estimable", "df", "n_units", "n_cfg", "n_cfg_all",
            "n_one_class", "mean", "se", "lo95", "hi95", "lo90", "hi90", "p_one", "p_two", "p_holm", "holm_sig",
            "raw_sig", "direction", "p_tost", "p_tost_holm", "equivalent_tost", "equivalent_tost_holm",
            "equivalent", "lo90_cal", "hi90_cal", "equivalent_calibrated", "lo95_cal", "hi95_cal", "hi_upper_cal",
            "t_stat", "mde_holm6",
            "mde_alpha", "power80_holm6", "power80_alpha"]
    sec = sec[cols]
    summ = []
    for ver in VERSIONS:
        d = sec[sec.version == ver]
        pos, neg = d["mean"] > 0, d["mean"] < 0
        for stat, v in (("n_cells", len(d)), ("n_holm_sig", int(d.holm_sig.sum())),
                        ("n_holm_sig_joint_higher", int((d.holm_sig & pos).sum())),
                        ("n_holm_sig_newcomer_higher", int((d.holm_sig & neg).sum())),
                        ("n_raw_sig", int(d.raw_sig.sum())), ("n_raw_sig_joint_higher", int((d.raw_sig & pos).sum())),
                        ("n_raw_sig_newcomer_higher", int((d.raw_sig & neg).sum())),
                        ("n_equivalent_tost", int(d.equivalent_tost.sum())),
                        ("n_equivalent_tost_holm", int(d.equivalent_tost_holm.sum())),
                        ("n_equivalent_calibrated", int(d.equivalent_calibrated.sum())),
                        ("n_positive_mean", int(pos.sum())), ("n_lower_bound_above_zero", int((d.lo95 > 0).sum())),
                        ("min_p_holm", float(d.p_holm.min())), ("max_hi95", float(d.hi95.max())),
                        ("max_hi95_cal", float(d.hi95_cal.max())),
                        ("holm_t_crit", float(sps.t.ppf(1 - ALPHA / (2 * len(d)), 3))),
                        ("max_abs_t", float(d.t_stat.abs().max()))):
            summ.append(dict(version=ver, statistic=stat, value=v))
        mx = d.loc[d.t_stat.abs().idxmax()]
        summ.append(dict(version=ver, statistic="max_abs_t_cell", value=f"{mx.system}, tier {mx.tier}, b = {mx.b}"))
        sig = d[d.holm_sig]
        summ.append(dict(version=ver, statistic="holm_sig_cells",
                         value="; ".join(f"{r.system} {r.tier} b={r.b} ({sfmt(r.mean)})" for r in sig.itertuples())
                         or "none"))
        for disp in JOINT:
            dd = d[d.system == disp]
            summ.append(dict(version=ver, statistic=f"n_holm_sig|{disp}", value=int(dd.holm_sig.sum())))
    return sec, pd.DataFrame(summ)


def secondary_table(sec):
    d = sec[sec.version == "spec"]
    n = len(d)
    k = int(d.holm_sig.sum())
    kpos = int((d.holm_sig & (d["mean"] > 0)).sum())
    kraw = int(d.raw_sig.sum())
    kraw_neg = int((d.raw_sig & (d["mean"] < 0)).sum())
    if k:
        sig_txt = (rf"$^{{\ast}}$: two-sided $t$ test significant after Holm's adjustment over all {n} cells ({k} cells, "
                   rf"{kpos} with the joint head higher). ")
    else:
        sig_txt = (rf"No cell is significant after Holm's adjustment over all {n} cells (smallest adjusted $p$ "
                   rf"{d.p_holm.min():.3f}); without adjustment {kraw} cells have a two-sided $p$ below 0.05, "
                   rf"{kraw_neg} of them with the newcomer-only head higher. ")
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             rf"\caption{{Secondary family: every joint head minus the newcomer-only head (AUC) at every budget in "
             rf"tiers R, Rnf and H, {n} cells, as specified (all configurations). Entries are means of newcomer "
             r"cluster means over splits 1--4 with the 95\% $t$ interval (3 degrees of freedom). " + sig_txt +
             r"$\approx$: equivalent within $\pm0.01$ by the two one-sided tests at level 0.05 "
             r"without adjustment (90\% interval inside $\pm0.01$). The results for the other two fallback versions "
             r"and the Holm-adjusted equivalence tests are in results/stats\_extra/secondary.csv.}",
             r"\label{tab:secondary}", rf"\begin{{tabular}}{{ll{'c' * len(BUDGETS)}}}", r"\toprule",
             "Joint head & Tier & " + " & ".join(f"$b={b}$" for b in BUDGETS) + r" \\", r"\midrule"]
    for i, disp in enumerate(JOINT):
        for tier in TIERS:
            cells = []
            for b in BUDGETS:
                q = d[(d.system == disp) & (d.tier == tier) & (d.b == b)]
                if q.empty:
                    cells.append("--")
                    continue
                r = q.iloc[0].to_dict()
                t = cell(r, show_n=False)
                if r["holm_sig"]:
                    t += r"$^{\ast}$"
                if r["equivalent_tost"]:
                    t += r"\,$\approx$"
                cells.append(t)
            lines.append((esc(disp) if tier == TIERS[0] else "") + f" & {tier} & " + " & ".join(cells) + r" \\")
        if i < len(JOINT) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_table("tab_secondary", lines)


# --------------------------------------------------------------------------- 5. post hoc published method
def split0_choice(df, C, tier):
    """Per-tier split-0 choice: results/tuning/split0_choices.json ('best_published_per_tier') for the tiers it
    lists (R and H, the tuning tiers); otherwise the highest mean AUC at b = 20 on split 0 of the store among the
    split-0 candidates (tier Rnf).  Returns (system, source)."""
    per = _REC.get("best_published_per_tier") or {}
    if per.get(tier) in PUBLISHED:
        return per[tier], "split0_choices.json"
    best, val = None, -np.inf
    for disp in SPLIT0_CANDIDATES:
        s = C.name(disp)
        d = df[(df.system == s) & (df.b == 20) & (df.split == 0) & (df.tier == tier)]
        if len(d) and d.auc.mean() > val:
            best, val = disp, float(d.auc.mean())
    return best, "split 0 of the store"


def published(con, df, C, bp):
    rows = []
    for tier in TIERS:
        tc, tv = split0_choice(df, C, tier)
        for b in (20, 50):
            d = con[(con.version == "spec") & (con.tier == tier) & (con.b == b) & con.system.isin(PUBLISHED)]
            imax = d.hi95.idxmax()
            for r in d.itertuples():
                rows.append(dict(tier=tier, b=b, system=r.system, mean=r.mean, lo95=r.lo95, hi95=r.hi95,
                                 p_one=r.p_one, n_clusters=r.n_clusters,
                                 split0_candidate=r.system in SPLIT0_CANDIDATES,
                                 chosen_split0_pooled=r.system == bp, chosen_split0_tier=r.system == tc,
                                 split0_tier_choice=tc, split0_tier_choice_source=tv,
                                 posthoc_max_hi=bool(r.Index == imax)))
    pub = pd.DataFrame(rows)
    pub["system"] = pd.Categorical(pub["system"], PUBLISHED, ordered=True)
    pub["tier"] = pd.Categorical(pub["tier"], TIERS, ordered=True)
    pub = pub.sort_values(["tier", "b", "system"]).reset_index(drop=True)
    pub["system"] = pub["system"].astype(str)
    pub["tier"] = pub["tier"].astype(str)
    return pub


def published_table(pub, bp):
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Published integration methods minus the newcomer-only head (AUC, mean of newcomer cluster "
             r"means over splits 1--4, 95\% $t$ interval, 3 degrees of freedom), as specified. P5 and P6 tested "
             rf"the method selected on split 0 with tiers R and H pooled ({esc(bp)}, $\dagger$). Selecting on "
             r"split 0 within each tier would have chosen the method marked $\ddagger$, and choosing after the "
             r"fact the method with the largest upper bound (bold) would report a larger compatible benefit. The "
             r"protocol fixed only the pooled choice; the other two are shown for comparison."
             + "".join(f" The per-tier choice for tier {t}, which was not a tuning tier, is the candidate with the "
                       f"highest mean AUC on split 0 of tier {t} at $b=20$." for t in TIERS
                       if pub[pub.tier == t].split0_tier_choice_source.iloc[0] != "split0_choices.json")
             + "".join(f" {esc(m)} was not among the split-0 candidates." for m in PUBLISHED if m not in SPLIT0_CANDIDATES)
             + "}", r"\label{tab:published}", r"\begin{tabular}{llcc}", r"\toprule",
             r"Tier & Method & $b=20$ & $b=50$ \\", r"\midrule"]
    for ti, tier in enumerate(TIERS):
        d = pub[pub.tier == tier]
        for k, disp in enumerate(PUBLISHED):
            cells = []
            for b in (20, 50):
                r = d[(d.system == disp) & (d.b == b)].iloc[0]
                t = (sfmt(r["mean"]) + r"\,{\tiny[" + sfmt(r.lo95) + ", "
                     + (r"\textbf{" + sfmt(r.hi95) + "}" if r.posthoc_max_hi else sfmt(r.hi95)) + "]}")
                cells.append(t)
            mark = (r"$^{\dagger}$" if disp == bp else "") + (r"$^{\ddagger}$" if d[d.system == disp].chosen_split0_tier.iloc[0] else "")
            lines.append((tier if k == 0 else "") + f" & {esc(disp)}{mark} & " + " & ".join(cells) + r" \\")
        lines.append(r"\bottomrule" if ti == len(TIERS) - 1 else r"\midrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    write_table("tab_published", lines)


# --------------------------------------------------------------------------- 6. F1 and low-FPR metrics
def metric_contrasts(df, C, metric, spec, label_metric=None, versions=("spec", "fitted")):
    newc = C.name(NEWC)
    rows = []
    for lab, disp, tier, b in spec:
        for ver in versions:
            r, _ = contrast(df, C.name(disp), newc, metric, tier, b, ver)
            if r is None:
                continue
            rows.append(dict(metric=label_metric or metric, label=lab, version=ver, system=disp, tier=tier, b=b,
                             **{k: v for k, v in r.items() if k != "cm"}))
    return rows


def f1_analyses(df, C, spec):
    rows = metric_contrasts(df, C, "f1", spec)
    newc = C.name(NEWC)
    for tier in TIERS:
        for disp in JOINT:
            for b in BUDGETS:
                for ver in ("spec", "fitted"):
                    r, _ = contrast(df, C.name(disp), newc, "f1", tier, b, ver)
                    if r is not None:
                        rows.append(dict(metric="f1", label="", version=ver, system=disp, tier=tier, b=b,
                                         **{k: v for k, v in r.items() if k != "cm"}))
    f1c = pd.DataFrame(rows)
    means = []
    for tier in TIERS:
        for disp in F1_SYSTEMS:
            s = C.name(disp)
            if s is None:
                continue
            for b in F1_BUDGETS:
                u = st.unit_values(df, s, "f1", tier, b, SPL)
                if u.empty:
                    continue
                r = st.t_interval(st.cluster_means(u).values)
                lo, hi, _ = st.clip_range(r["lo"], r["hi"], 0.0, 1.0)
                means.append(dict(tier=tier, system=disp, b=b, mean=r["mean"], lo95=lo, hi95=hi, n_clusters=r["n"]))
    return f1c, pd.DataFrame(means)


def load_primary_metrics(df):
    """results/primary_metrics/rows.csv (if present): one row per configuration with extra metrics.  Returns
    (frame in store layout with n1, list of metric columns) or (None, [])."""
    if not os.path.exists(PRIMARY_METRICS):
        return None, []
    try:
        pm = pd.read_csv(PRIMARY_METRICS)
    except Exception as e:  # pragma: no cover
        print(f"skip {PRIMARY_METRICS}: {type(e).__name__}")
        return None, []
    ren = {"newcomer": "T", "coalition": "S", "budget": "b", "member_set": "S"}
    pm = pm.rename(columns={k: v for k, v in ren.items() if k in pm.columns and v not in pm.columns})
    need = {"tier", "split", "T", "S", "system", "b"}
    if not need <= set(pm.columns):
        print(f"{PRIMARY_METRICS}: missing key columns {sorted(need - set(pm.columns))}; skipped")
        return None, []
    keys = {"tier", "split", "T", "S", "system", "b", "k", "n1", "seconds", "hash", "key_hash", "reported"}
    pat = re.compile(r"^(tpr|fpr|recall|prec|f1|wauc|w_auc|weighted|auc_)|weight.*auc|auc.*weight", re.I)
    mets = [c for c in pm.columns if c not in keys and pat.search(c) and pd.api.types.is_numeric_dtype(pm[c])]
    alias = {}
    for disp, names in es.ALIASES.items():
        for n in names:
            alias[n] = disp
    store_name = {}
    for disp in set(alias.values()) | set(JOINT) | {NEWC}:
        s = None
        for cand in es.ALIASES.get(disp, [disp]):
            if cand in set(df.system):
                s = cand
                break
        store_name[disp] = s or disp
    pm["system"] = [store_name.get(alias.get(s, s), s) for s in pm["system"].astype(str)]
    pm["S"] = pm["S"].astype(str)
    pm["split"] = pm["split"].astype(int)
    pm["b"] = pm["b"].astype(int)
    pm = pm[pm.tier.isin(TIERS) & pm.split.isin(SPL)]
    if "n1" not in pm.columns:
        n1 = df[df.system == store_name[NEWC]][["tier", "split", "T", "b", "n1"]].drop_duplicates()
        pm = pm.merge(n1, on=["tier", "split", "T", "b"], how="left")
    return pm, mets


def f1_table(f1c, f1m, pmc, bp):
    P = f1c[f1c.label != ""]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{F1 at each system's own threshold (predicted attack probability 0.5) on the newcomer's "
             r"evaluation flows. Top: the six primary contrasts (joint head minus newcomer-only head), as specified "
             r"and on configurations whose probe holds both classes (fitted only). Bottom: mean F1 of the main "
             r"systems. Entries are means of newcomer cluster means over splits 1--4 with the 95\% $t$ interval on "
             r"the cluster means (clusters $-\,1$ degrees of freedom; cl.: clusters left)."
             + (r" Middle blocks: the same contrasts for the AUC and F1 with every evaluation vector weighted by its "
                r"multiplicity in the pool, and for the true-positive rate at oracle operating points set on the "
                r"evaluation benign scores (false-positive rates of 0.1\% and 1\%)."
                if pmc is not None and len(pmc) else "") + "}",
             r"\label{tab:f1}", r"\begin{tabular}{lllr cc}", r"\toprule",
             r"& Joint head & Tier & $b$ & As specified & Fitted only \\", r"\midrule"]
    for L in sorted(P.label.unique()):
        a = P[(P.label == L) & (P.version == "spec")].iloc[0]
        cells = [cell(P[(P.label == L) & (P.version == v)].iloc[0].to_dict()) for v in ("spec", "fitted")]
        lines.append(f"{L} & {esc(a.system)} & {a.tier} & {a.b} & " + " & ".join(cells) + r" \\")
    if pmc is not None and len(pmc):
        met_label = {"auc_weighted": "AUC, multiplicity-weighted", "f1_weighted": "F1, multiplicity-weighted",
                     "tpr_at_fpr01": r"TPR at an oracle false-positive rate of 0.1\%",
                     "tpr_at_fpr1": r"TPR at an oracle false-positive rate of 1\%"}
        for met in sorted(pmc.metric.unique()):
            if met == "f1":
                continue
            lines += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\textit{{{met_label.get(met, esc(met))}}}}} \\"]
            Q = pmc[pmc.metric == met]
            for L in sorted(Q.label.unique()):
                a = Q[(Q.label == L) & (Q.version == "spec")].iloc[0]
                cells = []
                for v in ("spec", "fitted"):
                    q = Q[(Q.label == L) & (Q.version == v)]
                    cells.append(cell(q.iloc[0].to_dict()) if len(q) else "--")
                lines.append(f"{L} & {esc(a.system)} & {a.tier} & {a.b} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\vspace{4pt}", "",
              rf"\begin{{tabular}}{{ll{'c' * len(F1_BUDGETS)}}}", r"\toprule",
              "Tier & System & " + " & ".join(f"$b={b}$" for b in F1_BUDGETS) + r" \\", r"\midrule"]
    for ti, tier in enumerate(TIERS):
        for k, disp in enumerate(F1_SYSTEMS):
            q = f1m[(f1m.tier == tier) & (f1m.system == disp)]
            if q.empty:
                continue
            cells = []
            for b in F1_BUDGETS:
                r = q[q.b == b]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                cells.append(fmt(r["mean"]) + r"\,{\tiny[" + fmt(r.lo95) + ", " + fmt(r.hi95) + "]}")
            lines.append((tier if k == 0 else "") + f" & {esc(disp)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\bottomrule" if ti == len(TIERS) - 1 else r"\midrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    write_table("tab_f1", lines)


# --------------------------------------------------------------------------- 7. label-cost planning
def censored(b95, n_pool):
    """experiments/derive_summaries.censored: missing or equal to the probe pool."""
    return b95.isna() | (b95 >= n_pool)


def refined_b(u, pi, N, variance="null", target=0.95):
    """Smallest integer b in [2, N] from which P(probe AUC on the correct side) >= target, with
    P = P(both classes in the probe) * Phi(u / sd_b), sd_b^2 = V(n1, n0) * (N - b) / (N - 1) (sampling without
    replacement from the pool), n1 = pi b, n0 = (1 - pi) b; V is the null variance (n0 + n1 + 1) / (12 n0 n1)
    or the Hanley-McNeil variance at AUC 1/2 + u."""
    if not (np.isfinite(u) and u > 0):
        return np.nan
    b = np.arange(2, int(N) + 1, dtype=float)
    n1 = np.maximum(pi * b, 1.0)
    n0 = np.maximum((1 - pi) * b, 1.0)
    if variance == "null":
        V = (n0 + n1 + 1) / (12 * n0 * n1)
    else:
        A = 0.5 + u
        q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
        V = (A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n0 - 1) * (q2 - A * A)) / (n0 * n1)
    fpc = np.maximum((N - b) / (N - 1), 0.0)
    sd = np.sqrt(np.maximum(V * fpc, 0.0))
    with np.errstate(divide="ignore"):
        z = np.where(sd > 0, u / np.where(sd > 0, sd, 1.0), np.inf)
    both = 1 - (1 - pi) ** b - pi ** b
    p = both * sps.norm.cdf(z)
    ok = p >= target
    bad = np.where(~ok)[0]
    if not len(bad):
        return 2.0
    i = bad[-1] + 1
    return float(b[i]) if i < len(b) else np.nan


def snap(bv):
    """Smallest sign-cost grid budget >= b (the measured b95 lives on this grid)."""
    if not np.isfinite(bv):
        return np.nan
    g = SIGN_GRID[SIGN_GRID >= bv]
    return float(g[0]) if len(g) else np.nan


def normal_approx():
    d = pd.read_csv(SIGN_COST)
    d = d[(d.kind == "inverted detector") & d.split.isin(SPL)].copy().reset_index(drop=True)
    d["rate"] = d["rate"].astype(str)
    z = float(sps.norm.ppf(0.95))
    pq = d.pi * (1 - d.pi)
    d["b_simple"] = z ** 2 / (12 * pq * d.u ** 2)
    d["b_exact_null"] = (z ** 2 + np.sqrt(z ** 4 + 48 * pq * d.u ** 2 * z ** 2)) / (24 * pq * d.u ** 2)
    d["b_simple_grid"] = [snap(v) for v in d.b_simple]
    d["b_refined_null"] = [refined_b(u, p, n, "null") for u, p, n in zip(d.u, d.pi, d.n_pool)]
    d["b_refined_hm"] = [refined_b(u, p, n, "hm") for u, p, n in zip(d.u, d.pi, d.n_pool)]
    d["censored"] = censored(d.b95, d.n_pool)
    preds = ["b_simple", "b_exact_null", "b_simple_grid", "b_refined_null", "b_refined_hm"]
    for p in preds:
        d["ratio_" + p[2:]] = np.where(d.censored, np.nan, d.b95 / d[p])
    rows = []
    for rate in ("natural", "0.01"):
        for tier in TIERS + ["all"]:
            g = d[(d.rate == rate) & ((d.tier == tier) if tier != "all" else True)]
            u = g[~g.censored]
            for p in preds:
                r = u["ratio_" + p[2:]].dropna()
                base = dict(tier=tier, rate=rate, predictor=p[2:])
                rows += [dict(base, statistic="n", value=len(g), n=len(g)),
                         dict(base, statistic="n_uncensored", value=len(u), n=len(g)),
                         dict(base, statistic="n_censored", value=int(g.censored.sum()), n=len(g)),
                         dict(base, statistic="n_censored_pool_side_wrong",
                              value=int((g.censored & ~g.pool_side_agrees.astype(bool)).sum()), n=len(g)),
                         dict(base, statistic="n_censored_predicted_beyond_pool",
                              value=int((g.censored & (g[p].isna() | (g[p] >= g.n_pool))).sum()), n=len(g)),
                         dict(base, statistic="median_ratio", value=float(r.median()) if len(r) else np.nan, n=len(r)),
                         dict(base, statistic="q25_ratio", value=float(r.quantile(0.25)) if len(r) else np.nan, n=len(r)),
                         dict(base, statistic="q75_ratio", value=float(r.quantile(0.75)) if len(r) else np.nan, n=len(r)),
                         dict(base, statistic="pct_within_factor2",
                              value=100.0 * float(((r >= 0.5) & (r <= 2)).mean()) if len(r) else np.nan, n=len(r)),
                         dict(base, statistic="median_predicted", value=float(g[p].median()), n=len(g))]
    keep = ["tier", "split", "newcomer", "coalition", "detector", "rate", "pi", "u", "auc_pool", "pool_side_agrees",
            "b95", "n_pool", "censored"] + preds + ["ratio_" + p[2:] for p in preds]
    return d[keep], pd.DataFrame(rows)


# --------------------------------------------------------------------------- 8. calibration at estimated components
CAL_REPS = 20000
CAL_SEED = 7
CAL_MODELS = [("averaged", 1.0), ("additive", 12.0 / 7.0)]
CAL_COMPONENTS = ["plain", "corrected"]
CAL_DISTS = ["normal", "t3"]
RATIO_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
NOISE_GRID = [0.25, 1.0, 2.5]
LAMBDA_GRID = [("averaged", 1.0), ("additive", 12.0 / 7.0), ("stress", 2.0)]


def corpora_family(tier):
    from scorers import CORPORA
    return list(CORPORA["H" if str(tier).startswith("H") else "R"])


def sim_multipliers(reps, sa, sc, se, lam, dist, seed, J=4, M=4, S=4):
    """Generator of experiments/coverage_sim.py with a separate member SD: unit d[j, s] = a_j + (lam / (M - 1))
    sum_{m != j} c_m + e[j, s] for the J newcomers present (newcomer j is corpus j; the M corpora are members).
    Draw order a, c, e as in coverage_sim (with sc = sa, J = M = 4 the draws are identical).  Returns the
    multipliers of the 95% half-width for exact two-sided 95% coverage (m95) and for the upper bound alone to
    hold with probability 0.975 (m_up)."""
    rng = np.random.default_rng(seed)

    def draw(size, sd):
        if dist == "normal":
            return rng.normal(0.0, sd, size)
        return rng.standard_t(3, size) * sd / np.sqrt(3.0)
    a = draw((reps, J), sa)
    c = draw((reps, M), sc)
    e = draw((reps, J, S), se)
    cross = (c.sum(axis=1, keepdims=True) - c[:, :J]) / (M - 1) * lam
    cm = ((a + cross)[:, :, None] + e).mean(axis=2)
    se_ = cm.std(axis=1, ddof=1) / np.sqrt(J)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = cm.mean(axis=1) / se_
    T = T[np.isfinite(T)]
    q = sps.t.ppf(0.975, J - 1)
    return float(np.quantile(np.abs(T), 0.95) / q), float(-np.quantile(T, 0.025) / q)


def decompose(m, members, model):
    """Fixed-effect decomposition of configuration differences d[j, s, S] = u[j, s] + sum_{m in S} w_S c_m + error,
    with u a newcomer-split effect, member effects c summing to zero and w_S = 1/|S| (averaged members) or 1
    (additive members).  Returns SDs of the newcomer effects (mean of u over splits), of the member effects
    and of the split effects within newcomers, plain and with the sampling noise removed (method of moments)."""
    units = sorted(set(zip(m["T"], m["split"])))
    uidx = {u: i for i, u in enumerate(units)}
    n, U, M = len(m), len(units), len(members)
    Xu, W = np.zeros((n, U)), np.zeros((n, M))
    for r, (T, s, S) in enumerate(zip(m["T"], m["split"], m["S"])):
        Xu[r, uidx[(T, s)]] = 1.0
        mem = str(S).split("+")
        for mm in mem:
            W[r, members.index(mm)] = 1.0 / len(mem) if model == "averaged" else 1.0
    Z = np.vstack([np.eye(M - 1), -np.ones(M - 1)])
    X = np.hstack([Xu, W @ Z])
    y = m["d"].to_numpy(dtype=float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u, c = beta[:U], Z @ beta[U:]
    res = y - X @ beta
    dof = max(n - np.linalg.matrix_rank(X), 1)
    cov = (res @ res / dof) * np.linalg.pinv(X.T @ X)
    Vc = Z @ cov[U:, U:] @ Z.T
    ut = pd.DataFrame(dict(T=[a for a, _ in units], u=u))
    ubar = ut.groupby("T").u.mean()
    within = ut.groupby("T").u.var(ddof=1)
    s2e = float(within.mean()) if within.notna().any() else 0.0
    nsp = float(ut.groupby("T").size().mean())
    sa = float(ubar.std(ddof=1))
    sa_c = float(np.sqrt(max(ubar.var(ddof=1) - s2e / nsp, 0.0)))
    sc = float(c.std(ddof=1))
    noise = float((np.trace(Vc) - Vc.sum() / M) / (M - 1))
    sc_c = float(np.sqrt(max(c.var(ddof=1) - noise, 0.0)))
    return dict(sd_newcomer=sa, sd_member=sc, sd_split=float(np.sqrt(s2e)), sd_newcomer_corrected=sa_c,
                sd_member_corrected=sc_c, n_newcomers=int(len(ubar)), n_members=M)


def calibration(df, C, prim, cal):
    """Per primary comparison and fallback version: variance components, the multiplier of the generator at the
    estimated components for every model variant (averaged or additive member effects; plain or noise-corrected
    components; Gaussian or t3 effects), and the calibrated upper bounds.  'Matching' is the variant of the
    decomposition used in the text (averaged members, plain components, Gaussian effects); 'conservative' is the largest
    one-sided multiplier over the eight variants; 'generic' is the equal-effects value of coverage_sim.csv."""
    newc = C.name(NEWC)
    comp_rows, bound_rows = [], []
    for r in prim.itertuples(index=False):
        m = apply_version(paired_cfg(df, C.name(r.system), newc, "auc", r.tier, r.b), r.version)
        members = corpora_family(r.tier)
        half = r.hi95_raw - r.mean
        variants = []
        for model, lam in CAL_MODELS:
            dec = decompose(m, members, model)
            for comp in CAL_COMPONENTS:
                sa = dec["sd_newcomer"] if comp == "plain" else dec["sd_newcomer_corrected"]
                sc = dec["sd_member"] if comp == "plain" else dec["sd_member_corrected"]
                se = dec["sd_split"]
                for dist in CAL_DISTS:
                    if sa + sc + se <= 0:
                        m95 = mup = np.nan
                    else:
                        m95, mup = sim_multipliers(CAL_REPS, sa, sc, se, lam, dist, CAL_SEED, J=dec["n_newcomers"],
                                                   M=len(members))
                    row = dict(label=r.label, version=r.version, system=r.system, tier=r.tier, b=r.b, model=model,
                               lam=lam, components=comp, dist=dist, sd_newcomer=sa, sd_member=sc, sd_split=se,
                               ratio_member_newcomer=sc / sa if sa > 0 else np.inf,
                               ratio_split_newcomer=se / sa if sa > 0 else np.inf, n_newcomers=dec["n_newcomers"],
                               m95=m95, m_up=mup)
                    comp_rows.append(row)
                    variants.append(row)
        V = pd.DataFrame(variants)
        match = V[(V.model == "averaged") & (V.components == "plain") & (V.dist == "normal")].iloc[0]
        cons = V.loc[V.m_up.idxmax()]
        # sensitivity: the one-sided 95% upper confidence limit of the member/newcomer SD ratio, from
        # (s_c^2 / sigma_c^2) / (s_a^2 / sigma_a^2) ~ F(df_c, df_a) with df = members - 1 and newcomers - 1
        dfa, dfc = max(int(match.n_newcomers) - 1, 1), len(members) - 1
        ratio_ul = float(match.ratio_member_newcomer * np.sqrt(sps.f.ppf(0.95, dfa, dfc)))
        ul = []
        for model, lam in CAL_MODELS:
            for dist in CAL_DISTS:
                ul.append((sim_multipliers(CAL_REPS, match.sd_newcomer, ratio_ul * match.sd_newcomer, match.sd_split,
                                           lam, dist, CAL_SEED, J=int(match.n_newcomers), M=len(members))[1],
                           f"{model}, {dist}"))
        m_ul, ul_variant = max(ul)
        bound_rows.append(dict(label=r.label, version=r.version, system=r.system, tier=r.tier, b=r.b, mean=r.mean,
                               hi95=r.hi95, n_clusters=r.n_clusters,
                               ratio_member_newcomer=match.ratio_member_newcomer,
                               ratio_split_newcomer=match.ratio_split_newcomer,
                               m_match=match.m_up, m95_match=match.m95, hi_match=r.mean + match.m_up * half,
                               m_cons=cons.m_up, cons_variant=f"{cons.model}, {cons.components}, {cons.dist}",
                               hi_cons=r.mean + cons.m_up * half,
                               m_generic=cal["m_up"], hi_generic=r.mean + cal["m_up"] * half,
                               m_most=max(cons.m_up, cal["m_up"]), hi_most=r.mean + max(cons.m_up, cal["m_up"]) * half,
                               m_generic_two_sided=cal["m95"], hi_generic_two_sided=r.mean + cal["m95"] * half,
                               ratio_upper95=ratio_ul, f_factor_ul=float(np.sqrt(sps.f.ppf(0.95, dfa, dfc))), m_ul=m_ul,
                               ul_variant=ul_variant, hi_ul=r.mean + m_ul * half,
                               hi_most_ul=r.mean + max(m_ul, cal["m_up"]) * half))
    grid = []
    for name, lam in LAMBDA_GRID:
        for rho in RATIO_GRID:
            for noise in NOISE_GRID:
                for dist in CAL_DISTS:
                    m95, mup = sim_multipliers(CAL_REPS, 1.0, rho, noise, lam, dist, CAL_SEED)
                    grid.append(dict(model=name, lam=lam, ratio_member_newcomer=rho, ratio_split_newcomer=noise,
                                     dist=dist, m95=m95, m_up=mup))
    # the 24 settings of experiments/coverage_sim.py (same seeds) with member effects entering additively
    # (lambda = 12/7) or at lambda = 2; lambda = 1 reproduces results/stats/coverage_sim.csv exactly
    import itertools
    settings = list(itertools.product([0.005, 0.02, 0.05], [0.005, 0.02], [0.0, 1.0], ["normal", "t3"]))
    for name, lam in LAMBDA_GRID:
        for i, (sd_a, sd_e, crossed, dist) in enumerate(settings):
            if not crossed:
                continue
            m95, mup = sim_multipliers(CAL_REPS, sd_a, sd_a, sd_e, lam, dist, 1000 + i)
            grid.append(dict(model=f"coverage_sim settings, {name}", lam=lam, ratio_member_newcomer=1.0,
                             ratio_split_newcomer=sd_e / sd_a, dist=dist, m95=m95, m_up=mup, sd_newcomer=sd_a))
    return pd.DataFrame(comp_rows), pd.DataFrame(bound_rows), pd.DataFrame(grid)


def calibration_table(cb, grid, cal):
    S = cb[cb.version == "spec"].set_index("label")
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Calibration of the upper bounds for the crossed design at the variance components estimated "
             r"for each primary comparison (as specified). A fixed-effect decomposition of the 112 configuration "
             r"differences into newcomer-split effects and member effects (each coalition's effect the average of "
             r"its members' effects) gives the standard deviations of newcomer, member and split effects; the "
             r"coverage generator is then run at these components (20{,}000 replicates). $m$ is the factor by "
             r"which the upper half of the 95\% interval must be widened for the upper bound to hold with "
             r"probability 0.975. Matching: averaged member effects, plain components, Gaussian effects. "
             r"Largest over variants (the bound calibrated at the estimated components): the largest $m$ over eight variants (averaged or additive member effects, plain or "
             r"noise-corrected components, Gaussian or $t_3$ effects). Generic: the largest $m$ of the "
             rf"equal-effects simulation ($m={cal['m_up']:.2f}$). Upper limit: the largest $m$ over averaged or "
             r"additive member effects and Gaussian or $t_3$ effects when the member/newcomer ratio is set to its "
             r"one-sided 95\% upper confidence limit (estimate times $\sqrt{F_{0.95}(3,3)}$, since both standard "
             r"deviations rest on four newcomers and four members), the split component kept at its estimate. "
             r"Lower panel: $m$ as a function of the ratio of "
             r"member to newcomer standard deviations, Gaussian effects, for averaged ($\lambda=1$) and additive "
             r"($\lambda=12/7$) member effects at three ratios $\sigma_e/\sigma_a$ of split to newcomer standard "
             r"deviations.}",
             r"\label{tab:calibration}", r"\begin{tabular}{lllr cc cc ccc c ccc}", r"\toprule",
             r"& Joint head & Tier & $b$ & $\sigma_c/\sigma_a$ & $\sigma_e/\sigma_a$ & \multicolumn{2}{c}{Matching} & "
             r"\multicolumn{3}{c}{Largest over variants} & Generic & \multicolumn{3}{c}{Upper limit of $\sigma_c/\sigma_a$} \\",
             r"\cmidrule(lr){7-8}\cmidrule(lr){9-11}\cmidrule(lr){12-12}\cmidrule(lr){13-15}",
             r"& & & & & & $m$ & Bound & $m$ & Variant & Bound & Bound & Ratio & $m$ & Bound \\", r"\midrule"]
    for L in sorted(S.index):
        r = S.loc[L]
        lines.append(f"{L} & {esc(r.system)} & {r.tier} & {r.b} & {fmt(r.ratio_member_newcomer, 2)} & "
                     f"{fmt(r.ratio_split_newcomer, 2)} & {fmt(r.m_match, 2)} & {sfmt(r.hi_match)} & "
                     f"{fmt(r.m_cons, 2)} & {esc(r.cons_variant)} & {sfmt(r.hi_cons)} & {sfmt(r.hi_generic)} & "
                     f"{fmt(r.ratio_upper95, 2)} & {fmt(r.m_ul, 2)} & {sfmt(r.hi_ul)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\vspace{4pt}", "",
              r"\begin{tabular}{c ccc ccc}", r"\toprule",
              r"& \multicolumn{3}{c}{Averaged members, $\sigma_e/\sigma_a$} & "
              r"\multicolumn{3}{c}{Additive members, $\sigma_e/\sigma_a$} \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              r"$\sigma_c/\sigma_a$ & " + " & ".join(f"{v:g}" for v in NOISE_GRID * 2) + r" \\", r"\midrule"]
    G = grid[grid.dist == "normal"]
    for rho in RATIO_GRID:
        cells = []
        for model in ("averaged", "additive"):
            for noise in NOISE_GRID:
                q = G[(G.model == model) & np.isclose(G.ratio_member_newcomer, rho) & np.isclose(G.ratio_split_newcomer, noise)]
                cells.append(fmt(q.m_up.iloc[0], 2))
        lines.append(f"{rho:g} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_table("tab_calibration", lines)


# --------------------------------------------------------------------------- 9. cells where a joint head leads
def leads(sec):
    """Every cell of the secondary family with a positive mean difference, in each fallback version, with the
    unadjusted 95% interval; 'excludes zero' when the lower bound is above zero, 'touches zero' when it prints
    as 0.000 at three decimals."""
    d = sec[sec["mean"] > 0].copy()
    d["excludes_zero"] = d.lo95 > 0
    d["touches_zero"] = [fmt(v) in ("0.000", "-0.000") for v in d.lo95]
    d = d[["version", "tier", "system", "b", "mean", "lo95", "hi95", "se", "t_stat", "p_two", "p_holm",
           "excludes_zero", "touches_zero", "n_clusters"]]
    summ = []
    for ver in VERSIONS:
        rr = d.tier.isin(["R", "Rnf"]) & (d.b <= 20)
        for scope, sel in (("matched control", d.system == "Matched control"), ("any joint head", d.system.notna()),
                           ("matched control, R and Rnf, b <= 20", (d.system == "Matched control") & rr)):
            q = d[(d.version == ver) & sel]
            for stat, v in (("n_positive", len(q)), ("n_excludes_zero", int(q.excludes_zero.sum())),
                            ("n_touches_zero", int(q.touches_zero.sum()))):
                summ.append(dict(version=ver, scope=scope, statistic=stat, value=v))
            summ.append(dict(version=ver, scope=scope, statistic="cells",
                             value="; ".join(f"{r.system} {r.tier} b={r.b}" for r in q.itertuples()) or "none"))
    return d, pd.DataFrame(summ)


def leads_table(ld):
    keys = ld[ld.version.isin(["fitted", "shared"])][["system", "tier", "b"]].drop_duplicates()
    keys["o1"] = keys.system.map({s: i for i, s in enumerate(JOINT)})
    keys["o2"] = keys.tier.map({t: i for i, t in enumerate(TIERS)})
    keys = keys.sort_values(["o1", "o2", "b"])
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Every cell of the secondary family in which a joint head leads the newcomer-only head (positive "
             r"mean AUC difference) once fallbacks are equalized (fitted only or shared fallback), with the "
             r"unadjusted 95\% $t$ interval on the newcomer cluster means; the as-specified value is given for "
             r"reference. $^{+}$: lower bound above zero; $^{0}$: lower bound 0.000 at three decimals. No cell "
             r"survives Holm's adjustment over the family. Tiers R and Rnf share their newcomers.}",
             r"\label{tab:leads}", r"\begin{tabular}{llr ccc}", r"\toprule",
             r"Joint head & Tier & $b$ & As specified & Fitted only & Shared fallback \\", r"\midrule"]
    allv = {}
    for r in ld.itertuples(index=False):
        allv[(r.version, r.system, r.tier, int(r.b))] = r
    for k in keys.itertuples(index=False):
        cells = []
        for ver in VERSIONS:
            r = allv.get((ver, k.system, k.tier, int(k.b)))
            if r is None:
                cells.append(r"$\le 0$")
                continue
            t = sfmt(r.mean) + r"\,{\tiny[" + sfmt(r.lo95) + ", " + sfmt(r.hi95) + "]}"
            t += r"$^{+}$" if r.excludes_zero else (r"$^{0}$" if r.touches_zero else "")
            cells.append(t)
        lines.append(f"{esc(k.system)} & {k.tier} & {k.b} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_table("tab_leads", lines)


# --------------------------------------------------------------------------- 10. coalition size
SIZE_BUDGETS = [10, 20, 50, 200]


def coalition_size(df, C):
    newc = C.name(NEWC)
    rows = []
    for tier in TIERS:
        for disp in JOINT:
            s = C.name(disp)
            if s is None:
                continue
            for b in SIZE_BUDGETS:
                m0 = paired_cfg(df, s, newc, "auc", tier, b)
                for k in (1, 2, 3):
                    for ver in ("spec", "shared"):
                        mv = apply_version(m0[m0["k"] == k], ver)
                        cm = st.cluster_means(to_units(mv))
                        r = summarize(cm.values)
                        rows.append(dict(version=ver, tier=tier, system=disp, b=b, k=k, n_cfg=len(mv),
                                         **{kk: v for kk, v in r.items()}))
    return pd.DataFrame(rows)


def coalition_size_table(cs, bp):
    systems = ["Certified joint head", "Matched control"] + ([bp] if bp not in ("Certified joint head", "Matched control") else [])
    d = cs[cs.version == "spec"]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{AUC difference joint head minus newcomer-only head by coalition size $k$ (number of members), "
             r"as specified. Each newcomer has three coalitions of one member, three of two and one of three; the "
             r"unit is the newcomer-split mean over the coalitions of size $k$, and entries are means of the four "
             r"newcomer cluster means over splits 1--4 with the 95\% $t$ interval (3 degrees of freedom). The "
             r"primary comparisons average the seven coalitions, so the full coalition carries one seventh of their "
             r"weight. All joint heads are in results/stats\_extra/coalition\_size.csv.}",
             r"\label{tab:coalition_size}", rf"\begin{{tabular}}{{llc{'c' * len(SIZE_BUDGETS)}}}", r"\toprule",
             "Joint head & Tier & $k$ & " + " & ".join(f"$b={b}$" for b in SIZE_BUDGETS) + r" \\", r"\midrule"]
    for i, disp in enumerate(systems):
        for tier in TIERS:
            for k in (1, 2, 3):
                cells = []
                for b in SIZE_BUDGETS:
                    q = d[(d.system == disp) & (d.tier == tier) & (d.b == b) & (d.k == k)]
                    cells.append(cell(q.iloc[0].to_dict(), show_n=False) if len(q) else "--")
                lab = esc(disp) if (tier == TIERS[0] and k == 1) else ""
                lines.append(f"{lab} & {tier if k == 1 else ''} & {k} & " + " & ".join(cells) + r" \\")
        if i < len(systems) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_table("tab_coalition_size", lines)


# --------------------------------------------------------------------------- 11. sign correction without the newcomer's channels
SIGN_PAIRS = [("Probe flip", "Native fusion"), ("SUMMA + probe sign", "SUMMA")]


def sign_correction(df, C):
    rows = []
    for tier in TIERS:
        for a, o in SIGN_PAIRS:
            sa, so = C.name(a), C.name(o)
            if sa is None or so is None:
                continue
            for b in BUDGETS:
                for ver in ("spec", "fitted"):
                    r, _ = contrast(df, sa, so, "auc", tier, b, ver)
                    if r is not None:
                        rows.append(dict(version=ver, tier=tier, system=a, other=o, b=b,
                                         **{k: v for k, v in r.items() if k != "cm"}))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 12. positive control by capture (tier Rs)
PC_BUDGETS = [0, 10, 20, 50, 100, 200, 500]
PC_PAIRS = [("SNI-CIDS as published", NEWC), ("SNI-CIDS + local channels", NEWC), ("Certified joint head", NEWC),
            ("Sign-constrained joint head", NEWC), ("Matched control", NEWC),
            ("SNI-CIDS as published", "Certified joint head")]


def load_extra():
    """Store rows of tiers Rt, Rs and heart (positive control and protocols); kept apart from the main frame."""
    d = pd.read_parquet(STORE)
    d = d[d.tier.isin(["Rt", "Rs", "heart"])].copy()
    d["S"] = d["S"].astype(str)
    return d


def capture_rows(u, **key):
    """Tier Rs summaries: per capture (t on the part means, df = parts - 1) and both captures (mean, range)."""
    per, over = st.capture_summary(u)
    out = []
    for x in per + ([over] if over else []):
        sel = u if x["capture"] == "both" else u[[st.part_capture(T) == x["capture"] for T in u["T"]]]
        out.append(dict(key, capture=x["capture"], mean=x["mean"], lo95=x.get("lo", np.nan), hi95=x.get("hi", np.nan),
                        range_lo=x.get("range_lo", np.nan), range_hi=x.get("range_hi", np.nan),
                        n_part_split_units=len(sel), n_units_positive=int((sel.v > 0).sum()),
                        n_units_negative=int((sel.v < 0).sum()), unit_min=x.get("unit_min", np.nan),
                        unit_max=x.get("unit_max", np.nan), interval=x.get("interval", "")))
    return out


def positive_control(dx, C):
    rs = dx[dx.tier == "Rs"]
    name = {d: C.name(d) for d in {a for a, _ in PC_PAIRS} | {o for _, o in PC_PAIRS}}
    rows = []
    for a, o in PC_PAIRS:
        for b in PC_BUDGETS:
            m = paired_cfg(rs, name[a], name[o], "auc", "Rs", b)
            if m.empty:
                continue
            u = to_units(m)
            rows += capture_rows(u, system=a, other=o, b=b, n_cfg=len(m))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 13. resemblance check and onboarding protocols
PROTO_TIERS = ["R", "Rnf", "H", "Rt", "Rs", "heart"]
HETERO = ["R", "Rnf", "H"]
PROTO_B = [10, 20, 50, 200]
TIER_B = {"heart": [10, 20, 50]}         # the clinical grid has no b = 200
TAU_SEL_B = [20, 50, 200]                # budgets of the split-0 criterion (fixed in round 3; b = 10 is evaluated only)
SEL_TIERS = ["R", "Rnf", "H", "Rt"]      # tiers whose split 0 fixes tau (Rs has no split 0; heart is a control)
TAU_GRID = [round(x, 2) for x in np.arange(0.60, 0.951, 0.05)]
FIXED = ["Newcomer-only head", "Certified joint head", "Sign-constrained joint head", "Matched control",
         "SNI-CIDS as published", "SNI-CIDS + local channels", "Local tree only"]
MCFB = "Matched control, newcomer fallback"
SNI = "SNI-CIDS as published"
GATED = ["P-switch", "P-switchN", "P-member"]
FIRE_COL = {"P-switch": "fires", "P-switchN": "firesN", "P-member": "firesM"}
TAU_COL = {"P-switch": "tau", "P-switchN": "tauN", "P-member": "tauM"}
LOCO_HEADS = ["Certified joint head", "Sign-constrained joint head", "Matched control", "SNI-CIDS as published",
              "SNI-CIDS + local channels"]
THREATS = os.path.join(ROOT, "results", "q5", "threats.csv")
THREAT_CONDITIONS = ["clean", "T1 inverted member", "T1s selective inversion", "T1c two colluding members"]
OPERATING_POINT = os.path.join(ROOT, "results", "operating_point", "rows.csv")
PA_COLS = ["tier", "split", "T", "member", "learner", "b", "n1", "auc"]


def tier_budgets(tier):
    return TIER_B.get(tier, PROTO_B)


def probe_aucs():
    """AUC of every member detector of every newcomer on the first b flows of the newcomer's probe (labels of the
    probe only; undefined when the prefix holds one class).  Scores from cache/<tier>/split<s>/scores.npz and probe
    labels from data/<tier>/split<s>/<corpus>.npz; for a (tier, split) whose cache or data are absent (the release
    package ships neither) the rows are taken from the shipped results/stats_extra/probe_member_auc.csv."""
    from scipy.stats import rankdata
    from scorers import CORPORA, DATA_DIR, peers
    shipped = os.path.join(OUT, "probe_member_auc.csv")
    old = (pd.read_csv(shipped, float_precision="round_trip")   # exact floats: same quantiles as from the cache
           if os.path.exists(shipped) and os.path.getsize(shipped) > 0 else pd.DataFrame(columns=PA_COLS))
    rows, frames = [], []
    for tier in PROTO_TIERS:
        for s in range(0, 5):
            sp = os.path.join(ROOT, "cache", tier, f"split{s}", "scores.npz")
            dd = os.path.join(ROOT, "data", DATA_DIR.get(tier, tier), f"split{s}")
            if not (os.path.exists(sp) and os.path.isdir(dd)):
                frames.append(old[(old.tier == tier) & (old.split == s)])
                continue
            sc = np.load(sp)
            for T in CORPORA[tier]:
                dp = os.path.join(dd, f"{T}.npz")
                if not os.path.exists(dp):
                    continue
                y = np.load(dp, allow_pickle=True)["y_probe"].astype(int)
                for Mb in peers(tier, T):
                    for learner in ("gbt", "mlp"):
                        key = f"{Mb}:{learner}|{T}|probe"
                        if key not in sc.files:
                            continue
                        z = sc[key].astype(np.float64)
                        for b in tier_budgets(tier):
                            yb, zb = y[:b], z[:b]
                            n1 = int(yb.sum())
                            if n1 == 0 or n1 == len(yb):
                                auc = np.nan
                            else:
                                r = rankdata(zb)
                                auc = float((r[yb == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yb) - n1)))
                            rows.append(dict(tier=tier, split=s, T=T, member=Mb, learner=learner, b=b, n1=n1, auc=auc))
    out = pd.concat([pd.DataFrame(rows, columns=PA_COLS)] + [f[PA_COLS] for f in frames if len(f)], ignore_index=True)
    out["tier"] = pd.Categorical(out["tier"], PROTO_TIERS, ordered=True)
    out = out.sort_values(["tier", "split", "T", "member", "learner", "b"]).reset_index(drop=True)
    out["tier"] = out["tier"].astype(str)
    return out


def member_auc(pa):
    """Probe AUC of a member = mean over its two detectors (tree ensemble, perceptron)."""
    g = pa.groupby(["tier", "split", "T", "b", "member"]).auc.mean()
    return {k: float(v) for k, v in g.items()}


def resemblance(pa, configs):
    """Per configuration and budget: mean probe AUC over the coalition's member detectors (two per member)."""
    pm = member_auc(pa)
    out = configs[["tier", "split", "T", "S", "k"]].drop_duplicates()
    rows = []
    for r in out.itertuples(index=False):
        mem = str(r.S).split("+")
        for b in tier_budgets(r.tier):
            vals = [pm.get((r.tier, r.split, r.T, b, M_), np.nan) for M_ in mem]
            rows.append(dict(tier=r.tier, split=r.split, T=r.T, S=r.S, k=r.k, b=b,
                             resemblance=float(np.mean(vals)) if np.all(np.isfinite(vals)) else np.nan))
    return pd.DataFrame(rows)


def resemblance_summary(res):
    rows = []
    for tier in PROTO_TIERS:
        for b in tier_budgets(tier):
            q = res[(res.tier == tier) & (res.b == b) & res.split.isin(SPL)]
            if q.empty:
                continue
            v = q.resemblance.dropna()
            rows.append(dict(tier=tier, b=b, n_cfg=len(q), n_defined=len(v), pct_defined=100.0 * len(v) / max(len(q), 1),
                             min=v.min(), q10=v.quantile(0.1), q25=v.quantile(0.25), median=v.median(),
                             q75=v.quantile(0.75), q90=v.quantile(0.9), max=v.max()))
    return pd.DataFrame(rows)


def wide_auc(frame, systems, metric="auc"):
    """Configuration-level table (tier, split, T, S, k, b, n1) with one column per system (display names)."""
    keys = ["tier", "split", "T", "S", "b"]
    base = None
    for disp, store_name in systems.items():
        q = frame[frame.system == store_name][keys + ["k", "n1", metric]].rename(columns={metric: disp})
        if base is None:
            base = q
        else:
            base = base.merge(q[keys + [disp]], on=keys, how="inner")
    base["one_class"] = (base.n1 == 0) | (base.n1 >= base.b)
    return base


def tier_mean(w, col):
    """Paper convention: mean of newcomer cluster means (Rs: mean of the two capture means)."""
    q = w.assign(d=w[col])
    if q.empty:
        return np.nan
    return float(st.cluster_means(to_units(q)).mean())


def member_gate(W, mauc, lookup, tau, attacked=None):
    """P-member(tau): SNI-CIDS as published on the sub-coalition of the members whose own probe AUC (mean of their two
    detectors on the first b probe flows) is at least tau; the newcomer-only head when no member passes or the probe
    holds one class.  `lookup` maps (tier, split, T, S', b) to the stored AUC of SNI-CIDS as published on
    sub-coalition S' (every subset of a newcomer's peers was run).  `attacked` maps a row index to members whose
    scores are negated on the newcomer's flows: their probe AUC becomes 1 - AUC.  Returns values, fire flags, the
    share of members passing and the passing sub-coalition (None where nothing passes)."""
    vals, fire, share, subs = [], [], [], []
    for i, r in enumerate(W.itertuples(index=False)):
        mem = str(r.S).split("+")
        bad = attacked.get(i, set()) if attacked else set()
        aucs = [mauc.get((r.tier, r.split, r.T, r.b, m), np.nan) for m in mem]
        aucs = [1.0 - a if m in bad else a for m, a in zip(mem, aucs)]
        ok = [m for m, a in zip(mem, aucs) if np.isfinite(a) and a >= tau] if not r.one_class else []
        sub = "+".join(ok) if ok else None
        v = lookup.get((r.tier, r.split, r.T, sub, r.b), np.nan) if sub else getattr(r, "NEWC_")
        vals.append(v)
        fire.append(bool(ok))
        share.append(len(ok) / len(mem))
        subs.append(sub)
    return np.asarray(vals, dtype=float), np.asarray(fire), np.asarray(share), subs


def gate_values(W, proto, tau, mauc=None, lookup=None):
    """Values and fire flags of a gated protocol at threshold tau."""
    if proto == "P-member":
        v, f, _, _ = member_gate(W.assign(NEWC_=W[NEWC]), mauc, lookup, tau)
        return v, f
    fire = (W.resemblance.notna() & (W.resemblance >= tau)).to_numpy()
    base = W[MCFB] if proto == "P-switch" else W[NEWC]
    return np.where(fire, W[SNI], base), fire


def contrast_rows(q, a, b_col, key):
    """Paired contrast a - b_col over configurations q in the paper convention (Rs: per capture and both)."""
    m = q.assign(d=q[a] - q[b_col])
    m = m[np.isfinite(m.d)]
    u = to_units(m)
    if u.empty:
        return []
    if key["tier"] == "Rs":
        return [dict(r, n_cfg=len(m)) for r in capture_rows(u, **key)]
    r = summarize(st.cluster_means(u).values)
    return [dict(key, capture="all", mean=r["mean"], lo95=r["lo95"], hi95=r["hi95"], n_clusters=r["n_clusters"],
                 p_two=r["p_two"], n_cfg=len(m), n_part_split_units=len(u), n_units_positive=int((u.v > 0).sum()),
                 n_units_negative=int((u.v < 0).sum()))]


def protocol(df, dx, C, res, pa):
    """All protocols on every configuration of tiers R, Rnf, H, Rt, Rs and heart at b = 10, 20, 50, 200."""
    systems = {d: C.name(d) for d in FIXED}
    frames = []
    for tier in PROTO_TIERS:
        src = df if tier in TIERS else dx
        q = src[(src.tier == tier) & src.b.isin(tier_budgets(tier))]
        if not q.empty:
            frames.append(wide_auc(q, systems))
    W = pd.concat(frames, ignore_index=True)
    W = W.merge(res[["tier", "split", "T", "S", "b", "resemblance"]], on=["tier", "split", "T", "S", "b"], how="left")
    W[MCFB] = np.where(W.one_class, W[NEWC], W["Matched control"])
    W["P-default"] = W[MCFB]
    mauc = member_auc(pa)
    lookup = dict(zip(zip(W.tier, W.split, W["T"], W.S, W.b), W[SNI]))
    # tau on split 0 of the selection tiers, criterion = mean over tiers and TAU_SEL_B of the tier mean AUC
    dev_tiers = [t for t in SEL_TIERS if ((W.tier == t) & (W.split == 0)).any()]
    dev = W.tier.isin(dev_tiers) & (W.split == 0) & W.b.isin(TAU_SEL_B)
    crits, taus = [], {}
    for proto in GATED:
        crit = []
        for tau in TAU_GRID:
            v, f = gate_values(W, proto, tau, mauc, lookup)
            X = W.assign(P=v, fire=f)[dev]
            vals = [tier_mean(X[(X.tier == t) & (X.b == b)], "P") for t in dev_tiers for b in TAU_SEL_B]
            crit.append(dict(protocol=proto, tau=tau, criterion=float(np.mean(vals)), fires_split0=int(X.fire.sum()),
                             n_split0=len(X), tiers=",".join(dev_tiers)))
        crit = pd.DataFrame(crit)
        best = crit.criterion.max()
        taus[proto] = float(crit[np.isclose(crit.criterion, best, rtol=0, atol=1e-12)].tau.min())
        crit["selected"] = np.isclose(crit.tau, taus[proto])
        crits.append(crit)
    crit = pd.concat(crits, ignore_index=True)
    for proto in GATED:
        v, f = gate_values(W, proto, taus[proto], mauc, lookup)
        W[proto], W[FIRE_COL[proto]], W[TAU_COL[proto]] = v, f, taus[proto]
    _, _, share, subs = member_gate(W.assign(NEWC_=W[NEWC]), mauc, lookup, taus["P-member"])
    W["member_share"], W["member_sub"] = share, subs
    R = W[W.split.isin(SPL)].copy()
    # firing rates
    rates = []
    for proto in GATED:
        fc = FIRE_COL[proto]
        for tier in PROTO_TIERS + ["R+Rnf+H"]:
            for b in PROTO_B:
                q = R[(R.tier.isin(HETERO) if tier == "R+Rnf+H" else (R.tier == tier)) & (R.b == b)]
                if q.empty:
                    continue
                two = ~q.one_class
                rates.append(dict(protocol=proto, tier=tier, b=b, n_cfg=len(q), n_two_class=int(two.sum()),
                                  n_fires=int(q[fc].sum()), pct_fires=100.0 * q[fc].mean(),
                                  pct_fires_two_class=100.0 * q[two][fc].mean() if two.any() else np.nan,
                                  pct_members_passing=(100.0 * q.member_share.mean() if proto == "P-member" else np.nan)))
    rates = pd.DataFrame(rates)
    # contrasts: each protocol minus every fixed system, per tier and budget
    others = FIXED + [MCFB]
    con, means = [], []
    for tier in PROTO_TIERS:
        for b in tier_budgets(tier):
            q = R[(R.tier == tier) & (R.b == b)]
            if q.empty:
                continue
            mean_of = {c: tier_mean(q, c) for c in others + ["P-default"] + GATED}
            best_fixed = max(others, key=lambda c: mean_of[c] if np.isfinite(mean_of[c]) else -np.inf)
            for c, v in mean_of.items():
                means.append(dict(tier=tier, b=b, system=c, mean=v, best_fixed=(c == best_fixed)))
            for proto in GATED + ["P-default"]:
                for c in others:
                    if proto == "P-default" and c == MCFB:
                        continue
                    con += contrast_rows(q, proto, c, dict(protocol=proto, tier=tier, b=b, other=c,
                                                          other_is_best_fixed=(c == best_fixed)))
    keep = ["tier", "split", "T", "S", "k", "b", "n1", "one_class", "resemblance"] + \
        [x for p in GATED for x in (FIRE_COL[p], TAU_COL[p])] + ["member_share", "member_sub"] + others + \
        ["P-default"] + GATED
    return dict(W=W[keep], crit=crit, rates=rates, con=pd.DataFrame(con), means=pd.DataFrame(means), taus=taus,
                mauc=mauc, lookup=lookup, Wfull=W)


def tau_curve(P):
    """P-switchN and P-member over the whole tau grid, every tier and budget (splits 1-4): contrast with the
    newcomer-only head and firing rate."""
    W = P["Wfull"]
    R = W[W.split.isin(SPL)]
    rows = []
    for proto in ("P-switchN", "P-member"):
        for tau in TAU_GRID:
            v, f = gate_values(R, proto, tau, P["mauc"], P["lookup"])
            X = R.assign(P=v, fire=f)
            for tier in PROTO_TIERS:
                for b in tier_budgets(tier):
                    q = X[(X.tier == tier) & (X.b == b)]
                    if q.empty:
                        continue
                    key = dict(protocol=proto, tau=tau, tier=tier, b=b, other=NEWC, pct_fires=100.0 * q.fire.mean(),
                               selected=bool(np.isclose(tau, P["taus"][proto])))
                    rows += contrast_rows(q, "P", NEWC, key)
    return pd.DataFrame(rows)


def loco(P):
    """Leave one capture out on tier Rs: the switch head (among the joint heads of the Rs grid) and tau of P-switchN
    are chosen on the parts of one capture (mean over b = 20, 50, 200 of the capture mean, splits 1-4; ties: smaller
    tau, then head order) and evaluated on the parts of the other capture."""
    W = P["Wfull"]
    rs = W[(W.tier == "Rs") & W.split.isin(SPL)].copy()
    rs["capture"] = [st.part_capture(T) for T in rs["T"]]
    heads, sel, evals = [], [], []
    for cap in ("UNSW", "TON"):
        q = rs[rs.capture == cap]
        for h in LOCO_HEADS:
            heads.append(dict(capture=cap, system=h,
                              mean_auc_20_50_200=float(np.mean([q[q.b == b][h].mean() for b in TAU_SEL_B])),
                              mean_auc_10_20_50_200=float(np.mean([q[q.b == b][h].mean() for b in PROTO_B]))))
    for train, test in (("UNSW", "TON"), ("TON", "UNSW")):
        q = rs[rs.capture == train]
        best = None
        for h in LOCO_HEADS:
            for tau in TAU_GRID:
                fire = (q.resemblance.notna() & (q.resemblance >= tau)).to_numpy()
                v = np.where(fire, q[h], q[NEWC])
                crit = float(np.mean([np.mean(v[(q.b == b).to_numpy()]) for b in TAU_SEL_B]))
                if best is None or crit > best[0] + 1e-12:
                    best = (crit, h, tau)
        crit, h, tau = best
        sel.append(dict(train=train, test=test, head=h, tau=tau, criterion=crit))
        t = rs[rs.capture == test].copy()
        fire = (t.resemblance.notna() & (t.resemblance >= tau)).to_numpy()
        t["P-loco"] = np.where(fire, t[h], t[NEWC])
        for b in PROTO_B:
            tb = t[t.b == b]
            mean_of = {c: tb[c].mean() for c in FIXED + [MCFB]}
            bf = max(mean_of, key=mean_of.get)
            for other in (NEWC, bf):
                m = tb.assign(d=tb["P-loco"] - tb[other])
                u = to_units(m)
                pmn = u.groupby("T").v.mean()
                r = st.t_interval(pmn.values)
                evals.append(dict(train=train, test=test, head=h, tau=tau, b=b, other=other,
                                  other_is_best_fixed=(other == bf), pct_fires=100.0 * fire[(t.b == b).to_numpy()].mean(),
                                  mean=r["mean"], lo95=r["lo"], hi95=r["hi"], n_parts=r["n"]))
    return pd.DataFrame(heads), pd.DataFrame(sel), pd.DataFrame(evals)


def protocol_threats(P):
    """P-member and P-switchN under the inversion threats of results/q5/threats.csv (full coalitions, b = 20, 50,
    200).  A negated member has probe AUC 1 - AUC on every detector.  P-member: the passing sub-coalition's stored
    clean SNI-CIDS-as-published AUC, exact because excluded members do not enter the head; when an attacked member
    passes the gate, the value is exact only if the passing set is the full coalition (then the threat run's
    SNI-CIDS-as-published AUC is used), otherwise it is missing and counted.  P-switchN: the threat run's
    SNI-CIDS-as-published AUC when the coalition resemblance (attacked members flipped) reaches tau, otherwise the
    newcomer-only head."""
    if not os.path.exists(THREATS):
        return pd.DataFrame(), pd.DataFrame()
    th = pd.read_csv(THREATS)
    th = th[th.condition.isin(THREAT_CONDITIONS) & th.split.isin(SPL) & th.budget.isin(PROTO_B)]
    th = th.rename(columns={"newcomer": "T", "coalition": "S", "budget": "b", "n1_probe": "n1"})
    piv = th[th.system.isin([NEWC, SNI])].pivot_table(index=["tier", "split", "T", "S", "b", "condition",
                                                             "malicious_member", "n1"], columns="system",
                                                      values="auc").reset_index()
    piv["one_class"] = (piv.n1 == 0) | (piv.n1 >= piv.b)
    mauc, lookup, taus = P["mauc"], P["lookup"], P["taus"]
    attacked = {i: (set(str(mm).split("+")) if c != "clean" else set())
                for i, (mm, c) in enumerate(zip(piv.malicious_member, piv.condition))}
    vals, fire, share, subs = member_gate(piv.assign(NEWC_=piv[NEWC]), mauc, lookup, taus["P-member"], attacked)
    exact = []
    for i, (sub, S) in enumerate(zip(subs, piv.S)):
        bad = attacked[i]
        if sub and bad & set(sub.split("+")):
            if sub == S:
                vals[i] = piv[SNI].iloc[i]
                exact.append("full coalition, threat run")
            else:
                vals[i] = np.nan
                exact.append("not available")
        else:
            exact.append("exact (attacked members excluded)" if bad else "clean")
    piv["P-member"], piv["firesM"], piv["member_share"], piv["member_sub"], piv["exactness"] = vals, fire, share, subs, exact
    res_ = []
    for i, r in enumerate(piv.itertuples(index=False)):
        mem = str(r.S).split("+")
        a = [mauc.get((r.tier, r.split, r.T, r.b, m), np.nan) for m in mem]
        a = [1.0 - x if m in attacked[i] else x for m, x in zip(mem, a)]
        res_.append(float(np.mean(a)) if (np.all(np.isfinite(a)) and not r.one_class) else np.nan)
    piv["resemblance"] = res_
    piv["firesN"] = piv.resemblance.notna() & (piv.resemblance >= taus["P-switchN"])
    piv["P-switchN"] = np.where(piv.firesN, piv[SNI], piv[NEWC])
    rows = []
    for tier in sorted(piv.tier.unique(), key=PROTO_TIERS.index):
        for cond in THREAT_CONDITIONS:
            for b in sorted(piv.b.unique()):
                q = piv[(piv.tier == tier) & (piv.condition == cond) & (piv.b == b)]
                if q.empty:
                    continue
                for proto in ("P-member", "P-switchN"):
                    fc = FIRE_COL[proto]
                    key = dict(protocol=proto, tier=tier, condition=cond, b=int(b), other=NEWC,
                               pct_fires=100.0 * q[fc].mean(), n_missing=int(q[proto].isna().sum()),
                               pct_members_passing=100.0 * q.member_share.mean() if proto == "P-member" else np.nan)
                    rows += contrast_rows(q, proto, NEWC, key)
    return piv, pd.DataFrame(rows)


SHORT = {"Newcomer-only head": "N", "Matched control": "MC", MCFB: "MC-f", "Local tree only": "L",
         "SNI-CIDS as published": "S", "SNI-CIDS + local channels": "SL", "Certified joint head": "C",
         "Sign-constrained joint head": "SC"}
TABLE_ROWS = [(t, "all") for t in ["R", "Rnf", "H", "Rt", "heart"]] + [("Rs", "TON"), ("Rs", "UNSW"), ("Rs", "both")]


def _iv(r):
    if r is None:
        return "--"
    if np.isfinite(r["lo95"]):
        return sfmt(r["mean"]) + r"\,{\tiny[" + sfmt(r["lo95"]) + ", " + sfmt(r["hi95"]) + "]}"
    return sfmt(r["mean"]) + r"\,{\tiny(" + sfmt(r["range_lo"]) + ", " + sfmt(r["range_hi"]) + ")}"


def _get(con, proto, tier, b, other=None, best=False, capture="all"):
    q = con[(con.protocol == proto) & (con.tier == tier) & (con.b == b) & (con.capture == capture)]
    q = q[q.other_is_best_fixed] if best else q[q.other == other]
    return q.iloc[0].to_dict() if len(q) else None


def _fires(rates, proto, tier, cap, b):
    rr = rates[(rates.protocol == proto) & (rates.tier == tier) & (rates.b == b)]
    return "" if (tier == "Rs" and cap != "both") else (fmt(rr.pct_fires.iloc[0], 0) if len(rr) else "--")


def _tier_label(tier):
    return "Heart" if tier == "heart" else tier


def protocol_table(P, rsum, opc=None):
    crit, rates, con, means, taus = P["crit"], P["rates"], P["con"], P["means"], P["taus"]
    tau, tauN = taus["P-switch"], taus["P-switchN"]
    op_mets = [m for m in OP_PROTOCOL if opc is not None and len(opc) and m in set(opc.metric)]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\renewcommand{\arraystretch}{0.88}",
             r"\caption{Onboarding protocols evaluated as systems (AUC). Resemblance: mean probe AUC of the "
             r"coalition's member detectors on the first $b$ probe flows (probe labels only; undefined when the probe "
             r"holds one class). P-default: matched control with the newcomer's own fallback (its Isolation "
             r"Forest) when the probe holds one class. P-switch: SNI-CIDS as published when the resemblance is at "
             rf"least $\tau={tau:.2f}$, otherwise P-default. P-switchN: SNI-CIDS as published when the resemblance is "
             rf"at least $\tau_N={tauN:.2f}$, otherwise the newcomer-only head (with its own fallback on one-class "
             r"probes). Each $\tau$ was chosen on split 0 of tiers " + esc(", ".join(crit.tiers.iloc[0].split(",")))
             + r" (grid 0.60--0.95, highest mean AUC over $b=20$, 50, 200, smallest $\tau$ among ties) and is "
             r"reported on splits 1--4; the firing head was fixed after the tier-Rs results had been seen (a "
             r"leave-one-capture-out check is reported with the threshold curve). Fires: percentage of configurations "
             r"in which the protocol uses SNI-CIDS as published. Best fixed (chosen after the fact; all contrasts in "
             r"results/stats\_extra/protocol\_contrasts.csv): N newcomer-only head, C certified, SC sign-constrained, "
             r"MC matched control, MC-f with newcomer fallback, S SNI-CIDS as published, SL with local channels, L "
             r"local tree. Tiers R, Rnf, H, "
             r"Rt and the clinical sites (Heart): mean of newcomer cluster means with the 95\% $t$ interval (3 "
             r"degrees of freedom). Tier Rs: per capture, mean of the four part means with the $t$ interval on "
             r"them, descriptive because parts of one capture are dependent; both: mean of the two capture means "
             r"with their range in parentheses."
             + (r" Bottom panel: P-switchN minus the newcomer-only head (N) at label-free thresholds, from "
                r"results/operating\_point/rows.csv (tiers Rt and Heart not run): TPR, precision and F1 at the 99th "
                r"percentile of each system's scores on U, and F1 at the prevalence-matched threshold (alert rate on U "
                r"equal to the probe's attack rate $(n_1+1)/(b+2)$)." if op_mets else "") + "}",
             r"\label{tab:protocol}", r"\begin{tabular}{llr c rcc rcc l}", r"\toprule",
             r"& & & P-default & \multicolumn{3}{c}{P-switch} & \multicolumn{3}{c}{P-switchN} & \\",
             r"\cmidrule(lr){4-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Tier & Capture & $b$ & $-$ N & Fires (\%) & $-$ N & $-$ best fixed & Fires (\%) & $-$ N & "
             r"$-$ best fixed & Best fixed \\", r"\midrule"]
    for i, (tier, cap) in enumerate(TABLE_ROWS):
        bs = tier_budgets(tier)
        for b in bs:
            bf = means[(means.tier == tier) & (means.b == b) & means.best_fixed]
            lines.append(f"{_tier_label(tier) if b == bs[0] else ''} & {cap if (b == bs[0] and cap != 'all') else ''} & "
                         f"{b} & {_iv(_get(con, 'P-default', tier, b, NEWC, capture=cap))} & "
                         f"{_fires(rates, 'P-switch', tier, cap, b)} & {_iv(_get(con, 'P-switch', tier, b, NEWC, capture=cap))} & "
                         f"{_iv(_get(con, 'P-switch', tier, b, best=True, capture=cap))} & "
                         f"{_fires(rates, 'P-switchN', tier, cap, b)} & {_iv(_get(con, 'P-switchN', tier, b, NEWC, capture=cap))} & "
                         f"{_iv(_get(con, 'P-switchN', tier, b, best=True, capture=cap))} & "
                         f"{SHORT.get(bf.system.iloc[0], esc(bf.system.iloc[0])) if len(bf) else '--'} \\\\")
        if i < len(TABLE_ROWS) - 1 and not (tier == "Rs" and TABLE_ROWS[i + 1][0] == "Rs"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if op_mets:
        lines += [r"\vspace{4pt}", "", rf"\begin{{tabular}}{{llr{'c' * len(op_mets)}}}", r"\toprule",
                  r"Tier & Capture & $b$ & " + " & ".join(rf"P-switchN $-$ N, {OP_SHORT[m]}" for m in op_mets) + r" \\",
                  r"\midrule"]
        for tier, cap in [(t, c) for t, c in TABLE_ROWS if t in set(opc.tier)]:
            for b in PROTO_B:
                cells = []
                for met in op_mets:
                    q = opc[(opc.metric == met) & (opc.protocol == "P-switchN") & (opc.tier == tier) & (opc.b == b)
                            & (opc.capture == cap) & (opc.other == NEWC)]
                    cells.append(_iv(q.iloc[0].to_dict()) if len(q) else "--")
                lines.append(f"{_tier_label(tier) if b == PROTO_B[0] else ''} & "
                             f"{cap if (b == PROTO_B[0] and cap != 'all') else ''} & {b} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    lines += [r"\end{table*}"]
    write_table("tab_protocol", lines)
    resemblance_table(rsum)


def resemblance_table(rsum):
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Distribution of the resemblance statistic (mean probe AUC of the coalition's member detectors "
             r"on the first $b$ probe flows, from the probe labels only) over configurations of splits 1--4. Defined: "
             r"percentage of configurations whose probe holds both classes. Heart: the four clinical sites.}",
             r"\label{tab:resemblance}", r"\begin{tabular}{lr r ccccccc}", r"\toprule",
             r"Tier & $b$ & Defined (\%) & Min & 10\% & 25\% & Median & 75\% & 90\% & Max \\", r"\midrule"]
    for tier in PROTO_TIERS:
        qq = rsum[rsum.tier == tier]
        for j, q in enumerate(qq.itertuples(index=False)):
            lines.append(f"{_tier_label(tier) if j == 0 else ''} & {q.b} & {fmt(q.pct_defined, 0)} & {fmt(q.min, 2)} & "
                         f"{fmt(q.q10, 2)} & {fmt(q.q25, 2)} & {fmt(q.median, 2)} & {fmt(q.q75, 2)} & "
                         f"{fmt(q.q90, 2)} & {fmt(q.max, 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table("tab_resemblance", lines)


def protocol_tau_table(curve, heads, sel, ev, taus):
    """Extended analysis: P-switchN and P-member over the tau grid and the leave-one-capture-out check on tier Rs."""
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\caption{The gates over the threshold grid. First panel P-switchN, second panel P-member: AUC of the "
             r"gate minus the newcomer-only head and, in parentheses, the percentage of configurations in which it "
             r"borrows through SNI-CIDS as published, for every $\tau$ (the value chosen on split 0, "
             rf"$\tau_N={taus['P-switchN']:.2f}$ and $\tau_M={taus['P-member']:.2f}$, in bold), splits 1--4; tiers "
             r"R, Rnf, H, Rt and the clinical sites (Heart): mean of newcomer cluster means; tier Rs: mean of the two "
             r"capture means. Intervals and the per-capture values of tier Rs are in "
             r"results/stats\_extra/protocol\_tau\_curve.csv. Third panel: "
             r"leave-one-capture-out check of P-switchN on tier Rs. The switch head (among the joint heads of the Rs "
             r"grid) and $\tau$ are chosen on the parts of one capture (highest mean AUC of P-switchN over $b=20$, 50, "
             r"200, smallest $\tau$ among ties) and the protocol is evaluated on the parts of the other capture: AUC "
             r"minus the newcomer-only head and minus the best fixed system of the held-out capture (chosen after "
             r"the fact), with the $t$ interval on the four part means (descriptive). The last panel gives the mean "
             r"AUC of each joint head over $b=20$, 50, 200 per capture.}",
             r"\label{tab:protocol_tau}"]
    for pi, proto in enumerate(("P-switchN", "P-member")):
        c = curve[curve.protocol == proto]
        if pi:
            lines += [r"\vspace{4pt}", ""]
        lines += [rf"\begin{{tabular}}{{llr{'c' * len(TAU_GRID)}}}", r"\toprule",
                  rf"{proto} & & $b$ & " + " & ".join(rf"$\tau={t:.2f}$" for t in TAU_GRID) + r" \\", r"\midrule"]
        for ti, (tier, cap) in enumerate([(t, "all") for t in ["R", "Rnf", "H", "Rt", "heart"]] + [("Rs", "both")]):
            bs = tier_budgets(tier)
            for b in bs:
                cells = []
                for tau in TAU_GRID:
                    q = c[(c.tier == tier) & (c.b == b) & np.isclose(c.tau, tau) & (c.capture == cap)]
                    if q.empty:
                        cells.append("--")
                        continue
                    r = q.iloc[0]
                    tt = sfmt(r["mean"])
                    if np.isclose(tau, taus[proto]):
                        tt = r"\textbf{" + tt + "}"
                    cells.append(tt + r"\,{\tiny(" + fmt(r.pct_fires, 0) + ")}")
                lines.append(f"{_tier_label(tier) if b == bs[0] else ''} & & {b} & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule" if ti < 5 else r"\bottomrule")
        lines.append(r"\end{tabular}")
    lines += [r"\vspace{4pt}", "", r"\begin{tabular}{llll r r cc}", r"\toprule",
              r"Chosen on & Evaluated on & Head & $\tau$ & $b$ & Fires (\%) & $-$ newcomer-only & $-$ best fixed \\",
              r"\midrule"]
    for k, s in enumerate(sel.itertuples(index=False)):
        e = ev[(ev.train == s.train)]
        for j, b in enumerate(PROTO_B):
            a = e[(e.b == b) & (e.other == NEWC)].iloc[0]
            bb = e[(e.b == b) & e.other_is_best_fixed].iloc[0]
            cn = CAPTURE_NAME.get(s.train, s.train)
            ct = CAPTURE_NAME.get(s.test, s.test)
            lines.append(f"{cn if j == 0 else ''} & {ct if j == 0 else ''} & {esc(s.head) if j == 0 else ''} & "
                         f"{fmt(s.tau, 2) if j == 0 else ''} & {b} & {fmt(a.pct_fires, 0)} & "
                         + sfmt(a["mean"]) + r"\,{\tiny[" + sfmt(a.lo95) + ", " + sfmt(a.hi95) + "]} & "
                         + sfmt(bb["mean"]) + r"\,{\tiny[" + sfmt(bb.lo95) + ", " + sfmt(bb.hi95) + "]} \\\\")
        if k == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\vspace{4pt}", "", r"\begin{tabular}{lcc}", r"\toprule",
              r"Joint head & UNSW-NB15 parts & ToN-IoT parts \\", r"\midrule"]
    for h in LOCO_HEADS:
        u = heads[(heads.system == h) & (heads.capture == "UNSW")].mean_auc_20_50_200.iloc[0]
        t = heads[(heads.system == h) & (heads.capture == "TON")].mean_auc_20_50_200.iloc[0]
        lines.append(f"{esc(h)} & {fmt(u, 5)} & {fmt(t, 5)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_table("tab_protocol_tau", lines)


def protocol_member_table(P, thr_con, opc=None):
    rates, con, taus = P["rates"], P["con"], P["taus"]
    op_mets = [m for m in OP_PROTOCOL if opc is not None and len(opc) and m in set(opc.metric)]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\caption{Per-member gate. P-member($\tau$) borrows through SNI-CIDS as published using only the members "
             r"whose own probe AUC (mean of their two detectors on the first $b$ probe flows) is at least $\tau$, by "
             r"taking the stored result of that sub-coalition (every subset of a newcomer's peers was run); when no "
             r"member passes, or the probe holds one class, it returns the newcomer-only head. "
             rf"$\tau_M={taus['P-member']:.2f}$ was chosen on split 0 by the rule of P-switchN "
             rf"($\tau_N={taus['P-switchN']:.2f}$). Splits 1--4; fires: percentage of configurations with at least "
             r"one passing member; members: percentage of members passing; N: newcomer-only head; best fixed as in "
             r"the protocol table. Tiers R, Rnf, H, Rt and the clinical sites (Heart): mean of newcomer cluster means "
             r"with the 95\% $t$ interval (3 degrees of freedom); tier Rs: per capture, $t$ on the four part means "
             r"(descriptive), both: mean of the two capture means with their range."
             + (r" Bottom panel: P-member minus the newcomer-only head (N) at label-free thresholds, from "
                r"results/operating\_point/rows.csv (tiers Rt and Heart not run): TPR, precision and F1 at the 99th "
                r"percentile of each system's scores on U, and F1 at the prevalence-matched threshold (alert rate on U "
                r"equal to the probe's attack rate $(n_1+1)/(b+2)$)." if op_mets else "") + "}",
             r"\label{tab:protocol_member}", r"\begin{tabular}{llr rr cc r c}", r"\toprule",
             r"& & & \multicolumn{4}{c}{P-member} & \multicolumn{2}{c}{P-switchN} \\",
             r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}",
             r"Tier & Capture & $b$ & Fires (\%) & Members (\%) & $-$ N & $-$ best fixed & Fires (\%) & $-$ N \\",
             r"\midrule"]
    for i, (tier, cap) in enumerate(TABLE_ROWS):
        bs = tier_budgets(tier)
        for b in bs:
            rr = rates[(rates.protocol == "P-member") & (rates.tier == tier) & (rates.b == b)]
            mem = "" if (tier == "Rs" and cap != "both") else (fmt(rr.pct_members_passing.iloc[0], 0) if len(rr) else "--")
            lines.append(f"{_tier_label(tier) if b == bs[0] else ''} & {cap if (b == bs[0] and cap != 'all') else ''} & "
                         f"{b} & {_fires(rates, 'P-member', tier, cap, b)} & {mem} & "
                         f"{_iv(_get(con, 'P-member', tier, b, NEWC, capture=cap))} & "
                         f"{_iv(_get(con, 'P-member', tier, b, best=True, capture=cap))} & "
                         f"{_fires(rates, 'P-switchN', tier, cap, b)} & {_iv(_get(con, 'P-switchN', tier, b, NEWC, capture=cap))} \\\\")
        if i < len(TABLE_ROWS) - 1 and not (tier == "Rs" and TABLE_ROWS[i + 1][0] == "Rs"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if op_mets:
        lines += [r"\vspace{4pt}", "", rf"\begin{{tabular}}{{llr{'c' * len(op_mets)}}}", r"\toprule",
                  r"Tier & Capture & $b$ & " + " & ".join(rf"P-member $-$ N, {OP_SHORT[m]}" for m in op_mets) + r" \\",
                  r"\midrule"]
        for tier, cap in [(t, c) for t, c in TABLE_ROWS if t in set(opc.tier)]:
            for b in PROTO_B:
                cells = []
                for met in op_mets:
                    q = opc[(opc.metric == met) & (opc.protocol == "P-member") & (opc.tier == tier) & (opc.b == b)
                            & (opc.capture == cap) & (opc.other == NEWC)]
                    cells.append(_iv(q.iloc[0].to_dict()) if len(q) else "--")
                lines.append(f"{_tier_label(tier) if b == PROTO_B[0] else ''} & "
                             f"{cap if (b == PROTO_B[0] and cap != 'all') else ''} & {b} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    lines += [r"\end{table*}"]
    write_table("tab_protocol_member", lines)
    if thr_con is not None and len(thr_con):
        cw = {"clean": "clean", "T1 inverted member": "T1", "T1s selective inversion": "T1s",
              "T1c two colluding members": "T1c"}
        lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
                 r"\caption{Per-member gate and P-switchN under the inversion threats of results/q5/threats.csv (full "
                 r"coalitions): T1 negates one member's detectors everywhere, T1s only on the newcomer's flows, T1c "
                 r"negates two members on the newcomer's flows. A negated member's probe AUC is one minus its clean "
                 r"probe AUC, so the per-member gate excludes it, and P-member returns the stored clean result of "
                 r"SNI-CIDS as published on the passing honest sub-coalition; this is exact because excluded members "
                 r"do not enter the head (a configuration in which an attacked member passes the gate on a proper "
                 r"sub-coalition has no exact value and is left out). P-switchN uses the threat run of SNI-CIDS as "
                 r"published when the coalition-level resemblance, with attacked members flipped, still reaches "
                 r"$\tau_N$, otherwise the newcomer-only head (N). Tiers R and H: mean of newcomer cluster means with "
                 r"the 95\% $t$ interval; tier Rs: per capture, $t$ on the four part means (descriptive), both: mean "
                 r"of the two capture means with their range. Fires counts every configuration; in tier R under T1c "
                 r"the one configuration in which P-member fires at 20 and 50 labels is a left-out one, so its "
                 r"difference over the kept configurations is 0.000.}", r"\label{tab:protocol_threats}",
                 r"\begin{tabular}{lll r rc rc}", r"\toprule",
                  r"& & & & \multicolumn{2}{c}{P-member} & \multicolumn{2}{c}{P-switchN} \\",
                  r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
                  r"Tier & Capture & Threat & $b$ & Fires (\%) & $-$ N & Fires (\%) & $-$ N \\", r"\midrule"]
        trows = [(t, "all") for t in ["R", "H"] if t in set(thr_con.tier)] + \
                [("Rs", c) for c in ("TON", "UNSW", "both") if "Rs" in set(thr_con.tier)]
        for i, (tier, cap) in enumerate(trows):
            for cond in THREAT_CONDITIONS:
                bs = sorted(thr_con[(thr_con.tier == tier) & (thr_con.condition == cond)].b.unique())
                for b in bs:
                    cells = []
                    for proto in ("P-member", "P-switchN"):
                        q = thr_con[(thr_con.protocol == proto) & (thr_con.tier == tier) & (thr_con.condition == cond)
                                    & (thr_con.b == b) & (thr_con.capture == cap)]
                        if q.empty:
                            cells += ["--", "--"]
                            continue
                        r = q.iloc[0].to_dict()
                        cells += [fmt(r["pct_fires"], 0) if cap in ("all", "both") else "", _iv(r)]
                    lines.append(f"{_tier_label(tier) if (cond == 'clean' and b == bs[0]) else ''} & "
                                 f"{cap if (cap != 'all' and cond == 'clean' and b == bs[0]) else ''} & "
                                 f"{cw[cond] if b == bs[0] else ''} & {b} & " + " & ".join(cells) + r" \\")
            if i < len(trows) - 1:
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
        write_table("tab_protocol_threats", lines)


# --------------------------------------------------------------------------- 14. operating point (results/operating_point/rows.csv)
C_NEWC_STORE = "Newcomer-only head"
# operating-point columns analysed (in this order when present)
OP_METRICS = ["tpr_q99", "precision_q99", "f1_q99", "tpr_prev", "precision_prev", "f1_prev", "tpr_q999",
              "precision_q999", "f1_q999", "f1_at_05"]
OP_Q99 = ["tpr_q99", "precision_q99", "f1_q99"]
OP_PREV = ["tpr_prev", "precision_prev", "f1_prev"]
OP_PROTOCOL = ["tpr_q99", "precision_q99", "f1_q99", "f1_prev"]
OP_SHORT = {"tpr_q99": "TPR q99", "precision_q99": "precision q99", "f1_q99": "F1 q99", "f1_prev": "F1 prevalence",
            "tpr_prev": "TPR prevalence", "precision_prev": "precision prevalence"}
OP_TABLE_SYSTEMS = ["Certified joint head", "Matched control", MCFB, "SNI-CIDS as published",
                    "SNI-CIDS + local channels"]


def load_operating_point(df, dx):
    """results/operating_point/rows.csv (if present): one row per configuration and system with operating-point
    metrics (TPR, precision, F1 at thresholds fixed from U or from the probe).  Returns (frame in store layout with
    n1 and display system names, metric columns) or (None, [])."""
    if not os.path.exists(OPERATING_POINT) or os.path.getsize(OPERATING_POINT) == 0:
        return None, []
    try:
        op = pd.read_csv(OPERATING_POINT)
    except Exception as e:  # pragma: no cover
        print(f"skip {OPERATING_POINT}: {type(e).__name__}")
        return None, []
    ren = {"newcomer": "T", "coalition": "S", "budget": "b", "n1_probe": "n1"}
    op = op.rename(columns={k: v for k, v in ren.items() if k in op.columns and v not in op.columns})
    need = {"tier", "split", "T", "S", "system", "b"}
    if not need <= set(op.columns):
        print(f"{OPERATING_POINT}: missing key columns {sorted(need - set(op.columns))}; skipped")
        return None, []
    keys = {"tier", "split", "T", "S", "system", "store_system", "b", "k", "n1", "seconds", "hash", "key_hash",
            "reported", "eval_rows", "eval_flows"}
    pat = re.compile(r"^(tpr|recall|prec|f1)", re.I)
    found = [c for c in op.columns if c not in keys and pat.search(c) and pd.api.types.is_numeric_dtype(op[c])]
    mets = [c for c in OP_METRICS if c in found] or found
    alias = {n: disp for disp, names in es.ALIASES.items() for n in names}
    op["system"] = [alias.get(s, s) for s in op["system"].astype(str)]
    op = op[op.tier.isin(PROTO_TIERS)].copy()
    op["S"] = op["S"].astype(str)
    op["split"] = op["split"].astype(int)
    op["b"] = op["b"].astype(int)
    if "n1" not in op.columns:
        both = pd.concat([df, dx], ignore_index=True)
        n1 = both[both.system == C_NEWC_STORE][["tier", "split", "T", "b", "n1"]].drop_duplicates()
        op = op.merge(n1, on=["tier", "split", "T", "b"], how="left")
    if "k" not in op.columns:
        op["k"] = [len(str(s).split("+")) for s in op["S"]]
    return op, mets


def _fallback_name(systems, base):
    """The newcomer-fallback variant of a joint head in the operating-point file, if any."""
    for s in systems:
        sl = s.lower()
        if base.lower() in sl and "fallback" in sl:
            return s
    return None


def operating_point(op, mets, P):
    """Contrasts of every system minus the newcomer-only head on the operating-point metrics (paper convention,
    tier Rs by capture), and the protocols on the same metrics with the gate decisions of the AUC analysis
    (P-member uses the metric of the passing sub-coalition in the same file)."""
    Wp = P["W"]
    systems = sorted(op.system.unique())
    rows, prow = [], []
    mc_fb = _fallback_name(systems, "Matched control")
    for met in mets:
        for tier in sorted(op.tier.unique(), key=lambda t: PROTO_TIERS.index(t) if t in PROTO_TIERS else 99):
            for b in sorted(op[op.tier == tier].b.unique()):
                base = op[(op.tier == tier) & (op.b == b) & op.split.isin(SPL)]
                ref = base[base.system == NEWC][KEYCFG + [met]]
                if ref.empty:
                    continue
                for s in systems:
                    if s == NEWC:
                        continue
                    A = base[base.system == s][KEYCFG + [met, "n1"]]
                    m = A.merge(ref, on=KEYCFG, suffixes=("_a", "_b"))
                    m = m[np.isfinite(m[f"{met}_a"]) & np.isfinite(m[f"{met}_b"])].assign(d=lambda x: x[f"{met}_a"] - x[f"{met}_b"])
                    if m.empty:
                        continue
                    rows += contrast_rows(m.assign(x=m.d, z=0.0), "x", "z", dict(metric=met, tier=tier, b=int(b),
                                                                                 system=s, other=NEWC))
        need = [NEWC, "Matched control", SNI] + ([mc_fb] if mc_fb else [])
        if not all(s in systems for s in need):
            continue
        piv = op[op.system.isin(need) & op.split.isin(SPL)].pivot_table(index=KEYCFG + ["b"], columns="system",
                                                                          values=met).reset_index()
        sub_val = {(r.tier, r.split, r.T, r.S, r.b): v for r, v in
                   zip(piv[KEYCFG + ["b"]].itertuples(index=False), piv[SNI])}
        piv = piv.merge(Wp[["tier", "split", "T", "S", "b", "one_class", "fires", "firesN", "firesM", "member_sub"]],
                        on=["tier", "split", "T", "S", "b"])
        piv["P-default"] = piv[mc_fb] if mc_fb else np.where(piv.one_class, piv[NEWC], piv["Matched control"])
        piv["P-switch"] = np.where(piv.fires, piv[SNI], piv["P-default"])
        piv["P-switchN"] = np.where(piv.firesN, piv[SNI], piv[NEWC])
        piv["P-member"] = [sub_val.get((t, sp, T, sub, b), np.nan) if f else n for t, sp, T, sub, b, f, n in
                           zip(piv.tier, piv.split, piv["T"], piv.member_sub, piv.b, piv.firesM, piv[NEWC])]
        for tier in PROTO_TIERS:
            for b in PROTO_B:
                q = piv[(piv.tier == tier) & (piv.b == b)]
                if q.empty:
                    continue
                for proto in ("P-default",) + tuple(GATED):
                    prow += contrast_rows(q, proto, NEWC, dict(metric=met, protocol=proto, tier=tier, b=b, other=NEWC))
    return pd.DataFrame(rows), pd.DataFrame(prow)


def tpr_ceiling(op):
    """At the 99th percentile of U every system alerts on about 1% of the flows, so its TPR cannot exceed 0.01/pi with
    pi the newcomer's evaluation attack rate (mean over splits 1-4)."""
    if op is None or "eval_attack_rate" not in op.columns:
        return pd.DataFrame()
    q = op[op.split.isin(SPL)].groupby(["tier", "T"]).eval_attack_rate.mean().reset_index()
    q["tpr_ceiling_q99"] = np.minimum(1.0, 0.01 / q.eval_attack_rate)
    q["tpr_ceiling_q999"] = np.minimum(1.0, 0.001 / q.eval_attack_rate)
    return q


def operating_table(opc_sys, mets, ceil, stem, metrics, rule):
    """Selected systems minus the newcomer-only head on the operating-point metrics of one threshold rule."""
    tiers = [t for t in PROTO_TIERS if t in set(opc_sys.tier)]
    note = ""
    if ceil is not None and len(ceil) and rule == "q99":
        parts = []
        for tier in tiers:
            q = ceil[ceil.tier == tier]
            if tier == "Rs":
                q = q.assign(cap=[st.part_capture(T) for T in q["T"]]).groupby("cap").tpr_ceiling_q99.mean()
                parts.append("Rs " + ", ".join(f"{CAPTURE_NAME.get(c, c)} parts {fmt(v, 3)}" for c, v in q.items()))
            else:
                parts.append(f"{tier} " + ", ".join(f"{CAPTURE_NAME.get(r.T, r.T)} {fmt(r.tpr_ceiling_q99, 3)}"
                                                   for r in q.itertuples(index=False)))
        note = (r" At this threshold every system alerts on about 1\% of the flows, so the TPR cannot exceed "
                r"$0.01/\pi$, $\pi$ the newcomer's evaluation attack rate: " + "; ".join(parts) + ".")
    what = (r"when every system alerts above the 99th percentile of its own scores on the newcomer's unlabeled flows "
            r"U, a threshold set without labels." if rule == "q99" else
            r"when every system alerts on the share of U equal to the attack rate estimated from the probe, "
            r"$\hat\pi=(n_1+1)/(b+2)$ (threshold at the $1-\hat\pi$ quantile of its scores on U).")
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Operating point: true-positive rate (TPR), precision and F1 of each system minus those of the "
             r"newcomer-only head " + what + r" The newcomer-fallback head returns the newcomer's Isolation Forest "
             r"when the probe holds one class. Tiers R, Rnf, H: mean of newcomer cluster means with the 95\% $t$ "
             r"interval (3 degrees of freedom); tier Rs: mean of the two capture means with their range in "
             r"parentheses. Every system of results/operating\_point/rows.csv is in "
             r"results/stats\_extra/operating\_point\_contrasts.csv." + note + "}",
             rf"\label{{tab:{stem.replace('tab_', '')}}}",
             rf"\begin{{tabular}}{{lll{'c' * len(PROTO_B)}}}", r"\toprule",
             r"Metric & Tier & System & " + " & ".join(f"$b={b}$" for b in PROTO_B) + r" \\", r"\midrule"]
    word = {"tpr": "TPR", "precision": "Precision", "f1": "F1"}
    for met in [m for m in metrics if m in mets]:
        for tier in tiers:
            cap = "both" if tier == "Rs" else "all"
            q = opc_sys[(opc_sys.metric == met) & (opc_sys.tier == tier) & (opc_sys.capture == cap)]
            shown = [s for s in OP_TABLE_SYSTEMS if s in set(q.system)]
            for k, s in enumerate(shown):
                cells = []
                for b in PROTO_B:
                    r = q[(q.system == s) & (q.b == b)]
                    cells.append(_iv(r.iloc[0].to_dict()) if len(r) else "--")
                lines.append(f"{word[met.split('_')[0]] if (k == 0 and tier == tiers[0]) else ''} & "
                             f"{tier if k == 0 else ''} & {esc(s)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    write_table(stem, lines)


# --------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    df, C = load()
    cal = coverage_multipliers()

    # 1. fallback sensitivity
    oc, summ = one_class_tables(df, C)
    save(oc, "one_class.csv")
    save(summ, "one_class_summary.csv")
    con, prim, units, bp = fallback(df, C)
    # the as-specified version must reproduce results/stats (exp_stats.py) exactly
    ref = pd.read_csv(os.path.join(ROOT, "results", "stats", "primary.csv"))
    chk = prim[prim.version == "spec"].merge(ref[["label", "mean", "hi95", "p_holm"]], on="label", suffixes=("", "_ref"))
    for c in ("mean", "hi95", "p_holm"):
        if not np.allclose(chk[c], chk[c + "_ref"], atol=1e-12, rtol=0):
            print(f"WARNING as-specified {c} differs from results/stats/primary.csv (store changed since exp_stats.py?)")
    save(con, "fallback_contrasts.csv")
    save(prim, "fallback_primary.csv")
    save(units, "fallback_units.csv")
    save(newcomer_means(df, C), "newcomer_means.csv")
    fallback_table(prim, con, summ)

    # 2-3. sensitivity of the tests and calibrated bounds
    md = mde(prim, cal)
    save(md, "mde.csv")
    mde_table(md, cal)

    # 4. secondary family
    sec, ssum = secondary(con, cal)
    save(sec, "secondary.csv")
    save(ssum, "secondary_summary.csv")
    secondary_table(sec)

    # 5. post hoc published method
    pub = published(con, df, C, bp)
    save(pub, "published.csv")
    published_table(pub, bp)

    # 6. F1 and the operating-point metrics of results/primary_metrics/rows.csv (when present)
    spec, _ = primary_spec(C)
    f1c, f1m = f1_analyses(df, C, spec)
    save(f1c, "f1_contrasts.csv")
    save(f1m, "f1_means.csv")
    pm, mets = load_primary_metrics(df)
    pmc = None
    if pm is not None and mets:
        rows = []
        for met in mets:
            rows += metric_contrasts(pm, C, met, spec)
        pmc = pd.DataFrame(rows)
        save(pmc, "primary_metrics_contrasts.csv")
        print(f"primary metrics: {mets} from {os.path.relpath(PRIMARY_METRICS, ROOT)}")
    else:
        print("results/primary_metrics/rows.csv absent: operating-point contrasts skipped (rerun when it exists)")
    f1_table(f1c, f1m, pmc, bp)

    # 7. label-cost planning
    na, nas = normal_approx()
    save(na, "normal_approx.csv")
    save(nas, "normal_approx_summary.csv")

    # 8. calibration at the variance components estimated for each primary comparison
    ccomp, cb, grid = calibration(df, C, prim, cal)
    save(ccomp, "calibration_components.csv")
    save(cb, "calibration_bounds.csv")
    save(grid, "calibration_grid.csv")
    calibration_table(cb, grid, cal)

    # 9. cells in which a joint head leads once fallbacks are equalized
    ld, lsum = leads(sec)
    save(ld, "leads.csv")
    save(lsum, "leads_summary.csv")
    leads_table(ld)

    # 10. coalition size
    cs = coalition_size(df, C)
    save(cs, "coalition_size.csv")
    coalition_size_table(cs, bp)

    # 11. sign correction without the newcomer's channels
    save(sign_correction(df, C), "sign_correction.csv")

    # 12. positive control by capture
    dx = load_extra()
    save(positive_control(dx, C), "positive_control.csv")

    # 13. resemblance statistic and onboarding protocol
    pa = probe_aucs()
    save(pa, "probe_member_auc.csv")
    configs = pd.concat([df[df.b.isin(PROTO_B)], dx[dx.b.isin(PROTO_B)]], ignore_index=True)
    res = resemblance(pa, configs)
    save(res, "resemblance.csv")
    rsum = resemblance_summary(res)
    save(rsum, "resemblance_summary.csv")
    P = protocol(df, dx, C, res, pa)
    save(P["W"], "protocol_rows.csv")
    save(P["crit"], "protocol_tau.csv")
    save(P["rates"], "protocol_rates.csv")
    save(P["con"], "protocol_contrasts.csv")
    save(P["means"], "protocol_means.csv")
    curve = tau_curve(P)
    save(curve, "protocol_tau_curve.csv")
    heads, sel, ev = loco(P)
    save(heads, "protocol_loco_heads.csv")
    save(sel, "protocol_loco_selection.csv")
    save(ev, "protocol_loco.csv")
    thr_rows, thr_con = protocol_threats(P)
    if len(thr_con):
        save(thr_rows, "protocol_threat_rows.csv")
        save(thr_con, "protocol_threats.csv")
    protocol_tau_table(curve, heads, sel, ev, P["taus"])

    # 14. operating point (results/operating_point/rows.csv, when present)
    op, opm = load_operating_point(df, dx)
    opp = None
    if op is not None and opm:
        opc_sys, opp = operating_point(op, opm, P)
        ceil = tpr_ceiling(op)
        save(opc_sys, "operating_point_contrasts.csv")
        save(opp, "operating_point_protocol.csv")
        if len(ceil):
            save(ceil, "operating_point_tpr_ceiling.csv")
        operating_table(opc_sys, opm, ceil, "tab_operating", OP_Q99, "q99")
        operating_table(opc_sys, opm, ceil, "tab_operating_prev", OP_PREV, "prev")
        print(f"operating point: {opm} from {os.path.relpath(OPERATING_POINT, ROOT)}")
    else:
        print("results/operating_point/rows.csv absent: operating-point contrasts skipped (rerun when it exists)")
    protocol_table(P, rsum, opp)
    protocol_member_table(P, thr_con, opp)

    # console summary
    pd.set_option("display.width", 200)
    v = prim.pivot(index="label", columns="version", values="mean")[VERSIONS]
    print("P1-P6 AUC difference by fallback version\n", v.round(3).to_string())
    print("m_max (crossed) =", round(cal["m95"], 3))
    print(md[md.version == "spec"][["label", "se", "mde_holm", "mde_alpha", "power80_holm", "power80_alpha",
                                     "calibrated_hi95"]].round(3).to_string(index=False))
    print(ssum[ssum.statistic.isin(["n_cells", "n_holm_sig", "n_holm_sig_joint_higher", "n_holm_sig_newcomer_higher",
                                     "holm_sig_cells", "n_equivalent_tost", "n_equivalent_calibrated"])].to_string(index=False))
    print(nas[(nas.tier == "all") & (nas.statistic.isin(["median_ratio", "q25_ratio", "q75_ratio"]))]
          .pivot_table(index=["rate", "predictor"], columns="statistic", values="value").round(3).to_string())


if __name__ == "__main__":
    main()
