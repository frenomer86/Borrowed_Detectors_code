"""Derived summaries for numbers that need more than one cell or a plain aggregation of a results file.

Reads the results files of Q1-Q5 and of the tuning step and writes tidy CSVs under results/derived/, one file
per topic.  Every file has filter columns, a `statistic` column and a `value` column (descriptive columns may
follow); experiments/make_numbers.py turns them into macros with file_macro, so every macro still records the
file, the filter and the aggregation, and experiments/check_consistency.py recomputes it.  Run before
make_numbers.py.  The meaning of every file and statistic is documented in results/derived/README.md.

Conventions: reporting splits 1-4 only (split 0 is the tuning split and is dropped wherever a source file still
holds it); the tuning summary is the one exception, since it describes the split-0 selection itself.  A sign
cost (b95) is right-censored when it is missing or equal to the probe pool (the share of correct orientations
did not stay at or above 0.95 before the full pool); censored detectors count as needing more labels than the
pool, so medians and quartiles are order statistics over all detectors and are reported as missing when they
would fall on a censored detector.

usage: python3 experiments/derive_summaries.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "derived")
REPORT = [1, 2, 3, 4]
TOL = 1e-9          # phi_raw below phi_svd by more than this counts as a tree/singular-vector disagreement
GAP = 0.05          # family-level AUC gap counted as a gain (> +GAP) or a loss (< -GAP)
STRONG = (0.6, 0.4)  # strong reversal: univariate AUC above 0.6 on one capture and below 0.4 on another
HEADS = ["Certified joint head", "Sign-constrained joint head", "Matched control"]


def rd(path):
    return pd.read_csv(os.path.join(ROOT, path))


def write(df, name):
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False)
    print(f"{os.path.relpath(p, ROOT)}: {len(df)} rows")


# ----------------------------------------------------------------------------------------------- Q1
def q1_feature_flips():
    """Per tier and feature: split-mean univariate AUC per capture (evaluation role, splits 1-4); strong_flip = 1
    when the AUC is above 0.6 on one capture and below 0.4 on another."""
    f = rd("results/q1/feature_auc.csv")
    f = f[f.split.isin(REPORT)]
    m = f.groupby(["tier", "feature", "capture"]).auc.mean().reset_index()
    rows = []
    for (tier, feat), g in m.groupby(["tier", "feature"]):
        hi, lo = g.loc[g.auc.idxmax()], g.loc[g.auc.idxmin()]
        rows.append(dict(tier=tier, feature=feat, statistic="strong_flip",
                         value=int(hi.auc > STRONG[0] and lo.auc < STRONG[1]), n_captures=len(g),
                         max_auc=hi.auc, capture_max=hi.capture, min_auc=lo.auc, capture_min=lo.capture))
    write(pd.DataFrame(rows), "q1_feature_flips.csv")


def q1_retrain_inversions():
    """Per retraining variant of the tier-R members (splits 1 and 2): pair-split cases and inverted cases."""
    t = rd("results/q1/trainsize_rows.csv")
    rows = []
    for (tier, var), g in t.groupby(["tier", "variant"]):
        n_train = int(g.n_train.iloc[0])
        rows.append(dict(tier=tier, variant=var, statistic="n_cases", value=len(g), n_train=n_train,
                         splits=",".join(map(str, sorted(g.split.unique())))))
        rows.append(dict(tier=tier, variant=var, statistic="n_inverted", value=int((g.auc < 0.5).sum()),
                         n_train=n_train, splits=",".join(map(str, sorted(g.split.unique())))))
    write(pd.DataFrame(rows), "q1_retrain_inversions.csv")


# ----------------------------------------------------------------------------------------------- Q2
def q2_k22_tree_svd():
    """Per two-member coalition (every split; filter splits 1-4 when aggregating): fit index from the
    spanning-tree signs (phi_raw) against the singular-vector value (phi_svd) of the 2x2 cross block."""
    k = rd("results/q2/k22_check.csv")
    rows = []
    for r in k.itertuples(index=False):
        drop = float(r.phi_svd - r.phi_raw)
        base = dict(tier=r.tier, split=int(r.split), newcomer=r.newcomer, coalition=r.coalition,
                    phi_svd=r.phi_svd, phi_raw=r.phi_raw)
        rows.append(dict(base, statistic="tree_svd_disagree", value=int(drop > TOL)))
        rows.append(dict(base, statistic="phi_drop", value=drop))
    write(pd.DataFrame(rows), "q2_k22_tree_svd.csv")


# ----------------------------------------------------------------------------------------------- Q3 / Q5
def censored(b95, n_pool):
    return b95.isna() | (b95 >= n_pool)


def cquantile(values, cens, q):
    """Quantile (linear interpolation, as pandas) with censored values placed above every observed value;
    NaN when the quantile depends on a censored value."""
    v = np.where(cens, np.inf, values.astype(float))
    if not len(v):
        return np.nan
    s = np.sort(v)
    pos = q * (len(s) - 1)
    i, w = int(np.floor(pos)), pos - np.floor(pos)
    a = s[i]
    b = s[min(i + 1, len(s) - 1)]
    if not np.isfinite(a) or (w > 0 and not np.isfinite(b)):
        return np.nan
    return float(a + w * (b - a)) if w > 0 else float(a)


def q3_sign_cost():
    d = rd("results/q3_signcost/sign_cost.csv")
    d = d[d.split.isin(REPORT)].copy()
    d["cens"] = censored(d.b95, d.n_pool)
    rows = []

    def add(tier, rate, kind, stat, value, n):
        rows.append(dict(tier=tier, rate=rate, kind=kind, statistic=stat, value=value, n=n))

    for kind in ("inverted detector", "all signs"):
        e = d[d.kind == kind]
        for rate in ("natural", "0.01"):
            for tier in ("R", "Rnf", "H", "all"):
                g = e[(e.rate.astype(str) == rate) & ((e.tier == tier) if tier != "all" else True)]
                n = len(g)
                add(tier, rate, kind, "n", n, n)
                add(tier, rate, kind, "n_censored", int(g.cens.sum()), n)
                for stat, q in (("median_b95", 0.5), ("q25_b95", 0.25), ("q75_b95", 0.75)):
                    add(tier, rate, kind, stat, cquantile(g.b95.to_numpy(), g.cens.to_numpy(), q), n)
                if kind == "inverted detector":
                    u = g[~g.cens]
                    ru = (u.b_upper / u.b95).dropna()
                    rl = (u.b95 / u.b_lower).replace([np.inf, -np.inf], np.nan).dropna()
                    add(tier, rate, kind, "median_upper_over_b95", float(ru.median()) if len(ru) else np.nan, len(ru))
                    add(tier, rate, kind, "median_b95_over_lower", float(rl.median()) if len(rl) else np.nan, len(rl))
    write(pd.DataFrame(rows), "q3_sign_cost_summary.csv")


def q5_retrain_resign():
    r = rd("results/q5/retrain_resign.csv")
    r = r[r.split.isin(REPORT)]
    rows = []
    for (tier, tr), g in r.groupby(["tier", "transition"]):
        c = g[g.orientation_changed.astype(bool)]
        cens = censored(c.b95_resign, c.n_pool)
        for stat, v, n in (("n_cases", len(g), len(g)), ("n_changed", len(c), len(g)),
                           ("n_censored", int(cens.sum()), len(c)),
                           ("median_b95", cquantile(c.b95_resign.to_numpy(), cens.to_numpy(), 0.5), len(c))):
            rows.append(dict(tier=tier, transition=tr, statistic=stat, value=v, n=n))
    write(pd.DataFrame(rows), "q5_retrain_resign_summary.csv")


# ----------------------------------------------------------------------------------------------- Q4
def q4_heldout_families():
    """Family-level gaps (certified joint head minus newcomer-only head, full coalition, mean over the splits in
    which the family was held out) from results/q4/summary_heldout_family_gaps.csv."""
    g = rd("results/q4/summary_heldout_family_gaps.csv")
    g["seen_by_coalition"] = g.seen_by_coalition.astype(str) == "True"
    rows = []
    for tier in ("R", "Rnf", "H", "all"):
        e = g if tier == "all" else g[g.tier == tier]
        pairs = e[["tier", "newcomer", "family", "seen_by_coalition"]].drop_duplicates()
        rows.append(dict(tier=tier, budget="all", statistic="n_pairs", value=len(pairs)))
        rows.append(dict(tier=tier, budget="all", statistic="n_seen", value=int(pairs.seen_by_coalition.sum())))
        for b in (20, 50, 200):
            x = e[e.budget == b]
            rows.append(dict(tier=tier, budget=b, statistic="n_gain", value=int((x["mean"] > GAP).sum())))
            rows.append(dict(tier=tier, budget=b, statistic="n_loss", value=int((x["mean"] < -GAP).sum())))
            rows.append(dict(tier=tier, budget=b, statistic="n_gain_seen",
                             value=int(((x["mean"] > GAP) & x.seen_by_coalition).sum())))
            rows.append(dict(tier=tier, budget=b, statistic="n_loss_seen",
                             value=int(((x["mean"] < -GAP) & x.seen_by_coalition).sum())))
    write(pd.DataFrame(rows), "q4_heldout_family_counts.csv")


# ----------------------------------------------------------------------------------------------- Q5
def q5_threats():
    t = rd("results/q5/summary_threats.csv")
    if "capture" in t.columns:   # tier Rs carries per-capture rows; maxima use the tier-level rows only
        t = t[t.capture.fillna("all").isin(["all", "both"])]
    rows = []
    for cond in ("T1 inverted member", "T1s selective inversion", "T1c two colluding members"):
        t1 = t[(t.condition == cond) & (t.metric == "auc") & t.budget.isin([20, 50, 200])]
        for (tier, s), g in t1.groupby(["tier", "system"]):
            rows.append(dict(condition=cond, metric="auc", tier=tier, system=s, budgets="20,50,200",
                             statistic="max_abs_delta", value=float(g.delta.abs().max()), n=len(g)))
    t2r = t[(t.condition == "T2 backdoored member") & (t.metric == "recall_backdoor_family_fpr1") &
            t.budget.isin([20, 50, 200])]
    for (tier, s), g in t2r.groupby(["tier", "system"]):
        rows.append(dict(condition="T2 backdoored member", metric="recall_backdoor_family_fpr1", tier=tier, system=s,
                         budgets="20,50,200", statistic="max_abs_delta", value=float(g.delta.abs().max()), n=len(g)))
    t2 = t[(t.condition == "T2 backdoored member") & (t.metric == "auc")]
    for tier, g in t2.groupby("tier"):
        g = g.dropna(subset=["delta"])
        rows.append(dict(condition="T2 backdoored member", metric="auc", tier=tier, system="all systems",
                         budgets=",".join(map(str, sorted(g.budget.unique()))), statistic="max_abs_delta",
                         value=float(g.delta.abs().max()), n=len(g)))
    write(pd.DataFrame(rows), "q5_threat_maxabs.csv")


# ----------------------------------------------------------------------------------------------- tuning
def tuning_grid_edges():
    """Per head-learning system and free setting: whether the value selected on split 0 is the smallest or the
    largest value of its grid."""
    js = json.load(open(os.path.join(ROOT, "results", "tuning", "split0_choices.json")))
    rows = []
    for system, v in js["choices"].items():
        grid = [json.loads(k) for k in v["grid"]]
        for p, val in v["setting"].items():
            vals = sorted({g[p] for g in grid})
            rows.append(dict(system=system, parameter=p, statistic="at_edge", value=int(val in (vals[0], vals[-1])),
                             selected=val, grid=";".join(str(x) for x in vals)))
    write(pd.DataFrame(rows), "tuning_grid_edges.csv")


def q3_bound_comparison():
    """Measured sign costs against the lower bounds, inverted member detectors, splits 1-4, both rates pooled.
    line: 3 log(1/(4 eps)) / (128 p u^2), the dashed line of fig_sign_cost (below Proposition 4 everywhere);
    b_lower: the per-detector two-point bound stored by exp_sign_cost.py (chi-square bound on the divergence)."""
    d = rd("results/q3_signcost/sign_cost.csv")
    d = d[(d.kind == "inverted detector") & d.split.isin([1, 2, 3, 4])]
    unc = d[~censored(d.b95, d.n_pool)]
    p = np.minimum(unc.pi, 1 - unc.pi)
    line = 3 * np.log(1 / (4 * 0.05)) / (128 * p * unc.u ** 2)
    has_bl = unc.b_lower.notna()
    rows = [dict(statistic="n_uncensored", value=len(unc)),
            dict(statistic="n_below_line", value=int((unc.b95 < line).sum())),
            dict(statistic="n_with_b_lower", value=int(has_bl.sum())),
            dict(statistic="n_b_lower_above_b95", value=int((unc.b_lower[has_bl] > unc.b95[has_bl]).sum())),
            dict(statistic="pct_b_lower_above_b95",
                 value=100.0 * float((unc.b_lower[has_bl] > unc.b95[has_bl]).mean()))]
    write(pd.DataFrame(rows), "q3_bound_comparison.csv")


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in (q1_feature_flips, q1_retrain_inversions, q2_k22_tree_svd, q3_sign_cost, q5_retrain_resign,
              q4_heldout_families, q5_threats, tuning_grid_edges, q3_bound_comparison):
        f()


if __name__ == "__main__":
    main()
