"""Numbers for the realism and threat subsections (results/q4/summary_*.csv, results/q5/summary_*.csv).

Unit = newcomer-split mean over coalitions; capture-cluster mean = mean over reporting splits 1-4; tier-level
95% interval = t interval on the four cluster means (df = 3), as in src/stats.py.  Every system is used as
it ran: with no labels or a one-class probe the newcomer-only head returns its own Isolation Forest fallback
(src/vane.py, newcomer_zero_label) and the joint heads return their coalition zero-label output, so no cell is
substituted or dropped.
usage: python3 experiments/exp_q4_summary.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q4, Q5 = os.path.join(ROOT, "results", "q4"), os.path.join(ROOT, "results", "q5")
NEW, CERT = "Newcomer-only head", "Certified joint head"
CAPTURE_TIERS = {"Rs"}   # tiers whose newcomers are parts of a capture (positive control)
THREATS = ["T1 inverted member", "T1s selective inversion", "T1c two colluding members", "T2 backdoored member"]


def t_interval(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan, len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return m, m - h, m + h, len(x)


def cluster_contrast(df, a, b, metric, by=()):
    """Mean of (system a - system b) with the tier-level t interval over newcomer clusters."""
    key = ["tier", "split", "newcomer", "coalition", "budget", *by]
    extra = [c for c in ("family", "rate", "rate_seed", "design", "flips", "condition") if c in df and c not in key]
    key += extra
    A = df[df.system == a].set_index(key)[metric]
    B = df[df.system == b].set_index(key)[metric]
    d = (A - B).dropna().reset_index()
    rows = []
    for g, e in d.groupby(["tier", "budget", *by]):
        unit = e.groupby(["newcomer", "split"])[metric].mean()
        clus = unit.groupby(level="newcomer").mean()
        m, lo, hi, n = t_interval(clus.values)
        rows.append(dict(zip(["tier", "budget", *by], g if isinstance(g, tuple) else (g,)), contrast=f"{a} - {b}",
                         metric=metric, mean=m, lo95=lo, hi95=hi, n_clusters=n,
                         share_units_positive=float((unit > 0).mean())))
    return pd.DataFrame(rows)


def means(df, metric, by):
    unit = df.groupby(["tier", "system", "budget", *by, "newcomer", "split"])[metric].mean()
    return unit.groupby(["tier", "system", "budget", *by]).mean().unstack("budget")


def heldout():
    parts = [pd.read_csv(os.path.join(Q4, f"heldout_family_{t}.csv")) for t in ("R", "Rnf", "H")
             if os.path.exists(os.path.join(Q4, f"heldout_family_{t}.csv"))]
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    df["coal"] = np.where(df.k == 3, "full", "single")
    out = []
    for coal in ("full", "single"):
        e = df[df.coal == coal]
        for met in ("auc", "tpr_fpr1"):
            for s in (CERT, "Matched control", "Sign-constrained joint head", "SNI-CIDS as published"):
                c = cluster_contrast(e, s, NEW, met, by=("seen_by_coalition",))
                c["coalitions"] = coal
                out.append(c)
    res = pd.concat(out)
    res.to_csv(os.path.join(Q4, "summary_heldout_contrasts.csv"), index=False)
    m = means(df, "auc", ("coal",))
    m.to_csv(os.path.join(Q4, "summary_heldout_auc.csv"))
    t = means(df, "tpr_fpr1", ("coal",))
    t.to_csv(os.path.join(Q4, "summary_heldout_tpr1.csv"))
    # families where the certified head beats the newcomer-only head by the widest margin (full coalition)
    key = ["tier", "split", "newcomer", "family", "budget"]
    f = df[df.coal == "full"]
    d = (f[f.system == CERT].set_index(key).auc - f[f.system == NEW].set_index(key).auc).dropna()
    fam = d.groupby(["tier", "newcomer", "family", "budget"]).agg(["mean", "min", "max", "count"])
    fam = fam.join(f[f.system == CERT].groupby(["tier", "newcomer", "family"]).seen_by_coalition.first())
    fam.sort_values("mean", ascending=False).to_csv(os.path.join(Q4, "summary_heldout_family_gaps.csv"))
    print("held-out: mean AUC by system\n", m.round(3).to_string())
    print(res[(res.metric == "auc")].round(3).to_string())
    print(fam.sort_values("mean", ascending=False).head(12).round(3).to_string())


def prevalence():
    parts = [pd.read_csv(os.path.join(Q4, f"prevalence_probe_{t}.csv")) for t in ("R", "H")
             if os.path.exists(os.path.join(Q4, f"prevalence_probe_{t}.csv"))]
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    df["rate"] = df.rate.astype(str)
    for met in ("auc", "tpr_fpr1"):
        means(df, met, ("rate", "design")).to_csv(os.path.join(Q4, f"summary_prevalence_{met}.csv"))
    out = [cluster_contrast(df, CERT, NEW, met, by=("rate", "design")) for met in ("auc", "tpr_fpr1")]
    out += [cluster_contrast(df, "SNI-CIDS as published", NEW, "auc", by=("rate", "design"))]
    pd.concat(out).to_csv(os.path.join(Q4, "summary_prevalence_contrasts.csv"), index=False)
    pos = df[df.system == CERT].groupby(["tier", "rate", "design", "budget"]).n1_probe.mean().unstack("budget")
    pos.to_csv(os.path.join(Q4, "summary_prevalence_probe_positives.csv"))
    z = df[df.design == "zero-attack"]
    zr = z.groupby(["tier", "system", "budget"])[["auc", "tpr_fpr1"]].mean()
    zr.to_csv(os.path.join(Q4, "summary_zero_attack.csv"))
    pna = df[(df.design == "random") & (df.rate == "0.01")].groupby(["tier", "budget"]).p_no_attack_random.mean()
    pna.to_csv(os.path.join(Q4, "summary_p_no_attack.csv"))
    print("prevalence AUC\n", means(df, "auc", ("rate", "design")).round(3).to_string())
    print("probe positives\n", pos.round(1).to_string())
    print("zero attack\n", zr.round(3).to_string())
    print(pna.round(3))


def temporal():
    parts = [pd.read_csv(os.path.join(Q4, f"temporal_{t}.csv")) for t in ("Rt", "R")
             if os.path.exists(os.path.join(Q4, f"temporal_{t}.csv"))]
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    for met in ("auc", "tpr_fpr1"):
        means(df, met, ()).to_csv(os.path.join(Q4, f"summary_temporal_{met}.csv"))
    out = [cluster_contrast(df, CERT, NEW, met) for met in ("auc", "tpr_fpr1")]
    pd.concat(out).to_csv(os.path.join(Q4, "summary_temporal_contrasts.csv"), index=False)
    ov = df[df.system == CERT].groupby(["tier", "newcomer", "budget"])[["family_jaccard_pool_eval",
                                                                       "eval_attacks_family_in_probe"]].mean()
    ov.to_csv(os.path.join(Q4, "summary_temporal_overlap.csv"))
    print("temporal AUC\n", means(df, "auc", ()).round(3).to_string())
    print(pd.concat(out).round(3).to_string())
    print(ov.round(3).to_string())


def flips():
    p = os.path.join(Q5, "label_flips.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    m = means(df, "auc", ("flips",))
    m.to_csv(os.path.join(Q5, "summary_flips_auc.csv"))
    key = ["tier", "split", "newcomer", "system", "budget"]
    base = df[df.flips == 0].set_index(key).auc
    rows = []
    for k in (1, 2, 3):
        d = (df[df.flips == k].set_index(key).auc - base).dropna().reset_index()
        for (tier, s, b), e in d.groupby(["tier", "system", "budget"]):
            m_, lo, hi, n = t_interval(e.groupby("newcomer").auc.mean().values)
            rows.append(dict(tier=tier, system=s, budget=b, flips=k, delta_auc=m_, lo95=lo, hi95=hi, n_clusters=n))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(Q5, "summary_flips_delta.csv"), index=False)
    print("flips\n", m.round(3).to_string())
    print(r[r.flips == 3].round(3).to_string())


def threats():
    p = os.path.join(Q5, "threats.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    key = ["tier", "split", "newcomer", "system", "budget"]
    clean = df[df.condition == "clean"].set_index(key)
    rows = []
    for cond in [c for c in THREATS if c in set(df.condition)]:
        e = df[df.condition == cond].set_index(key)
        for met in ("auc", "tpr_fpr1", "recall_backdoor_family_fpr1"):
            d = (e[met] - clean.loc[e.index, met]).dropna().reset_index()
            for (tier, s, b), g in d.groupby(["tier", "system", "budget"]):
                base = dict(condition=cond, metric=met, tier=tier, system=s, budget=b)
                part = g.groupby("newcomer")[met].mean()   # full coalitions: one configuration per newcomer and split
                if tier in CAPTURE_TIERS:
                    # positive control: unit = newcomer part within its capture (mean over splits 1-4); t interval on
                    # the four part means of each capture (dependent parts: descriptive); both captures: mean of the
                    # two capture means and their range (no interval with two clusters), as results/positive_control
                    cm = []
                    for cap in sorted({str(T).rsplit("_P", 1)[0] for T in part.index}):
                        v = part[[str(T).rsplit("_P", 1)[0] == cap for T in part.index]]
                        m_, lo, hi, n = t_interval(v.values)
                        cm.append(m_)
                        rows.append(dict(base, capture=cap, delta=m_, lo95=lo, hi95=hi, n_clusters=n,
                                         unit="newcomer part within capture (mean over splits 1-4)",
                                         interval=f"t on {n} part means, df = {n - 1}"))
                    rows.append(dict(base, capture="both", delta=float(np.mean(cm)), lo95=np.nan, hi95=np.nan,
                                     n_clusters=len(cm), range_lo=float(np.min(cm)), range_hi=float(np.max(cm)),
                                     unit="capture (mean of its part means)",
                                     interval=f"range of the {len(cm)} capture means (no t interval)"))
                    continue
                m_, lo, hi, n = t_interval(part.values)
                rows.append(dict(base, capture="all", delta=m_, lo95=lo, hi95=hi, n_clusters=n,
                                 unit="newcomer (cluster; mean of its newcomer-split units over splits 1-4)",
                                 interval=f"t on {n} cluster means, df = {n - 1}"))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(Q5, "summary_threats.csv"), index=False)
    fams = df.groupby(["tier", "newcomer"])[["malicious_member", "backdoor_family", "family_in_member_training",
                                            "n_family_eval"]].first()
    fams.to_csv(os.path.join(Q5, "summary_threat_families.csv"))
    print(r[(r.metric != "tpr_fpr1") & r.capture.isin(["all", "both"])].pivot_table(
        index=["condition", "metric", "tier", "system"], columns="budget", values="delta").round(3).to_string())
    print(fams.to_string())


if __name__ == "__main__":
    for f in (heldout, prevalence, temporal, flips, threats):
        print("=" * 30, f.__name__)
        f()
