"""Statistics for the main grid.

Design
- Tiers (data variants R, Rnf, H, Rc, Hc, Rt) are analysed separately.  Within a tier the four
  newcomers are distinct captures.  Tier Rs (positive control) is the exception: its eight newcomers are
  random parts of two captures, so the cluster is the capture and the part is the unit within it
  (capture_summary; two clusters, hence ranges instead of t intervals across captures).
- Unit: (tier, newcomer, split) mean over the newcomer's coalitions.  A paired difference between two
  systems is computed per configuration (identical flows and probe) and then averaged to units.
- Cluster mean: mean of a newcomer's units over the reporting splits 1-4.
- Tier-level 95% interval: t interval on the four cluster means (df = 3).  No bootstrap, no rescaling.
- Cells with fewer than three clusters are "not estimable" and carry no interval.
- Pooled cross-tier figures are descriptive only: clusters are captures (UNSW-NB15 and ToN-IoT appear
  in tiers R and H and are merged), six clusters, t with df = 5.
- Equivalence (+-SESOI) is claimed only when the 90% t interval lies inside +-0.01; otherwise the upper
  95% bound is reported as the largest benefit compatible with the data.
- Primary family P1-P6: one-sided t tests (H1: difference > 0) on cluster means, Holm adjustment.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_SPLITS = (1, 2, 3, 4)
DEV_SPLIT = 0
SESOI = 0.01
MIN_CLUSTERS = 3
KEYCFG = ["tier", "split", "T", "S"]

# capture of each (tier family, corpus); tiers R, Rnf, Rc, Rt share the NetFlow-v3 captures, H and Hc the
# heterogeneous ones.  UNSW-NB15 and ToN-IoT are the same captures in both families.
CAPTURE = {
    "R": {"UNSW": "UNSW-NB15", "BOT": "BoT-IoT", "TON": "ToN-IoT", "C18": "CSE-CIC-IDS2018"},
    "H": {"NSL": "NSL-KDD", "UNSW": "UNSW-NB15", "TON": "ToN-IoT", "C17": "CIC-IDS2017"},
}


def tier_family(tier):
    return "H" if str(tier).startswith("H") else "R"


def load_capture_map():
    """(tier, corpus) -> capture cluster; results/data/provenance.csv (capture_cluster column) wins when present."""
    m = {}
    path = os.path.join(ROOT, "results", "data", "provenance.csv")
    if os.path.exists(path):
        try:
            p = pd.read_csv(path)
            low = {c.lower(): c for c in p.columns}
            cc = low.get("capture_cluster")
            tc = low.get("tier")
            kc = next((low[k] for k in ("corpus", "newcomer", "t", "code", "short") if k in low), None)
            if cc and tc and kc:
                for t, k, c in zip(p[tc], p[kc], p[cc]):
                    m[(str(t), str(k))] = str(c)
        except Exception:
            m = {}
    return m


_CAP = None


def capture_of(tier, corpus):
    global _CAP
    if _CAP is None:
        _CAP = load_capture_map()
    for key in ((str(tier), str(corpus)), (tier_family(tier), str(corpus))):
        if key in _CAP:
            return _CAP[key]
    return CAPTURE[tier_family(tier)].get(str(corpus), f"{tier_family(tier)}:{corpus}")


# --------------------------------------------------------------------------- units and clusters
def unit_values(df, system, metric, tier, b, splits=REPORT_SPLITS):
    """Unit means (T, split) of one system in one tier at one budget."""
    d = df[(df.tier == tier) & (df.system == system) & (df.b == b) & df.split.isin(list(splits))]
    d = d[np.isfinite(d[metric].astype(float))]
    if d.empty:
        return pd.DataFrame(columns=["tier", "T", "split", "v"])
    u = d.groupby(["T", "split"])[metric].mean().rename("v").reset_index()
    u.insert(0, "tier", tier)
    return u


def unit_diffs(df, system, other, metric, tier, b, splits=REPORT_SPLITS):
    """Paired per-configuration difference system - other, averaged to units."""
    base = df[(df.tier == tier) & (df.b == b) & df.split.isin(list(splits))]
    A = base[base.system == system][KEYCFG + [metric]]
    B = base[base.system == other][KEYCFG + [metric]]
    m = A.merge(B, on=KEYCFG, suffixes=("_a", "_b"))
    m = m[np.isfinite(m[f"{metric}_a"].astype(float)) & np.isfinite(m[f"{metric}_b"].astype(float))]
    if m.empty:
        return pd.DataFrame(columns=["tier", "T", "split", "v", "n_cfg"])
    m["d"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    g = m.groupby(["T", "split"])
    u = pd.DataFrame({"v": g["d"].mean(), "n_cfg": g.size()}).reset_index()
    u.insert(0, "tier", tier)
    return u


# tier Rs (positive control): newcomers are random parts of two captures; cluster = capture, unit within the
# capture = newcomer part (its mean over coalitions and splits 1-4).  Two clusters admit no t interval.
CAPTURE_CLUSTER_TIERS = {"Rs"}


def part_capture(T):
    """'UNSW_P3' -> 'UNSW' (tier Rs)."""
    return str(T).rsplit("_P", 1)[0]


def cluster_means(units, by_capture=False):
    """Mean of unit values per cluster (newcomer within a tier, or capture across tiers).  In tier Rs the
    cluster is the capture and its mean is the mean of its newcomer-part means."""
    if units is None or units.empty:
        return pd.Series(dtype=float)
    if not by_capture and "tier" in units.columns and set(units["tier"].unique()) & CAPTURE_CLUSTER_TIERS:
        pm = units.groupby("T")["v"].mean()
        return pm.groupby([part_capture(T) for T in pm.index]).mean()
    if not by_capture:
        return units.groupby("T")["v"].mean()
    u = units.copy()
    u["cl"] = [capture_of(t, c) for t, c in zip(u["tier"], u["T"])]
    nc = u.groupby(["cl", "tier", "T"])["v"].mean().reset_index()
    return nc.groupby("cl")["v"].mean()      # a capture present in two tiers averages the two newcomers


def t_interval(cm, level=0.95):
    """t interval on cluster means: dict(mean, lo, hi, n, df, se, estimable)."""
    x = np.asarray(cm, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    out = dict(mean=float(x.mean()) if n else np.nan, lo=np.nan, hi=np.nan, n=n, df=max(n - 1, 0),
               se=np.nan, estimable=bool(n >= MIN_CLUSTERS))
    if n >= MIN_CLUSTERS:
        se = x.std(ddof=1) / np.sqrt(n)
        q = sps.t.ppf(1 - (1 - level) / 2, n - 1)
        out.update(lo=float(x.mean() - q * se), hi=float(x.mean() + q * se), se=float(se))
    return out


def one_sided_p(cm):
    """One-sided t test of H1: mean of cluster means > 0 (df = clusters - 1)."""
    x = np.asarray(cm, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < MIN_CLUSTERS:
        return np.nan
    se = x.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if x.mean() > 0 else 1.0
    return float(sps.t.sf(x.mean() / se, n - 1))


def equivalent(cm, sesoi=SESOI):
    r = t_interval(cm, 0.90)
    return bool(r["estimable"] and r["lo"] > -sesoi and r["hi"] < sesoi)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    m = len(pv)
    adj = np.minimum(np.maximum.accumulate((m - np.arange(m)) * pv), 1.0)
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def clip_range(lo, hi, lo_lim, hi_lim):
    """Truncate an interval to the range of the quantity; returns (lo, hi, truncated)."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return lo, hi, False
    lo2, hi2 = max(lo, lo_lim), min(hi, hi_lim)
    return lo2, hi2, bool(lo2 != lo or hi2 != hi)


def mixed_model(units):
    """v ~ 1 + (1 | newcomer) + (1 | split within newcomer); units has T, split, v.  Returns (est, lo, hi)."""
    try:
        import warnings

        import statsmodels.formula.api as smf
        d = units[["T", "split", "v"]].copy()
        d["sp"] = d["split"].astype(str)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm("v ~ 1", d, groups=d["T"], re_formula="1",
                            vc_formula={"sp": "0 + C(sp)"}).fit(reml=True, method="lbfgs")
        lo, hi = m.conf_int().loc["Intercept"].tolist()
        return float(m.params["Intercept"]), float(lo), float(hi)
    except Exception:
        return np.nan, np.nan, np.nan


def capture_summary(units, level=0.95):
    """Tier Rs: unit within a capture = newcomer part (mean of its newcomer-split units over splits 1-4).
    Returns (rows per capture, overall row).  Per capture: mean of the four part means with the t interval on
    them (df = parts - 1).  Overall: mean of the capture means and their range (min, max); with two captures
    no t interval is formed across captures."""
    if units is None or units.empty:
        return [], None
    pm = units.groupby("T")["v"].mean()
    caps = sorted(set(part_capture(T) for T in pm.index))
    rows = []
    for c in caps:
        v = pm[[part_capture(T) == c for T in pm.index]]
        r = t_interval(v.values, level)
        rows.append(dict(capture=c, unit="newcomer part (mean over its coalitions and splits 1-4)",
                         interval=f"t on {r['n']} part means, df = {r['df']}", mean=r["mean"], lo=r["lo"], hi=r["hi"],
                         n_units=r["n"], unit_min=float(v.min()), unit_max=float(v.max())))
        if "n_cfg" in units.columns:
            rows[-1]["n_cfg"] = int(units.loc[[part_capture(T) == c for T in units["T"]], "n_cfg"].sum())
    cm = np.array([x["mean"] for x in rows])
    over = dict(capture="both", unit="capture (mean of its newcomer-part means)",
                interval=(f"range of the {len(cm)} capture means (no t interval with fewer than {MIN_CLUSTERS} "
                          "clusters)") if len(cm) < MIN_CLUSTERS else f"t on {len(cm)} capture means",
                mean=float(cm.mean()), lo=np.nan, hi=np.nan, n_units=len(cm),
                range_lo=float(cm.min()), range_hi=float(cm.max()),
                unit_min=float(pm.min()), unit_max=float(pm.max()))
    if "n_cfg" in units.columns:
        over["n_cfg"] = int(units["n_cfg"].sum())
    if len(cm) >= MIN_CLUSTERS:
        r = t_interval(cm, level)
        over.update(lo=r["lo"], hi=r["hi"])
    return rows, over

