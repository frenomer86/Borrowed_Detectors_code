"""Partial identification of relative orientations and the sample size of the primary comparisons.

1. results/q2/partial_id.csv (Proposition 2 of the article).  For every cross-member pair of the coalitions of
   tiers R, Rnf and H on reporting splits 1-4 (results/q2/cov_pairs.csv), the within-class share of the pair is
   rho = |xi| / (|xi| + |class part|), with xi the within-class remainder of the rank covariance and the class
   part kappa u_i u_j, both measured with the held-back labels of the unlabeled sample.  Proposition 2 states that
   the sign of the rank covariance equals the product of the two orientations whenever rho < 1/2, and that an
   upper bound on rho above 1/2 leaves that product open.  Per tier the file gives the share of pairs with
   rho < 1/2, the sign agreement of the covariance with its class part among those pairs (1 by Proposition 2)
   and among the others, the median rho, and the share of coalition configurations whose scorers are all joined
   by cross-member pairs with rho < 1/2, the configurations in which Theorem 1 (i) would recover every relative
   orientation through pairs that satisfy the condition.

2. results/stats_extra/sample_size.csv.  For each primary comparison P1-P6 (as specified), the standard deviation
   of the newcomer cluster means (2 x the standard error over four clusters, results/stats_extra/mde.csv) and
   the number of independent newcomers that a one-sided t test at the first Holm step (alpha = 0.05/6) needs to
   detect a true benefit delta in {0.01, 0.02, 0.05} AUC with power 0.8 (noncentral t), once at the newcomer
   variability alone and once with the standard deviation multiplied by the calibration factor of the crossed
   layout (m_most of results/stats_extra/calibration_bounds.csv).

Reads only stored results, so it runs from a fresh clone.
usage: python3 experiments/exp_identification_power.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from release import write_csv  # noqa: E402

REPORT = [1, 2, 3, 4]
TIERS = ["R", "Rnf", "H"]
ALPHA_HOLM = 0.05 / 6
POWER = 0.8
DELTAS = [0.01, 0.02, 0.05]


def _connected(nodes, edges):
    parent = {v: v for v in nodes}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in edges:
        parent[find(a)] = find(b)
    return len({find(v) for v in nodes}) == 1


def partial_id():
    d = pd.read_csv(os.path.join(ROOT, "results", "q2", "cov_pairs.csv"))
    d = d[d.split.isin(REPORT) & (d.cat == "cross-member")].copy()
    d["rho"] = d.rem.abs() / (d.rem.abs() + d.cls.abs())
    rows = []
    for tier in TIERS:
        x = d[d.tier == tier]
        ident = x.rho < 0.5
        conn = []
        for _, g in x.groupby(["split", "newcomer", "coalition"]):
            nodes = set(g.a) | set(g.b)
            conn.append(_connected(nodes, list(zip(g.a[g.rho < 0.5], g.b[g.rho < 0.5]))))
        rows.append(dict(tier=tier, n_pairs=len(x), share_identified=ident.mean(),
                         sign_agree_identified=x[ident].sign_agree.mean() if ident.any() else np.nan,
                         sign_agree_unidentified=x[~ident].sign_agree.mean(), sign_agree_all=x.sign_agree.mean(),
                         median_rho=x.rho.median(), n_configs=len(conn), share_configs_connected=np.mean(conn)))
    out = pd.DataFrame(rows)
    write_csv(out, os.path.join(ROOT, "results", "q2", "partial_id.csv"), index=False)
    return out


def n_needed(sd, delta, alpha=ALPHA_HOLM, power=POWER):
    for n in range(3, 100000):
        df = n - 1
        crit = stats.t.ppf(1 - alpha, df)
        if 1 - stats.nct.cdf(crit, df, delta * np.sqrt(n) / sd) >= power:
            return n
    return np.nan


def sample_size():
    sx = os.path.join(ROOT, "results", "stats_extra")
    m = pd.read_csv(os.path.join(sx, "mde.csv"))
    m = m[m.version == "spec"]
    cb = pd.read_csv(os.path.join(sx, "calibration_bounds.csv"))
    cb = cb[cb.version == "spec"].set_index("label")
    rows = []
    for r in m.itertuples():
        sd = r.se * np.sqrt(r.n_clusters)
        mult = float(cb.loc[r.label, "m_most"])
        row = dict(label=r.label, system=r.system, tier=r.tier, b=r.b, n_clusters=r.n_clusters, sd_newcomer=sd,
                   calibration_factor=mult, mde_holm=r.mde_holm, power80_holm=r.power80_holm)
        for delta in DELTAS:
            key = f"{int(round(delta * 100)):02d}"
            row[f"n_plain_{key}"] = n_needed(sd, delta)
            row[f"n_crossed_{key}"] = n_needed(sd * mult, delta)
        rows.append(row)
    out = pd.DataFrame(rows)
    write_csv(out, os.path.join(sx, "sample_size.csv"), index=False)
    return out


if __name__ == "__main__":
    print(partial_id().round(3).to_string(index=False))
    print(sample_size().round(3).to_string(index=False))
