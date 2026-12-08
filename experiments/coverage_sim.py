"""Coverage of the interval used in the paper under the present layout (released with the package).

Layout of one tier: four newcomer clusters x four reporting splits.  A unit value (a newcomer-split mean of
a paired difference) is simulated as
    d[j, s] = mu + a_j + (lambda / 3) * sum_{m != j} c_m + e[j, s],
with a_j a newcomer effect, c_m a member effect shared by the three other newcomers (each corpus is a member
of the other newcomers' coalitions, so clusters are crossed), and e a split-level error.  Effects are Gaussian
or t with 3 degrees of freedom.  For each setting we record the coverage of
  (i)  the interval of the paper: t interval on the four cluster means, df = 3, at 95% and 90%;
  (ii) a naive t interval treating the 16 units as independent (df = 15), for contrast;
and the size of the one-sided t test (H1: mu > 0) at alpha = 0.05 when mu = 0.

Calibration.  From the same draws, with T = (mean - mu) / se the studentized
error of the paper's interval, each setting also records
  m_cover95   multiplier of the 95% half-width needed for exact 95% two-sided coverage
              (0.95 quantile of |T| divided by t_{0.975,3});
  m_cover90   the same for the 90% interval (0.90 quantile of |T| divided by t_{0.95,3});
  m_upper975  multiplier for the upper 95% bound alone to fall below mu in exactly 2.5% of replicates
              (minus the 0.025 quantile of T divided by t_{0.975,3});
  m_size05    multiplier of the one-sided critical value t_{0.95,3} for an exact one-sided size of 0.05;
  size_holm_first  one-sided size at the first Holm step of six tests (alpha 0.05/6) when mu = 0.
A calibrated upper bound is diff + m * (hi - diff), hi the upper end of the 95% t interval
(experiments/exp_stats_extra.py uses the largest m_cover95 over the crossed settings).  The new columns are
appended after the original ones and use no further random draws, so the original columns are unchanged.

usage: python3 experiments/coverage_sim.py [--reps 20000] [--tables]
outputs: results/stats/coverage_sim.csv, paper/tables/tab_supp_coverage.tex
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def draw(rng, dist, size, sd):
    if dist == "normal":
        return rng.normal(0.0, sd, size)
    return rng.standard_t(3, size) * sd / np.sqrt(3.0)      # unit variance scaled to sd


def simulate(reps, sd_a, sd_e, lam, dist, seed, J=4, S=4, mu=0.01):
    rng = np.random.default_rng(seed)
    a = draw(rng, dist, (reps, J), sd_a)
    c = draw(rng, dist, (reps, J), sd_a) if lam > 0 else np.zeros((reps, J))
    cross = (c.sum(axis=1, keepdims=True) - c) / (J - 1) * lam
    e = draw(rng, dist, (reps, J, S), sd_e)
    d = mu + (a + cross)[:, :, None] + e
    cm = d.mean(axis=2)
    m = cm.mean(axis=1)
    se = cm.std(axis=1, ddof=1) / np.sqrt(J)
    out = {}
    for lev in (0.95, 0.90):
        q = sps.t.ppf(1 - (1 - lev) / 2, J - 1)
        out[f"cover_t{int(lev * 100)}"] = float(np.mean(np.abs(m - mu) <= q * se))
    u = d.reshape(reps, -1)
    se_u = u.std(axis=1, ddof=1) / np.sqrt(J * S)
    q = sps.t.ppf(0.975, J * S - 1)
    out["cover_naive95"] = float(np.mean(np.abs(u.mean(axis=1) - mu) <= q * se_u))
    # size of the one-sided test under mu = 0 (same draws shifted)
    m0 = m - mu
    out["size_one_sided05"] = float(np.mean(sps.t.sf(m0 / se, J - 1) < 0.05))
    out["mean_halfwidth95"] = float(np.mean(sps.t.ppf(0.975, J - 1) * se))
    # calibration multipliers from the same draws (no further random numbers)
    T = m0 / se
    q975, q95 = sps.t.ppf(0.975, J - 1), sps.t.ppf(0.95, J - 1)
    out["m_cover95"] = float(np.quantile(np.abs(T), 0.95) / q975)
    out["m_cover90"] = float(np.quantile(np.abs(T), 0.90) / q95)
    out["m_upper975"] = float(-np.quantile(T, 0.025) / q975)
    out["m_size05"] = float(np.quantile(T, 0.95) / q95)
    out["size_holm_first"] = float(np.mean(T > sps.t.ppf(1 - 0.05 / 6, J - 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--tables", action="store_true", help="rewrite the table from results/stats/coverage_sim.csv")
    args = ap.parse_args()
    if args.tables:
        write_table(pd.read_csv(os.path.join(ROOT, "results", "stats", "coverage_sim.csv")), args.reps)
        return
    rows = []
    settings = list(itertools.product([0.005, 0.02, 0.05], [0.005, 0.02], [0.0, 1.0], ["normal", "t3"]))
    for i, (sd_a, sd_e, lam, dist) in enumerate(settings):
        r = simulate(args.reps, sd_a, sd_e, lam, dist, seed=1000 + i)
        rows.append(dict(sd_newcomer=sd_a, sd_split=sd_e, crossed_member_effect=lam, distribution=dist, **r))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results", "stats"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "stats", "coverage_sim.csv"), index=False)
    write_table(df, args.reps)


def write_table(df, reps):
    class _A:
        pass
    args = _A()
    args.reps = reps
    has_m = "m_cover95" in df.columns          # CSVs written before the calibration columns lack it
    has_up = has_m and "m_upper975" in df.columns
    m_note = (r" $m_{95}$ is the factor by which the half-width of the 95\% interval must be multiplied for its "
              r"coverage to be exactly 95\%." if has_m else "")
    if has_up:
        m_note += (r" $m_{\mathrm{up}}$ is the factor by which the upper half of the interval must be widened for the "
                   r"upper bound alone to hold with probability 0.975 (one-sided), the factor used for upper bounds.")
    lines = ["% source: script experiments/coverage_sim.py --tables",
             r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             rf"\caption{{Simulated coverage of the interval used in the paper ($t$ on four cluster means, 3 degrees of "
             rf"freedom) under the layout of one tier (four newcomers, four splits), {args.reps:,} replicates per row. "
             r"$\sigma_a$ and $\sigma_e$ are the newcomer and split standard deviations; ``crossed'' adds member effects "
             r"shared by the three other newcomers, because every corpus is a member of the other newcomers' "
             r"coalitions; t$_3$ draws all effects from a $t$ distribution with 3 degrees of freedom. The naive "
             r"column treats the 16 newcomer-split units as independent. Size is the rejection rate of the one-sided "
             r"test at level 0.05 when the true difference is zero." + m_note + "}",
             r"\label{tab:supp_coverage}", r"\begin{tabular}{cccl cccc" + ("c" if has_m else "") + ("c" if has_up else "")
             + "}", r"\toprule",
             r"$\sigma_a$ & $\sigma_e$ & Crossed & Effects & 95\% & 90\% & Naive 95\% & Size"
             + (r" & $m_{95}$" if has_m else "") + (r" & $m_{\mathrm{up}}$" if has_up else "") + r" \\", r"\midrule"]
    for r in df.itertuples(index=False):
        lines.append(f"{r.sd_newcomer:.3f} & {r.sd_split:.3f} & {'yes' if r.crossed_member_effect else 'no'} & "
                     f"{'Gaussian' if r.distribution == 'normal' else 't$_3$'} & {r.cover_t95:.3f} & {r.cover_t90:.3f} & "
                     f"{r.cover_naive95:.3f} & {r.size_one_sided05:.3f}"
                     + (f" & {r.m_cover95:.2f}" if has_m else "") + (f" & {r.m_upper975:.2f}" if has_up else "")
                     + " \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(ROOT, "paper", "tables", "tab_supp_coverage.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
