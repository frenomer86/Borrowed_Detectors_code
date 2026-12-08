"""Numerical checks of every statement in Section 3 and the appendix of the article.

Run:  OMP_NUM_THREADS=1 nice -n 5 python3 theory/verify_theory.py
Outputs go to results/theory_checks/: summary.json, checks.csv,
fig_finite_sample.pdf, fig_sign_bound.pdf.

The estimator and the certification rule are imported from src/ (core.synchronize,
diagnostics.diagnose), so the checks concern the code that produces the paper's numbers.
All randomness uses fixed seeds.  Checks labelled 'deterministic step' verify an implication
that holds on an event (for instance 'edge error < |C_e| implies exact signs'); the checks
labelled 'coverage' verify the probability statements themselves.
"""
import csv
import json
import os
import sys
import time

import numpy as np
from scipy import optimize, stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import synchronize          # noqa: E402  estimator used by the method
from diagnostics import diagnose      # noqa: E402  certification rule used by the method

OUT = os.path.join(ROOT, "results", "theory_checks")
os.makedirs(OUT, exist_ok=True)

CHECKS = []
SUMMARY = {}


def record(name, quantity, value, threshold, passed):
    CHECKS.append(dict(check=name, quantity=quantity, value=float(value),
                       threshold=float(threshold), passed=bool(passed)))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {quantity} = {value:.6g} (threshold {threshold:.6g})")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def mid_ranks(z):
    """Empirical mid-distribution function at the sample: (#{z<z_l} + #{z=z_l}/2)/n."""
    z = np.asarray(z)
    return (stats.rankdata(z, method="average", axis=0) - 0.5) / z.shape[0]


def auc_ties(z, y):
    z = np.asarray(z); y = np.asarray(y).astype(bool)
    n1 = y.sum(); n0 = (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(z, method="average")
    return (r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def binormal_d(u):
    """Mean shift with unit variances such that AUC = Phi(d/sqrt2) = 1/2 + |u|."""
    return np.sqrt(2.0) * stats.norm.ppf(0.5 + abs(u))


def emp_cov(R):
    Rc = R - R.mean(axis=0, keepdims=True)
    return (Rc.T @ Rc) / R.shape[0]


def edges_of(groups):
    K = len(groups)
    return [(i, j) for i in range(K) for j in range(i + 1, K) if groups[i] != groups[j]]


def simulate_members(rng, n, pi, u_list, rho=0.5):
    """Binormal scorers; learners of one member share a noise factor (dependent), members
    are independent given y (edges of G)."""
    y = rng.random(n) < pi
    yf = y.astype(float)
    cols = []
    for us in u_list:
        common = rng.normal(size=n)
        for u in us:
            e = rho * common + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
            cols.append(np.sign(u) * binormal_d(u) * yf + e)
    return np.column_stack(cols), y


def g_influence(a, zj):
    """E[a 1{Z_j > t}] + E[a 1{Z_j = t}]/2 at t = z_j(x), on a reference sample (subtract C outside)."""
    N = len(a)
    o = np.argsort(zj, kind="mergesort")
    zs, as_ = zj[o], a[o]
    suffix = np.concatenate([np.cumsum(as_[::-1])[::-1], [0.0]])
    lo = np.searchsorted(zs, zj, side="left")
    hi = np.searchsorted(zs, zj, side="right")
    return (suffix[hi] + 0.5 * (suffix[lo] - suffix[hi])) / N


def influence_variance(R):
    """Population C and v_ij = Var psi_ij on a large reference sample of mid-ranks R (n x K),
    psi_ij = a b - C + g_i + g_j (Appendix, variance-sensitive bound)."""
    A = R - 0.5
    K = R.shape[1]
    C = (A.T @ A) / len(A)
    V = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            gi = g_influence(A[:, j], R[:, i]) - C[i, j]
            gj = g_influence(A[:, i], R[:, j]) - C[i, j]
            psi = A[:, i] * A[:, j] - C[i, j] + gi + gj
            V[i, j] = V[j, i] = psi.var()
    return C, V


def eps_hoeffding(n, K, delta):
    return 13.0 / (2 * np.sqrt(2)) * np.sqrt(np.log(4 * K ** 2 / delta) / n)


def eps_bernstein(n, v, K, m, delta):
    L = np.log(6 * m / delta)
    c = 5 * L / 9 + 1 + 0.5 * np.log(6 * K / delta) + np.sqrt(m / (2 * delta))
    return np.sqrt(2 * v * L / n) + c / n


def n_hoeffding(cmin, K, delta):
    return 169.0 / 8.0 * np.log(4 * K ** 2 / delta) / cmin ** 2


def n_bernstein(cmin, v, K, m, delta):
    return optimize.brentq(lambda n: eps_bernstein(n, v, K, m, delta) - cmin, 10, 1e12)


# ---------------------------------------------------------------------------
# (a) rank identity with ties; counterexample; Var(F_mid(Z)) <= 1/12
# ---------------------------------------------------------------------------
def exact_discrete(p1, p0, pi):
    g = pi * p1 + (1 - pi) * p0
    Fmid = np.concatenate([[0.0], np.cumsum(g)[:-1]]) + 0.5 * g
    c0 = np.concatenate([[0.0], np.cumsum(p0)[:-1]])
    auc = (p1 * (c0 + 0.5 * p0)).sum()
    Er = (g * Fmid).sum()
    var = (g * (Fmid - Er) ** 2).sum()
    return (p1 * Fmid).sum() - (p0 * Fmid).sum(), auc - 0.5, Er, var


def check_a():
    t0 = time.time()
    sup = np.arange(0, 40)
    worst, worst_var = 0.0, 0.0
    for (l1, l0, pi) in [(4, 3, 0.3), (2, 6, 0.05), (5, 5, 0.5), (1, 9, 0.8), (0.3, 0.1, 0.4)]:
        p1 = stats.poisson.pmf(sup, l1); p1 /= p1.sum()
        p0 = stats.poisson.pmf(sup, l0); p0 /= p0.sum()
        d, u, Er, var = exact_discrete(p1, p0, pi)
        worst = max(worst, abs(d - u), abs(Er - 0.5))
        worst_var = max(worst_var, var)
    record("a1 rank identity, exact discrete laws (ties)", "max |gap - u|, |E r - 1/2|", worst, 1e-12, worst < 1e-12)
    record("a2 Var F_mid(Z) <= 1/12 with ties (exact)", "max variance", worst_var, 1 / 12, worst_var <= 1 / 12 + 1e-15)
    support = np.array([0.0, 1.0, 100.0])
    p0 = np.array([0.9, 0.0, 0.1]); p1 = np.array([0.0, 1.0, 0.0])
    d, u, _, _ = exact_discrete(p1, p0, 0.5)
    mean_gap = (p1 * support).sum() - (p0 * support).sum()
    ok = abs(u - 0.4) < 1e-12 and abs(d - 0.4) < 1e-12 and mean_gap < 0
    record("a3 counterexample: AUC 0.9, z-mean gap -9, rank gap 0.4", "rank gap", d, 0.4, ok)
    rng = np.random.default_rng(11)
    designs = {
        "lognormal vs normal": lambda n1, n0: (rng.normal(1.0, 1.0, n1), rng.lognormal(0.0, 1.2, n0)),
        "point mass + normal": lambda n1, n0: (np.where(rng.random(n1) < 0.2, 0.0, rng.normal(1, 1, n1)),
                                                np.where(rng.random(n0) < 0.5, 0.0, rng.normal(0, 1, n0))),
        "integer scores": lambda n1, n0: (rng.poisson(3, n1).astype(float), rng.poisson(4, n0).astype(float)),
        "heavy tail inverted": lambda n1, n0: (rng.standard_t(1.5, n1) - 0.4, rng.standard_t(1.5, n0) + 0.3),
    }
    worst = 0.0
    for gen in designs.values():
        z1, z0 = gen(30000, 70000)
        z = np.concatenate([z1, z0]); y = np.r_[np.ones(30000), np.zeros(70000)].astype(bool)
        r = mid_ranks(z)
        worst = max(worst, abs(r[y].mean() - r[~y].mean() - (auc_ties(z, y) - 0.5)), abs(r.mean() - 0.5))
    record("a4 empirical rank identity and mean 1/2 (four designs incl. ties)", "max abs error", worst, 1e-10, worst < 1e-10)
    SUMMARY["a_rank_identity"] = dict(counterexample=dict(auc=u + 0.5, rank_gap=d, raw_mean_gap=mean_gap))
    print(f"   (a) {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# (b) covariance identity; third-moment remark
# ---------------------------------------------------------------------------
def check_b():
    t0 = time.time()
    rng = np.random.default_rng(22)
    n = 1_000_000; pi = 0.2
    y = rng.random(n) < pi
    yf = y.astype(float)
    Z = np.empty((n, 5))
    Z[:, 0] = 1.2 * yf + rng.normal(size=n)
    Z[:, 1] = rng.poisson(2 + 1.5 * yf).astype(float)
    Z[:, 2] = -0.8 * yf + rng.standard_t(2.0, size=n)
    Z[:, 3] = np.where(y, rng.exponential(1.0, n), rng.exponential(2.0, n))
    Z[:, 4] = 1.0 * yf + 0.8 * (Z[:, 0] - 1.2 * yf) + 0.6 * rng.normal(size=n)
    R = mid_ranks(Z)
    C = emp_cov(R)
    u = np.array([auc_ties(Z[:, k], y) - 0.5 for k in range(5)])
    pih = yf.mean(); kappa = pih * (1 - pih)
    worst = max(abs(C[i, j] - kappa * u[i] * u[j]) for i in range(4) for j in range(i + 1, 4))
    record("b1 Cov(r_i,r_j) = kappa u_i u_j on independent pairs", "max abs error", worst, 1e-3, worst < 1e-3)
    dep_gap = abs(C[0, 4] - kappa * u[0] * u[4])
    record("b2 dependent pair departs from the identity", "abs gap", dep_gap, 0.01, dep_gap > 0.01)
    A = R[:, :4] - 0.5
    T = np.mean(A[:, 0] * A[:, 1] * A[:, 2])
    T_model = kappa * (1 - 2 * pih) * u[0] * u[1] * u[2]
    record("b3 third cross-moment = kappa(1-2pi)u_i u_j u_k (mutual CI)", "abs error", abs(T - T_model), 2e-4,
           abs(T - T_model) < 2e-4)
    w = np.sqrt(kappa) * u
    tau = T / (w[0] * w[1] * w[2])
    kappa_hat = 1 / (tau ** 2 + 4)
    pi_hat = 0.5 * (1 - np.sqrt(max(0.0, 1 - 4 * kappa_hat)))
    record("b4 kappa and pi (up to swap) from third moments", "|pi_hat - pi|", abs(pi_hat - pih), 0.02,
           abs(pi_hat - pih) < 0.02)
    SUMMARY["b_moments"] = dict(max_abs_error_independent=worst, dependent_pair_gap=dep_gap,
                                third_moment=[T, T_model], pi_hat=pi_hat, pi=pih)
    print(f"   (b) {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# (c) K_{2,2}: magnitudes across members not identified; three members identify them
# ---------------------------------------------------------------------------
def check_c():
    t0 = time.time()
    rng = np.random.default_rng(33)
    pi = 0.3; kappa = pi * (1 - pi); c = 1.25
    uA = np.array([0.30, 0.20]); uB = np.array([-0.25, 0.15])
    uA2 = c * uA; uB2 = uB / c
    gap = np.abs(kappa * np.outer(uA, uB) - kappa * np.outer(uA2, uB2)).max()
    record("c1 K22 population cross covariances identical", "max |C - C'|", gap, 1e-15, gap < 1e-15)
    n = 400_000
    Z1, _ = simulate_members(rng, n, pi, [list(uA), list(uB)])
    Z2, _ = simulate_members(rng, n, pi, [list(uA2), list(uB2)])
    C1 = emp_cov(mid_ranks(Z1)); C2 = emp_cov(mid_ranks(Z2))
    emp_gap = np.abs(C1[:2, 2:] - C2[:2, 2:]).max()
    record("c2 K22 simulated cross covariances agree", "max |C1 - C2|", emp_gap, 0.003, emp_gap < 0.003)
    r1 = abs(uA[0]) / abs(uB[0]); r2 = abs(uA2[0]) / abs(uB2[0])
    E = edges_of([0, 0, 1, 1, 2])
    Z1c, _ = simulate_members(np.random.default_rng(34), n, pi, [list(uA), list(uB), [0.20]])
    Z2c, _ = simulate_members(np.random.default_rng(35), n, pi, [list(uA2), list(uB2), [0.20]])
    w1 = synchronize(emp_cov(mid_ranks(Z1c)), E).u
    w2 = synchronize(emp_cov(mid_ranks(Z2c)), E).u
    e1 = abs(abs(w1[0]) / abs(w1[2]) - r1) / r1; e2 = abs(abs(w2[0]) / abs(w2[2]) - r2) / r2
    record("c3 three members recover |uA1|/|uB1| (1.20 vs 1.875), core.synchronize", "max rel error",
           max(e1, e2), 0.05, max(e1, e2) < 0.05)
    SUMMARY["c_K22"] = dict(true_ratios=[r1, r2], rel_errors=[e1, e2], simulated_cross_cov_gap=emp_gap)
    print(f"   (c) {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# (d) sampling error of the rank covariance and recovery (Proposition th:prop-finite)
# ---------------------------------------------------------------------------
def check_d():
    t0 = time.time()
    rng = np.random.default_rng(44)
    members = [[0.35, 0.25], [-0.30, -0.20], [0.30, -0.15]]
    u = np.array([x for mm in members for x in mm]); K = len(u)
    E = edges_of(np.repeat(np.arange(3), 2)); m = len(E)
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    delta = 0.05
    rows, prob_rows, ref = [], [], {}
    det_sign_viol = det_mag_viol = det_sign_n = det_mag_n = 0
    for pi in (0.5, 0.1):
        # population covariance of all pairs (edges and dependent pairs) and influence variances
        Zr, _ = simulate_members(np.random.default_rng(440 + int(100 * pi)), 2_000_000, pi, members, rho=0.6)
        Cref, Vref = influence_variance(mid_ranks(Zr))
        kappa = pi * (1 - pi)
        Cpop = Cref.copy()
        for i, j in E:                         # edges: exact model value
            Cpop[i, j] = Cpop[j, i] = kappa * u[i] * u[j]
        absC = np.array([abs(Cpop[i, j]) for i, j in E])
        vE = np.array([Vref[i, j] for i, j in E])
        ref[pi] = dict(v_edges=vE.tolist(), c_min=float(absC.min()))
        wtrue = np.sqrt(kappa) * u
        for n in (500, 2000, 8000, 32000, 128000):
            errs_E, cov_H, cov_B, sign_ok, magerr = [], [], [], [], []
            epsB = np.array([eps_bernstein(n, v, K, m, delta) for v in vE])
            for rep in range(100):
                Z, _ = simulate_members(rng, n, pi, members, rho=0.6)
                C = emp_cov(mid_ranks(Z))
                eA = max(abs(C[i, j] - Cpop[i, j]) for i, j in pairs)      # all pairs
                eEv = np.array([abs(C[i, j] - Cpop[i, j]) for i, j in E])
                errs_E.append(eEv.max())
                cov_H.append(eA <= eps_hoeffding(n, K, delta))
                cov_B.append(bool(np.all(eEv <= epsB)))
                s = synchronize(C, E)
                rel = s.signs * s.signs[0] == np.sign(u) * np.sign(u[0])
                sign_ok.append(bool(rel.all()))
                me = np.max(np.abs(np.abs(s.u) / np.abs(wtrue) - 1))
                magerr.append(me)
                if np.all(eEv < absC):                 # deterministic step on the realised event
                    det_sign_n += 1
                    det_sign_viol += int(not rel.all())
                rho = np.max(eEv / absC)
                if rho <= 0.25:
                    det_mag_n += 1
                    det_mag_viol += int(me > 13 * rho / 3 + 1e-12)
            cond = bool(np.all(epsB < absC))
            rows.append(dict(pi=pi, n=n, eps_hoeffding=eps_hoeffding(n, K, delta), eps_bernstein_max=float(epsB.max()),
                             c_min=float(absC.min()), err_edges_median=float(np.median(errs_E)),
                             err_edges_q95=float(np.quantile(errs_E, 0.95)),
                             coverage_hoeffding_all_pairs=float(np.mean(cov_H)),
                             coverage_bernstein_edges=float(np.mean(cov_B)),
                             sign_exact_rate=float(np.mean(sign_ok)), mag_relerr_median=float(np.median(magerr)),
                             bernstein_sign_condition=cond))
            if cond:
                prob_rows.append(rows[-1]["sign_exact_rate"])
    covH = min(r["coverage_hoeffding_all_pairs"] for r in rows)
    covB = min(r["coverage_bernstein_edges"] for r in rows)
    record("d1 coverage of distribution-free bound, all pairs (bug fixed)", "min coverage", covH, 0.95, covH >= 0.95)
    record("d2 coverage of variance-sensitive bound, edges", "min coverage", covB, 0.95, covB >= 0.95)
    pr = min(prob_rows) if prob_rows else np.nan
    record("d3 signs exact w.p. >= 1-delta wherever the variance-sensitive condition holds", "min exact rate",
           pr, 0.95, bool(prob_rows) and pr >= 0.95)
    record("d4 deterministic step: edge errors < |C_e| => exact signs", "violations", det_sign_viol, 0, det_sign_viol == 0)
    record("d5 deterministic step: rho <= 1/4 => magnitude error <= 13 rho/3", "violations", det_mag_viol, 0,
           det_mag_viol == 0)
    Kw, mw, dw = 6, 12, 0.05
    worked = dict(
        n_hoeffding_cmin_1_16=n_hoeffding(1 / 16, Kw, dw),
        n_hoeffding_auc75_pi02=n_hoeffding(0.2 * 0.8 * 0.25 ** 2, Kw, dw),
        eps_hoeffding_20000=eps_hoeffding(20000, Kw, dw),
        n_bernstein_auc75_pi02=n_bernstein(0.01, 1 / 144, Kw, mw, dw),
        n_bernstein_auc75_pi01=n_bernstein(0.1 * 0.9 * 0.25 ** 2, 1 / 144, Kw, mw, dw),
        eps_bernstein_20000=eps_bernstein(20000, 1 / 144, Kw, mw, dw),
        n_bernstein_rho_quarter_auc75_pi02=n_bernstein(0.0025, 1 / 144, Kw, mw, dw),
    )
    print("   worked values:", {k: round(v, 5) for k, v in worked.items()})
    ok = worked["eps_hoeffding_20000"] > 1 / 16 and worked["n_hoeffding_cmin_1_16"] > 43000
    record("d6 distribution-free bound uninformative at n=20,000 (eps > 1/16 > any c_min)", "eps_n",
           worked["eps_hoeffding_20000"], 1 / 16, ok)
    vex = []
    for pi_, us in [(0.2, [0.25, 0.25]), (0.5, [0.25, -0.25]), (0.1, [0.35, 0.2]), (0.2, [0.45, 0.45])]:
        Zv, _ = simulate_members(np.random.default_rng(4400), 1_000_000, pi_, [[us[0]], [us[1]]])
        vex.append(influence_variance(mid_ranks(Zv))[1][0, 1])
    print("   v_ij in binormal CI examples:", np.round(vex, 5), " 1/144 =", round(1 / 144, 5))
    SUMMARY["d_finite_sample"] = dict(grid=rows, reference=ref, worked_values=worked, v_examples=vex,
                                      deterministic_cases=dict(sign=det_sign_n, magnitude=det_mag_n))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for pi, mk, col in ((0.5, "o", "C0"), (0.1, "s", "C1")):
        rr = [r for r in rows if r["pi"] == pi]
        ns = [r["n"] for r in rr]
        axes[0].loglog(ns, [r["err_edges_q95"] for r in rr], mk + ":", color=col, label=f"observed (95th pct.), $\\pi$={pi}")
        axes[0].loglog(ns, [r["eps_bernstein_max"] for r in rr], mk + "-", color=col, mfc="none",
                       label=f"variance-sensitive bound, $\\pi$={pi}")
        axes[0].axhline(rr[0]["c_min"], color=col, lw=0.7, ls="--")
        axes[1].semilogx(ns, [r["sign_exact_rate"] for r in rr], mk + "-", color=col, label=f"$\\pi$={pi}")
    axes[0].loglog(ns, [eps_hoeffding(n, K, 0.05) for n in ns], "k-", lw=1.2, label="distribution-free bound")
    axes[0].set_xlabel("unlabeled flows $n$"); axes[0].set_ylabel("largest edge error of $\\hat C$")
    axes[0].set_ylim(3e-4, 30); axes[0].set_yticks([1e-3, 1e-2, 1e-1, 1]); axes[0].legend(fontsize=5.5, loc="upper right", ncol=2); axes[1].set_xlabel("unlabeled flows $n$")
    axes[1].set_ylabel("share with all relative signs exact"); axes[1].set_ylim(0, 1.05); axes[1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf",):
        fig.savefig(os.path.join(OUT, f"fig_finite_sample.{ext}"), dpi=200)
    plt.close(fig)
    print(f"   (d) {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# (e) Gaussian fusion
# ---------------------------------------------------------------------------
def check_e():
    t0 = time.time()
    rng = np.random.default_rng(55)
    s = np.array([1, 1, -1, -1, -1.0]); delta = np.array([1.0, 0.6, 1.2, 0.9, 0.5])
    sigma = np.array([1.0, 0.8, 1.5, 1.0, 0.7]); mu = np.array([0.3, -0.2, 0.0, 1.0, 0.5])
    K = len(s)

    def Delta(w, s=s, delta=delta, sigma=sigma):
        return (w * s * delta).sum() / np.sqrt((w ** 2 * sigma ** 2).sum())
    n = 200_000; worst = 0.0
    for _ in range(12):
        w = rng.normal(size=K)
        z1 = rng.normal(mu + s * delta, sigma, size=(n, K)) @ w
        z0 = rng.normal(mu, sigma, size=(n, K)) @ w
        auc = auc_ties(np.r_[z1, z0], np.r_[np.ones(n), np.zeros(n)])
        worst = max(worst, abs(auc - stats.norm.cdf(Delta(w) / np.sqrt(2))))
    record("e1 AUC = Phi(Delta/sqrt2)", "max abs error", worst, 0.004, worst < 0.004)
    best = max(-optimize.minimize(lambda w: -Delta(w), rng.normal(size=K)).fun for _ in range(10))
    form = np.sqrt((delta ** 2 / sigma ** 2).sum())
    record("e2 signed optimum", "|numeric - formula|", abs(best - form), 1e-5, abs(best - form) < 1e-5)

    def nonneg_opt(s_, d_, g_):
        vals = [-optimize.minimize(lambda v: -Delta(v ** 2 + 1e-12, s_, d_, g_), rng.normal(size=K)).fun
                for _ in range(20)]
        vals += [Delta(np.eye(K)[k], s_, d_, g_) for k in range(K)]
        return max(vals)
    nn = nonneg_opt(s, delta, sigma); form_nn = np.sqrt(((delta ** 2 / sigma ** 2)[s > 0]).sum())
    record("e3 non-negative optimum with oriented scorers", "|numeric - formula|", abs(nn - form_nn), 1e-4,
           abs(nn - form_nn) < 1e-4)
    nn2 = nonneg_opt(-np.ones(K), delta, sigma); form2 = -np.min(delta / sigma)
    record("e4 non-negative optimum, all inverted", "|numeric - formula|", abs(nn2 - form2), 1e-4, abs(nn2 - form2) < 1e-4)
    d_nat = Delta(np.ones(K))
    record("e5 equal weights negative iff inverted mass larger", "Delta(1)", d_nat, 0.0,
           (d_nat < 0) == (delta[s < 0].sum() > delta[s > 0].sum()))
    w_star = s * delta / sigma ** 2
    record("e6 Delta^2 is maximised by -w* too", "Delta(-w*)", Delta(-w_star), 0.0, Delta(-w_star) < 0)
    SUMMARY["e_fusion"] = dict(auc_formula_max_err=worst, signed_opt=[best, form], nonneg_opt=[nn, form_nn],
                               all_inverted_opt=[nn2, form2], native_delta=d_nat)
    print(f"   (e) {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# (f) label cost of signs: upper bound, Le Cam lower bound, union over K detectors
# ---------------------------------------------------------------------------
def probe_sign_errors(rng, reps, b, pi, us):
    """Probe Mann-Whitney sign rule for independent binormal scorers sharing one probe;
    returns a (reps x len(us)) boolean error matrix and min(n0, n1)."""
    y = rng.random((reps, b)) < pi
    n1 = y.sum(1); n0 = b - n1
    errs = []
    for u in us:
        z = np.sign(u) * binormal_d(u) * y + rng.normal(size=(reps, b))
        r = stats.rankdata(z, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            auc = ((r * y).sum(1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
        ok = (n1 > 0) & (n0 > 0) & (np.sign(auc - 0.5) == np.sign(u))
        errs.append(~ok)
    return np.column_stack(errs), np.minimum(n0, n1)


def kl_bern(a, b):
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def check_f():
    t0 = time.time()
    rng = np.random.default_rng(66)
    reps = 4000
    rows = []; viol = 0
    for pi in (0.05, 0.2, 0.5):
        for u in (0.1, 0.2, 0.3):
            for b in [10, 20, 50, 100, 200, 500, 1000]:
                err, k = probe_sign_errors(rng, reps, b, pi, [u])
                emp = err[:, 0].mean(); bnd = np.exp(-2 * k * u ** 2).mean()
                se = np.sqrt(emp * (1 - emp) / reps) + 1e-12
                viol += int(emp > bnd + 3 * se)
                p = min(pi, 1 - pi)
                rows.append(dict(pi=pi, u=u, b=b, error=float(emp), bound=float(bnd),
                                 sufficient_budget_eps05=float(2 * np.log(4 / 0.05) / (p * u ** 2))))
    record("f1 sign error <= E exp(-2 min(n0,n1) u^2)", "violations (3 s.e.)", viol, 0, viol == 0)
    worst = max([r["error"] for r in rows if r["b"] >= r["sufficient_budget_eps05"]] + [0.0])
    record("f2 error <= 0.05 once b >= 2 log(4/eps)/(p u^2)", "max error", worst, 0.05, worst <= 0.05)
    # Le Cam construction: X in {0,1} w.p. 1/2, eta_+(1) = p + d, eta_+(0) = p - d, eta_- swapped,
    # d = 4p(1-p)u; f(x) = x has utility +u under P+ and -u under P-, same marginal and prevalence.
    worst_ratio, util_err = 0.0, 0.0
    for p in (0.01, 0.05, 0.2, 0.5):
        for u in (0.02, 0.05, 0.1, 0.125):
            d = 4 * p * (1 - p) * u
            q1 = 0.5 * (p + d) / p; q0 = 0.5 * (1 - p - d) / (1 - p)
            util_err = max(util_err, abs(0.5 * (q1 - q0) - u))
            KL1 = 0.5 * kl_bern(p + d, p - d) + 0.5 * kl_bern(p - d, p + d)
            worst_ratio = max(worst_ratio, KL1 / (128 / 3 * p * (1 - p) * u ** 2))
    record("f3 two-point construction has utility +-u", "max |u_f - u|", util_err, 1e-12, util_err < 1e-12)
    record("f4 KL per labeled flow <= (128/3) p(1-p) u^2", "max KL / bound", worst_ratio, 1.0, worst_ratio <= 1.0)
    lb_rows = []; lb_viol = 0
    for p, u in ((0.05, 0.1), (0.2, 0.1), (0.5, 0.05)):
        d = 4 * p * (1 - p) * u
        KL1 = 0.5 * kl_bern(p + d, p - d) + 0.5 * kl_bern(p - d, p + d)
        la, lb_ = np.log((p + d) / (p - d)), np.log((1 - p - d) / (1 - p + d))
        for b in (20, 100, 500, 2000):
            sums = 0.0
            for sgn in (+1, -1):
                x = rng.random((20000, b)) < 0.5
                y = rng.random((20000, b)) < np.where(x, p + sgn * d, p - sgn * d)
                llr = (np.where(x & y, la, 0) + np.where(x & ~y, lb_, 0)
                       + np.where(~x & y, -la, 0) + np.where(~x & ~y, -lb_, 0)).sum(1)
                guess = np.where(llr > 0, 1, np.where(llr < 0, -1, rng.choice([-1, 1], size=llr.shape)))
                sums += np.mean(guess != sgn)
            lower = 0.5 * np.exp(-b * KL1)
            lb_viol += int(sums < lower - 3 * np.sqrt(0.5 / 20000))
            lb_rows.append(dict(p=p, u=u, b=b, min_error_sum=float(sums), lower_bound=float(lower)))
    record("f5 likelihood-ratio test: P+(err)+P-(err) >= exp(-b KL)/2", "violations (3 s.e.)", lb_viol, 0, lb_viol == 0)
    us = [0.3, -0.25, 0.2, -0.15, 0.12, 0.1]; uviol = 0; urows = []
    for pi in (0.1, 0.5):
        for b in (50, 200, 500, 1000, 3000):
            err, k = probe_sign_errors(rng, 3000, b, pi, us)
            any_err = err.any(1).mean()
            bound = np.mean(np.minimum(1, sum(np.exp(-2 * k * uu ** 2) for uu in us)))
            uviol += int(any_err > bound + 3 * (np.sqrt(any_err * (1 - any_err) / 3000) + 1e-12))
            urows.append(dict(pi=pi, b=b, any_error=float(any_err), union_bound=float(bound),
                              single_weakest_error=float(err[:, -1].mean())))
    record("f6 all K signs: P(any wrong) <= sum_i exp(-2 k u_i^2)", "violations (3 s.e.)", uviol, 0, uviol == 0)
    SUMMARY["f_sign_cost"] = dict(upper=rows, lecam=lb_rows, union=urows)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, pi in zip(axes, (0.05, 0.2, 0.5)):
        for u, c in zip((0.1, 0.2, 0.3), ("C0", "C1", "C2")):
            rr = [x for x in rows if x["pi"] == pi and x["u"] == u]
            ax.semilogx([x["b"] for x in rr], [x["error"] for x in rr], "o-", color=c, ms=3, label=f"$u_f$={u}")
            ax.semilogx([x["b"] for x in rr], [x["bound"] for x in rr], "--", color=c, lw=0.9)
        ax.set_title(f"$\\pi$ = {pi}", fontsize=8); ax.set_xlabel("probe size $b$")
    axes[0].set_ylabel("P(sign wrong)"); axes[0].legend(fontsize=6)
    fig.tight_layout()
    for ext in ("pdf",):
        fig.savefig(os.path.join(OUT, f"fig_sign_bound.{ext}"), dpi=200)
    plt.close(fig)
    print(f"   (f) {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# (g) origin of inversion; zero-label scores
# ---------------------------------------------------------------------------
def check_g():
    t0 = time.time()
    rng = np.random.default_rng(77)
    eta = lambda x: 1 / (1 + np.exp(-x))
    n = 1_000_000
    out = {}
    scorers = {"eta_S": eta, "floor(4 eta_S) (ties)": lambda x: np.floor(4 * eta(x)),
               "sin(3x) (not monotone)": lambda x: np.sin(3 * x),
               "2x-(x-0.5)^2 (extrapolates)": lambda x: 2 * x - (x - 0.5) ** 2}
    for tname, (m, sd) in {"target N(0,1.5)": (0.0, 1.5), "target N(2.5,0.7)": (2.5, 0.7)}.items():
        x = rng.normal(m, sd, n)
        y = rng.random(n) < eta(x)
        xp = rng.normal(m, sd, 2_000_000)
        ep = eta(xp)
        pi = ep.mean()                                   # population prevalence on the target
        for sname, f in scorers.items():
            auc = auc_ties(f(x), y)
            # E[sgn(z(X)-z(X'))(eta(X)-eta(X'))] = 4 E[eta(X)(F_mid(z(X)) - 1/2)] (V-statistic via mid-ranks)
            formula = 4 * np.mean(ep * (mid_ranks(f(xp)) - 0.5)) / (4 * pi * (1 - pi))
            out[f"{tname} | {sname}"] = dict(auc_minus_half=auc - 0.5, formula=formula)
    worst = max(abs(v["auc_minus_half"] - v["formula"]) for v in out.values())
    record("g1 covariate-shift identity for any scorer (4 scorers x 2 targets)", "max abs error", worst, 0.004, worst < 0.004)
    mono = [v["auc_minus_half"] for k, v in out.items() if "eta_S" in k]
    record("g2 monotone transforms of eta_S keep AUC >= 1/2", "min AUC - 1/2", min(mono), 0.0, min(mono) >= 0)
    ext = out["target N(2.5,0.7) | 2x-(x-0.5)^2 (extrapolates)"]["auc_minus_half"]
    record("g3 extrapolation inverts a scorer under pure covariate shift", "AUC - 1/2", ext, 0.0, ext < 0)
    x = rng.normal(0.0, 1.5, n); flip = x > 0.5
    y = rng.random(n) < np.where(flip, 1 - eta(x), eta(x))
    auc_region = auc_ties(eta(x[flip]), y[flip])
    record("g4 concept shift on a region inverts eta_S there", "AUC on region", auc_region, 0.5, auc_region < 0.5)

    def draw(nn, pi_):
        yy = rng.random(nn) < pi_
        return np.where(yy, rng.normal(1.0, 1.0, nn), rng.normal(0.0, 1.3, nn)), yy
    sc = lambda xx: np.sin(xx) + 0.3 * xx
    xa, ya = draw(n, 0.5); xb, yb = draw(n, 0.05)
    a1, a2 = auc_ties(sc(xa), ya), auc_ties(sc(xb), yb)
    record("g5 label shift leaves AUC unchanged", "|AUC(.5) - AUC(.05)|", abs(a1 - a2), 0.005, abs(a1 - a2) < 0.005)
    from sklearn.ensemble import IsolationForest
    res = {}
    for name, pi_att, spread in (("attacks rare and scattered", 0.05, 4.0), ("attacks dense and common", 0.6, 0.3)):
        N = 20000
        yy = rng.random(N) < pi_att
        X = np.where(yy[:, None], rng.normal(2.0, spread, (N, 4)), rng.normal(0.0, 1.0, (N, 4)))
        s_ = -IsolationForest(n_estimators=100, random_state=0).fit(X).score_samples(X)
        res[name] = dict(auc=auc_ties(s_, yy), auc_reversed=auc_ties(s_, ~yy))
    gap = max(abs(v["auc"] + v["auc_reversed"] - 1) for v in res.values())
    record("g6 zero-label detector: label reversal maps its AUC to 1-AUC", "max |AUC + AUC_rev - 1|", gap, 1e-12, gap < 1e-12)
    both = res["attacks rare and scattered"]["auc"] > 0.5 > res["attacks dense and common"]["auc"]
    record("g7 one anomaly detector type: oriented on one newcomer, inverted on another", "AUC (dense attacks)",
           res["attacks dense and common"]["auc"], 0.5, both)
    SUMMARY["g_origin"] = dict(covariate_shift=out, concept_shift_region_auc=auc_region, label_shift=[a1, a2],
                               isolation_forest=res)
    print(f"   (g) {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# (h) fit index, the K_{m1,m2} fact and the certification rule of src/diagnostics.py
# ---------------------------------------------------------------------------
def phi_of(C, E):
    s = synchronize(C, E)
    q = np.array([s.u[i] * s.u[j] for i, j in E]); c = np.array([C[i, j] for i, j in E])
    return float((c @ q) ** 2 / ((c @ c) * (q @ q)))


def check_h():
    t0 = time.time()
    rng = np.random.default_rng(88)
    vals = []
    for _ in range(2000):
        K = int(rng.integers(3, 9))
        C = rng.normal(size=(K, K)); C = (C + C.T) / 2
        E = edges_of(rng.integers(0, 3, K))
        if len(E) < 3:
            continue
        s = synchronize(C, E)
        q = np.array([s.u[i] * s.u[j] for i, j in E]); c = np.array([C[i, j] for i, j in E])
        if (q @ q) > 0:
            vals.append((c @ q) ** 2 / ((c @ c) * (q @ q)))
    vals = np.array(vals)
    record("h1 fit index lies in [0,1] (random matrices, core.synchronize)", "min", vals.min(), 0,
           (vals >= -1e-12).all() and (vals <= 1 + 1e-12).all())
    u = np.array([0.3, -0.2, 0.25, 0.1, -0.3, 0.2]); groups = np.repeat(np.arange(3), 2)
    E = edges_of(groups)
    f = phi_of(0.21 * np.outer(u, u), E)
    record("h2 fit index = 1 at the population level", "phi", f, 1.0, abs(f - 1) < 1e-12)
    worst = 0.0; minphi = {}
    for (m1, m2) in ((2, 2), (2, 3), (3, 3)):
        Eb = edges_of([0] * m1 + [1] * m2); mn = 1.0
        for _ in range(2000):
            B = np.outer(rng.choice([-1, 1], m1), rng.choice([-1, 1], m2)) * (rng.random((m1, m2)) + 1e-3)
            C = np.eye(m1 + m2); C[:m1, m1:] = B; C[m1:, :m1] = B.T
            S = np.linalg.svd(B, compute_uv=False)
            ph = phi_of(C, Eb)
            worst = max(worst, abs(ph - S[0] ** 2 / (S ** 2).sum()))
            mn = min(mn, ph)
        minphi[f"K{m1}{m2}"] = mn
    record("h3 balanced K_{m1,m2}: phi = sigma1^2/sum sigma^2 (core.synchronize)", "max abs error", worst, 1e-10, worst < 1e-10)
    ok = minphi["K22"] >= 0.5 and minphi["K23"] >= 0.5 and minphi["K33"] >= 1 / 3
    record("h4 phi >= 1/min(m1,m2) on balanced blocks (>= 1/2 on K22)", "min phi on K22", minphi["K22"], 0.5, ok)
    agree = total = cert = 0
    groups = {"a1": 0, "a2": 0, "b1": 1, "b2": 1}
    for t in range(150):
        Lw = rng.normal(size=(4, 2)) * np.array([1.0, rng.uniform(0, 1.2)])
        Sig = Lw @ Lw.T + np.diag(rng.uniform(0.3, 1.0, 4))
        R = mid_ranks(rng.multivariate_normal(np.zeros(4), Sig, size=3000))
        d = diagnose(R, list(groups), groups, n_boot=40, seed=t, use_tetrad=True, rel_tol=0.25)
        if d["status"] in ("not_certifiable_signal", "not_certifiable_structure"):
            continue
        C = emp_cov(R)
        x = C[0, 2] * C[1, 3]; y = C[0, 3] * C[1, 2]
        pred = x * y > 0 and 7 / 9 <= abs(x / y) <= 9 / 7
        good = (pred == (d["status"] == "certified")) and not (x * y > 0 and d["phi"] < 0.5)
        agree += int(good); total += 1; cert += int(d["status"] == "certified")
    record("h5 K22 (src/diagnostics): certified <=> balanced 4-cycle and diagonal-product ratio in [7/9,9/7]",
           "agreement rate", agree / max(total, 1), 1.0, total > 50 and agree == total)
    tri_neg = sum(0.21 * u[i] * u[j] * 0.21 * u[j] * u[k] * 0.21 * u[k] * u[i] < 0
                  for i in range(6) for j in range(i + 1, 6) for k in range(j + 1, 6)
                  if len({groups_ for groups_ in (i // 2, j // 2, k // 2)}) == 3)
    record("h6 no frustrated triangle under the model", "count", tri_neg, 0, tri_neg == 0)
    SUMMARY["h_fit_index"] = dict(min=float(vals.min()), max=float(vals.max()), population_phi=f, min_phi_balanced=minphi,
                                  k22_certification=dict(cases=total, certified=cert, agreement=agree))
    print(f"   (h) {time.time()-t0:.1f}s")


def main():
    t = time.time()
    for chk in (check_a, check_b, check_c, check_d, check_e, check_f, check_g, check_h):
        chk()
    with open(os.path.join(OUT, "checks.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(CHECKS[0].keys()))
        wr.writeheader(); wr.writerows(CHECKS)
    SUMMARY["all_passed"] = all(c["passed"] for c in CHECKS)
    SUMMARY["n_checks"] = len(CHECKS)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(SUMMARY, fh, indent=1, default=conv)
    print(f"all passed: {SUMMARY['all_passed']}  ({len(CHECKS)} checks, {time.time()-t:.0f}s)")
    return 0 if SUMMARY["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
