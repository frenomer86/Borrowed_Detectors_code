"""Data-driven discovery of the dependence mask.

When the newcomer cannot declare which scorers share training data, architecture or
preprocessing, the procedure starts from the complete graph (every scorer its own group)
and removes, one at a time, the edge whose rank covariance exceeds the rank-one fit by the
largest standardised margin, refitting after each removal.  It stops as soon as the
diagnostics of the rank-one structure pass (no frustrated triangle, the bootstrap max-|t|
tetrad test does not reject, fit index at least phi_min), or when every remaining
candidate removal would disconnect the graph or make it bipartite (Theorem th:ident: a
disconnected graph loses relative signs, a bipartite one loses magnitude ratios).

Standard errors come from a nonparametric bootstrap over unlabelled rows with the rank
scores held fixed.  Dependence through shared errors adds positive within-class covariance,
so only positive residuals are candidates for removal.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from core import _is_bipartite, _UF, rank_cov, synchronize


# --------------------------------------------------------------------------- bootstrap
def boot_covs(R: np.ndarray, B: int = 200, seed: int = 0) -> np.ndarray:
    """B bootstrap replicates of the rank covariance (rows resampled, ranks held fixed)."""
    rng = np.random.default_rng(seed)
    n, K = R.shape
    out = np.empty((B, K, K))
    for b in range(B):
        out[b] = rank_cov(R[rng.integers(0, n, n)])
    return out


def _lsq_residual(C, u, E):
    a = np.array([u[i] * u[j] for i, j in E])
    c = np.array([C[i, j] for i, j in E])
    aa = float(np.sum(a ** 2))
    cstar = float(np.sum(c * a) / aa) if aa > 1e-15 else 0.0
    return c - cstar * a


# --------------------------------------------------------------------------- tetrads
def tetrads(E, K):
    """All tetrads C_ab C_cd - C_ac C_bd whose four entries are edges of E.
    Returned as an int array of rows (a, b, c, d, e, f, g, h) meaning C_ab C_cd - C_ef C_gh."""
    Es = {frozenset(e) for e in E}
    out = []
    for i, j, k, l in itertools.combinations(range(K), 4):
        ms = [((i, j), (k, l)), ((i, k), (j, l)), ((i, l), (j, k))]
        ok = [all(frozenset(p) in Es for p in m) for m in ms]
        for x, y in itertools.combinations(range(3), 2):
            if ok[x] and ok[y]:
                (p, q), (r, s) = ms[x], ms[y]
                out.append((*p, *q, *r, *s))
    return np.array(out, dtype=int).reshape(-1, 8)


def _tet_values(C, T):
    # C may be (K,K) or (B,K,K)
    if C.ndim == 2:
        C = C[None]
    v = C[:, T[:, 0], T[:, 1]] * C[:, T[:, 2], T[:, 3]] - C[:, T[:, 4], T[:, 5]] * C[:, T[:, 6], T[:, 7]]
    return v


def tetrad_test(C, covs, E, max_tetrads=5000, seed=0):
    """Bootstrap max-|t| test of H0: every tetrad on E vanishes.  Returns (p, stat, n_tetrads);
    p is None when no tetrad is available."""
    K = C.shape[0]
    T = tetrads(E, K)
    if len(T) == 0:
        return None, None, 0
    if len(T) > max_tetrads:
        T = T[np.random.default_rng(seed).choice(len(T), max_tetrads, replace=False)]
    t0 = _tet_values(C, T)[0]
    tb = _tet_values(covs, T)
    se = tb.std(axis=0) + 1e-15
    stat = float(np.max(np.abs(t0) / se))
    null = np.max(np.abs(tb - t0[None]) / se[None], axis=1)
    p = float((1 + np.sum(null >= stat)) / (len(null) + 1))
    return p, stat, len(T)


# --------------------------------------------------------------------------- graph checks
def _connected_nonbipartite(E, K):
    if not E:
        return False
    uf = _UF(K)
    for i, j in E:
        uf.union(i, j)
    if len({uf.find(i) for i in range(K)}) != 1:
        return False
    adj = {i: set() for i in range(K)}
    for i, j in E:
        adj[i].add(j)
        adj[j].add(i)
    bip, _ = _is_bipartite(list(range(K)), adj)
    return not bip


def diagnose(C, covs, E, alpha=0.05, phi_min=0.9, rule="tetrad"):
    """rule='tetrad': frustration zero, bootstrap tetrad test not rejecting at alpha, phi >= phi_min.
    rule='effect': frustration zero and phi >= phi_min (no significance test; with tens of thousands
    of unlabelled flows the exact null of vanishing tetrads is rejected for every real coalition)."""
    sync = synchronize(C, E)
    p, stat, nt = tetrad_test(C, covs, E)
    fr = sync.frustration
    ok_t = (p is None or p >= alpha) if rule == "tetrad" else True
    passed = ((fr is None or fr == 0.0) and ok_t
              and (sync.phi is not None and sync.phi >= phi_min))
    return sync, dict(phi=sync.phi, frustration=fr, tetrad_p=p, tetrad_stat=stat, n_tetrads=nt, passed=passed)


# --------------------------------------------------------------------------- discovery
def discover_mask(R: np.ndarray, alpha: float = 0.05, phi_min: float = 0.9, B: int = 200, seed: int = 0,
                  E0=None, covs=None, rule: str = "tetrad"):
    """Greedy edge removal.  R: n x K rank-uniform scores on the unlabelled sample.

    Returns dict(E, removed, trace, stop, seconds, sync, diag)."""
    t0 = time.time()
    K = R.shape[1]
    C = rank_cov(R)
    covs = boot_covs(R, B=B, seed=seed) if covs is None else covs
    se = covs.std(axis=0) + 1e-15
    E = list(E0) if E0 is not None else list(itertools.combinations(range(K), 2))
    removed, trace = [], []
    stop = "passed"
    while True:
        sync, dg = diagnose(C, covs, E, alpha, phi_min, rule)
        trace.append(dict(n_edges=len(E), **{k: v for k, v in dg.items()}))
        if dg["passed"]:
            break
        res = _lsq_residual(C, sync.u, E)
        z = np.array([res[t] / se[i, j] for t, (i, j) in enumerate(E)])
        order = [t for t in np.argsort(-z) if z[t] > 0]
        chosen = None
        for t in order:
            cand = E[:t] + E[t + 1:]
            if _connected_nonbipartite(cand, K):
                chosen = t
                break
        if chosen is None:
            stop = "graph constraint" if order else "no positive residual"
            break
        removed.append((E[chosen], float(z[chosen])))
        E = E[:chosen] + E[chosen + 1:]
    sync, dg = diagnose(C, covs, E, alpha, phi_min, rule)
    return dict(E=E, removed=removed, trace=trace, stop=stop, seconds=time.time() - t0, sync=sync, diag=dg)
