"""Diagnostics of the rank-one structure assumed by the unlabelled synchronisation.

diagnose(Ru, members, groups, ...) works on rank scores of the member scorers on the
newcomer's unlabelled sample (r in [0,1] or any affine transform such as sqrt(12)(r-1/2);
every quantity below is invariant to a common affine change).  It returns

  phi            fit index (squared cosine between the edge covariances and the fitted
                 rank-one products), None when the edge set is acyclic (the data cannot
                 contradict a rank-one model there) or when there is no detectable signal
  frustration    share of triangles of G with a negative covariance product, None without triangles
  tetrad_W, tetrad_df, tetrad_p
                 Wald statistic of the vanishing-tetrad hypothesis with a bootstrap covariance,
                 None when no tetrad exists (reported only: at |U| in the thousands it rejects
                 almost always); tetrad_rel is the root-mean-square tetrad divided by the mean
                 absolute product it compares, an effect size that does not grow with n
  n_triangles, n_tetrads, n_edges, cyclic, signal_z
  status         'not_certifiable_structure' (no edge, or acyclic edge set),
                 'not_certifiable_signal'    (no edge covariance distinguishable from zero at level
                                              signal_level, Bonferroni over edges, bootstrap SE),
                 'rejected'                  (phi < phi0, or frustration > fr_max when defined, or
                                              tetrad_rel > rel_tol when defined),
                 'certified'                 otherwise.
The certification rule is the single rule used everywhere in the study (VANE gate, diagnostics
experiments): fit index defined and >= 0.5, frustration <= 0.1 when defined, relative tetrad size
<= 0.25 when defined.  For a complete bipartite component (two members) the direction is the
leading singular pair of the cross block, so phi = s1^2 / (s1^2 + s2^2) >= 1/2 identically and
two-member coalitions cannot fail the phi test.
None of these quantities uses a label, and all are unchanged when u is replaced by -u: they
test rank-one structure of the edge covariances, never the class alignment or the global sign.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import chi2

from core import edges_from_groups, rank_cov, synchronize


def _cyclic(E):
    nodes = sorted({i for e in E for i in e})
    if not nodes:
        return False
    par = {v: v for v in nodes}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    comps = len(nodes)
    for i, j in E:
        a, b = find(i), find(j)
        if a != b:
            par[a] = b
            comps -= 1
    # a forest on |V_E| vertices with c components has |V_E| - c edges
    return len(E) > len(nodes) - comps


def _triangles(E, K):
    Es = {frozenset(e) for e in E}
    return [(i, j, k) for i, j, k in itertools.combinations(range(K), 3)
            if frozenset((i, j)) in Es and frozenset((i, k)) in Es and frozenset((j, k)) in Es]


def _tetrads(E, K):
    """List of ((a,b),(c,d)) pairs of products C_a C_b - C_c C_d over quadruples whose
    four entries are all edges.  For a quadruple the three pairings are
    {ij,kl}, {ik,jl}, {il,jk}; every two valid pairings give one tetrad."""
    Es = {frozenset(e) for e in E}
    out = []
    for i, j, k, l in itertools.combinations(range(K), 4):
        pairings = [((i, j), (k, l)), ((i, k), (j, l)), ((i, l), (j, k))]
        valid = [p for p in pairings if all(frozenset(e) in Es for e in p)]
        for p, q in itertools.combinations(valid, 2):
            out.append((p, q))
    return out


def _tetrad_values(C, tets):
    return np.array([C[p[0]] * C[p[1]] - C[q[0]] * C[q[1]] for p, q in tets])


def diagnose(Ru, members, groups, n_boot=200, seed=0, phi0=0.5, fr_max=0.1, alpha=0.05,
             extra_mask=(), signal_level=0.05, use_tetrad=True, rel_tol=0.25):
    R = np.asarray(Ru, dtype=np.float64)
    if R.ndim != 2 or R.shape[1] != len(members):
        raise ValueError("Ru must be n x K with one column per member scorer")
    if not np.all(np.isfinite(R)):
        raise ValueError("Ru contains non-finite values")
    n, K = R.shape
    E = edges_from_groups(members, groups, extra_mask=extra_mask)
    out = dict(K=K, n=n, n_edges=len(E), cyclic=_cyclic(E), phi=None, frustration=None,
               n_triangles=0, n_tetrads=0, tetrad_W=None, tetrad_df=None, tetrad_p=None,
               tetrad_rel=None, signal_z=None, u=None, status=None)
    if not E:
        out["status"] = "not_certifiable_structure"
        return out
    C = rank_cov(R)
    sync = synchronize(C, E)
    out["u"] = sync.u
    tris = _triangles(E, K)
    tets = _tetrads(E, K)
    out["n_triangles"], out["n_tetrads"] = len(tris), len(tets)

    # ---- bootstrap of edge covariances and tetrads (rows resampled with replacement)
    rng = np.random.default_rng(seed)
    ce = np.array([C[i, j] for i, j in E])
    boot_e = np.empty((n_boot, len(E)))
    boot_t = np.empty((n_boot, len(tets))) if tets else None
    for b in range(n_boot):
        Cb = rank_cov(R[rng.integers(0, n, n)])
        boot_e[b] = [Cb[i, j] for i, j in E]
        if tets:
            boot_t[b] = _tetrad_values(Cb, tets)
    se_e = boot_e.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se_e > 0, np.abs(ce) / se_e, 0.0)
    out["signal_z"] = float(np.max(z)) if len(z) else 0.0
    # some edge covariance must differ from zero at level signal_level, Bonferroni over edges
    from scipy.stats import norm
    z_crit = float(norm.ppf(1 - signal_level / (2 * len(E))))
    has_signal = out["signal_z"] >= z_crit and float(np.sum(ce ** 2)) > 1e-14

    # ---- fit index (squared cosine), defined only on cyclic edge sets with signal
    if out["cyclic"] and has_signal:
        q = np.array([sync.u[i] * sync.u[j] for i, j in E])
        den = float(np.sum(ce ** 2) * np.sum(q ** 2))
        if den > 0:
            out["phi"] = float(min(1.0, (ce @ q) ** 2 / den))
    # ---- frustration
    if tris:
        neg = sum(1 for i, j, k in tris if C[i, j] * C[j, k] * C[i, k] < 0)
        out["frustration"] = neg / len(tris)
    # ---- tetrads: Wald statistic with bootstrap covariance and pseudo-inverse
    if tets:
        t_hat = _tetrad_values(C, tets)
        S = np.cov(boot_t, rowvar=False).reshape(len(tets), len(tets))
        w, V = np.linalg.eigh(S)
        keep = w > max(w.max(), 0) * 1e-8
        if keep.any():
            proj = V[:, keep].T @ t_hat
            W = float(np.sum(proj ** 2 / w[keep]))
            df = int(keep.sum())
            out["tetrad_W"], out["tetrad_df"], out["tetrad_p"] = W, df, float(chi2.sf(W, df))
        scale = np.array([0.5 * (abs(C[p[0]] * C[p[1]]) + abs(C[q[0]] * C[q[1]])) for p, q in tets])
        if scale.mean() > 0:
            out["tetrad_rel"] = float(np.sqrt(np.mean(t_hat ** 2)) / scale.mean())

    # ---- status
    if not out["cyclic"]:
        out["status"] = "not_certifiable_structure"
    elif not has_signal or out["phi"] is None:
        out["status"] = "not_certifiable_signal"
    else:
        bad = out["phi"] < phi0 or (out["frustration"] is not None and out["frustration"] > fr_max)
        if use_tetrad and out["tetrad_rel"] is not None:
            bad = bad or out["tetrad_rel"] > rel_tol
        out["status"] = "rejected" if bad else "certified"
    return out


def phi_raw(C, E):
    """Fit index without the signal check (for permutation nulls): squared cosine between the edge
    covariances and the products of the synchronised direction; None on acyclic edge sets."""
    if not E or not _cyclic(E):
        return None
    u = synchronize(C, E).u
    ce = np.array([C[i, j] for i, j in E])
    q = np.array([u[i] * u[j] for i, j in E])
    den = float(np.sum(ce ** 2) * np.sum(q ** 2))
    return None if den <= 0 else float(min(1.0, (ce @ q) ** 2 / den))
