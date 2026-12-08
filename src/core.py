"""Core estimators for VANE.

Everything here operates on scorer outputs only.  Scores are mapped to
mid-distribution ranks computed on the newcomer's unlabelled sample, so that the
class-mean difference of a rank score equals AUC - 1/2 exactly (Lemma th:rank).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

SQ12 = math.sqrt(12.0)


# --------------------------------------------------------------------------- ranks
class RankTransform:
    """Mid-distribution function estimated on a reference sample."""

    def __init__(self, ref: np.ndarray):
        self.ref = np.sort(np.asarray(ref, dtype=np.float64))
        self.n = len(self.ref)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        lo = np.searchsorted(self.ref, z, side="left")
        hi = np.searchsorted(self.ref, z, side="right")
        return (lo + hi) / (2.0 * self.n)


def rank_scores(z_ref: dict, z_apply: dict | None = None, centered=True):
    """Return dict scorer -> sqrt(12)(r - 1/2) (or r) using ranks fitted on z_ref."""
    out = {}
    src = z_apply if z_apply is not None else z_ref
    for k, v in src.items():
        r = RankTransform(z_ref[k])(v)
        out[k] = SQ12 * (r - 0.5) if centered else r
    return out


def zscores(z_ref: dict, z_apply: dict | None = None):
    out = {}
    src = z_apply if z_apply is not None else z_ref
    for k, v in src.items():
        mu, sd = float(np.mean(z_ref[k])), float(np.std(z_ref[k]) + 1e-12)
        out[k] = (np.asarray(v, dtype=np.float64) - mu) / sd
    return out


def rank_cov(R: np.ndarray) -> np.ndarray:
    """Covariance of rank-uniform scores (columns are scorers), population form."""
    Rc = R - R.mean(axis=0, keepdims=True)
    return (Rc.T @ Rc) / R.shape[0]


# --------------------------------------------------------------------------- graph
def edges_from_groups(names, groups, excluded=(), extra_mask=()):
    """Edges = pairs from different dependence groups, both not excluded."""
    mask = {frozenset(p) for p in extra_mask}
    E = []
    for i, j in itertools.combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        if a in excluded or b in excluded:
            continue
        if groups[a] == groups[b]:
            continue
        if frozenset((a, b)) in mask:
            continue
        E.append((i, j))
    return E


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


@dataclass
class SyncResult:
    u: np.ndarray                 # estimated sqrt(pi(1-pi)) * u_i, unanchored (component roots +)
    signs: np.ndarray
    comp: np.ndarray              # component id per node (-1 = isolated / not in graph)
    bipartite: dict               # component -> bool
    n_triangles: int
    phi: float | None             # fit index in [0,1] or None if not certifiable
    frustration: float | None     # fraction of negative triangles, None if no triangles
    nodes: list = field(default_factory=list)


def _components(n, E):
    uf = _UF(n)
    for i, j in E:
        uf.union(i, j)
    touched = sorted({i for e in E for i in e})
    roots = {}
    comp = -np.ones(n, dtype=int)
    for i in touched:
        r = uf.find(i)
        roots.setdefault(r, len(roots))
        comp[i] = roots[r]
    return comp


def _is_bipartite(nodes, adj):
    color = {}
    for s in nodes:
        if s in color:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            a = stack.pop()
            for b in adj[a]:
                if b not in color:
                    color[b] = 1 - color[a]
                    stack.append(b)
                elif color[b] == color[a]:
                    return False, color
    return True, color


def synchronize(C: np.ndarray, E: list, tol: float = 1e-10) -> SyncResult:
    """Spanning-forest signs, triangle-median magnitudes, propagation.

    Returns u in covariance units: under the model u_i = s_i sqrt(pi(1-pi)) |u_i^AUC|
    up to one sign per connected component.
    """
    n = C.shape[0]
    Eset = {frozenset(e) for e in E}
    adj = {i: set() for i in range(n)}
    for i, j in E:
        adj[i].add(j)
        adj[j].add(i)
    comp = _components(n, E)
    signs = np.zeros(n)
    u = np.zeros(n)
    bip = {}
    # --- signs: maximum-|C| spanning forest
    uf = _UF(n)
    tree = {i: [] for i in range(n)}
    for (i, j) in sorted(E, key=lambda e: -abs(C[e[0], e[1]])):
        if uf.union(i, j):
            tree[i].append(j)
            tree[j].append(i)
    for c in range(comp.max() + 1 if comp.max() >= 0 else 0):
        members = [i for i in range(n) if comp[i] == c]
        root = members[0]
        signs[root] = 1.0
        stack = [root]
        seen = {root}
        while stack:
            a = stack.pop()
            for b in tree[a]:
                if b not in seen:
                    s = np.sign(C[a, b]) or 1.0
                    signs[b] = signs[a] * s
                    seen.add(b)
                    stack.append(b)
        bip[c], _ = _is_bipartite(members, adj)
    # --- triangles
    tris = []
    for i, j, k in itertools.combinations(range(n), 3):
        if frozenset((i, j)) in Eset and frozenset((i, k)) in Eset and frozenset((j, k)) in Eset:
            tris.append((i, j, k))
    m2 = {i: [] for i in range(n)}
    for (i, j, k) in tris:
        for a, b, c in ((i, j, k), (j, i, k), (k, i, j)):
            if abs(C[b, c]) > tol:
                m2[a].append(abs(C[a, b] * C[a, c] / C[b, c]))
    mag = np.full(n, np.nan)
    for i in range(n):
        if m2[i]:
            mag[i] = math.sqrt(float(np.median(m2[i])))
    # --- propagate magnitudes along edges for non-bipartite components
    for c, is_bip in bip.items():
        members = [i for i in range(n) if comp[i] == c]
        if is_bip or not any(np.isfinite(mag[i]) for i in members):
            # balanced least-squares rank-one fit on the observed entries
            Ec = [e for e in E if comp[e[0]] == c]
            ok, color = _is_bipartite(members, {i: set(j for e in Ec for j in e if i in e and j != i) for i in members})
            n0 = sum(1 for i in members if color.get(i, 0) == 0)
            complete = ok and len(Ec) == n0 * (len(members) - n0)
            mag_c = _svd_bipartite(C, members, color) if complete else _ls_rank_one(C, Ec, members, signs)
            for i in members:
                mag[i] = mag_c[i]
            continue
        changed = True
        while changed:
            changed = False
            for i in members:
                if np.isfinite(mag[i]):
                    continue
                vals = [abs(C[i, j]) / mag[j] for j in adj[i] if np.isfinite(mag[j]) and mag[j] > tol]
                if vals:
                    mag[i] = float(np.median(vals))
                    changed = True
    mag = np.nan_to_num(mag, nan=0.0)
    u = signs * mag
    phi = fit_index(C, u, E)
    fr = frustration(C, tris) if tris else None
    return SyncResult(u=u, signs=signs, comp=comp, bipartite=bip, n_triangles=len(tris), phi=phi, frustration=fr)


def _svd_bipartite(C, members, color):
    """Leading singular pair (sigma, a, b) of the cross block between the two colour classes;
    magnitudes sigma^{1/2}|a| and sigma^{1/2}|b| (the balanced convention of Theorem th:thm-ident)."""
    g0 = [i for i in members if color.get(i, 0) == 0]
    g1 = [i for i in members if color.get(i, 0) == 1]
    B = C[np.ix_(g0, g1)]
    U, S, Vt = np.linalg.svd(B)
    a = np.zeros(C.shape[0])
    a[g0] = np.sqrt(S[0]) * np.abs(U[:, 0])
    a[g1] = np.sqrt(S[0]) * np.abs(Vt[0])
    return a


def _ls_rank_one(C, Ec, members, signs, iters=200):
    """Alternating least squares for sum_E (C_ij - a_i a_j)^2 with a_i >= 0 times known signs.
    For bipartite components the scale between colour classes is set by balancing norms."""
    n = C.shape[0]
    nb = {i: [] for i in members}
    for i, j in Ec:
        nb[i].append(j)
        nb[j].append(i)
    a = np.zeros(n)
    for i in members:
        vals = [abs(C[i, j]) for j in nb[i]]
        a[i] = math.sqrt(np.mean(vals)) if vals else 0.0
    for _ in range(iters):
        for i in members:
            if not nb[i]:
                continue
            num = sum(abs(C[i, j]) * a[j] for j in nb[i])
            den = sum(a[j] ** 2 for j in nb[i]) + 1e-15
            a[i] = max(num / den, 0.0)
    ok, color = _is_bipartite(members, {i: set(nb[i]) for i in members})
    if ok:
        g0 = [i for i in members if color.get(i, 0) == 0]
        g1 = [i for i in members if color.get(i, 0) == 1]
        n0 = np.linalg.norm(a[g0]) + 1e-15
        n1 = np.linalg.norm(a[g1]) + 1e-15
        t = math.sqrt(n1 / n0)
        a[g0] *= t
        a[g1] /= t
    return a


def fit_index(C, u, E, tol=1e-12):
    """phi = 1 - min_c sum_E (C_ij - c u_i u_j)^2 / sum_E C_ij^2, in [0,1]; None if undefined."""
    if len(E) < 3:
        return None
    c = np.array([C[i, j] for i, j in E])
    a = np.array([u[i] * u[j] for i, j in E])
    den = float(np.sum(c ** 2))
    if den < tol:
        return None
    aa = float(np.sum(a ** 2))
    cstar = float(np.sum(c * a) / aa) if aa > tol else 0.0
    res = float(np.sum((c - cstar * a) ** 2))
    return float(min(1.0, max(0.0, 1.0 - res / den)))


def frustration(C, tris):
    neg = sum(1 for (i, j, k) in tris if C[i, j] * C[j, k] * C[i, k] < 0)
    return neg / len(tris)


# --------------------------------------------------------------------------- logistic MAP
def logistic_map(F, y, m, lam, w=None, bounds=None):
    """argmin sum_t w_t log(1+exp(-ys_t F_t beta)) + 1/2 sum_k lam_k (beta_k - m_k)^2 (lam scalar or vector).
    F includes a column of ones."""
    ys = 2.0 * np.asarray(y, dtype=np.float64) - 1.0
    w = np.ones(len(ys)) if w is None else np.asarray(w, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    lam = np.broadcast_to(np.asarray(lam, dtype=np.float64), m.shape)

    def fg(beta):
        t = ys * (F @ beta)
        loss = np.sum(w * np.logaddexp(0.0, -t)) + 0.5 * np.sum(lam * (beta - m) ** 2)
        g = -(F.T @ (w * ys * expit(-t))) + lam * (beta - m)
        return loss, g

    x0 = m.copy()
    if bounds is not None:
        x0 = np.array([min(max(v, lo if lo is not None else -np.inf), hi if hi is not None else np.inf)
                       for v, (lo, hi) in zip(x0, bounds)])
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    return res.x, float(res.fun)


def nonneg_logistic(F, y, lam=1e-3, w=None):
    """Logistic stack with non-negative slopes and free intercept (F without ones column)."""
    X = np.column_stack([np.ones(len(F)), F])
    ys = 2.0 * np.asarray(y, dtype=np.float64) - 1.0
    w = np.ones(len(ys)) if w is None else np.asarray(w, dtype=np.float64)
    w = w / w.sum() * len(w)

    def fg(beta):
        t = ys * (X @ beta)
        loss = np.mean(w * np.logaddexp(0.0, -t)) + 0.5 * lam * np.sum(beta[1:] ** 2)
        g = -(X.T @ (w * ys * expit(-t))) / len(t)
        g[1:] += lam * beta[1:]
        return loss, g

    b0 = np.zeros(X.shape[1])
    bounds = [(None, None)] + [(0.0, None)] * F.shape[1]
    res = minimize(fg, b0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    return res.x


# --------------------------------------------------------------------------- local channel
def _lgb(n, seed):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=150, max_depth=4, num_leaves=15, learning_rate=0.05,
                              min_child_samples=max(2, min(20, n // 20)), subsample=1.0,
                              colsample_bytree=1.0, reg_lambda=1.0, random_state=seed,
                              n_jobs=1, verbose=-1)


def local_channel(Xp, yp, X_apply: dict, seed=0, min_per_class=3):
    """Cross-fitted tree ensemble on the probe.  Returns (oof logits on probe, {name: logits}) or None."""
    from sklearn.model_selection import StratifiedKFold
    yp = np.asarray(yp)
    n1, n0 = int(yp.sum()), int(len(yp) - yp.sum())
    if min(n1, n0) < min_per_class:
        return None
    k = min(5, n1, n0)
    oof = np.zeros(len(yp))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(Xp, yp):
        mdl = _lgb(len(tr), seed).fit(Xp[tr], yp[tr])
        oof[te] = mdl.predict(Xp[te], raw_score=True)
    full = _lgb(len(yp), seed).fit(Xp, yp)
    sd = float(np.std(oof)) + 1e-9
    out = {k_: full.predict(v, raw_score=True) / sd for k_, v in X_apply.items()}
    return oof / sd, out


# --------------------------------------------------------------------------- misc
def gmm_threshold(f, seed=0):
    """Density crossing of a two-component Gaussian mixture on a 1-D score; median fallback."""
    from sklearn.mixture import GaussianMixture
    f = np.asarray(f, dtype=np.float64).reshape(-1, 1)
    if len(f) > 20000:
        f = f[np.random.default_rng(seed).choice(len(f), 20000, replace=False)]
    try:
        g = GaussianMixture(2, random_state=seed).fit(f)
        mu = g.means_.ravel()
        lo, hi = np.sort(mu)
        grid = np.linspace(lo, hi, 400).reshape(-1, 1)
        post = g.predict_proba(grid)
        hi_comp = int(np.argmax(mu))
        idx = np.argmin(np.abs(post[:, hi_comp] - 0.5))
        thr = float(grid[idx, 0])
        if not np.isfinite(thr):
            raise ValueError
        return thr
    except Exception:
        return float(np.median(f))


def platt(score_probe, y_probe, score_apply, lam=1e-2):
    """Unconstrained Platt scaling (slope may be negative, so the probe can flip the sign)."""
    y = np.asarray(y_probe)
    if len(y) == 0 or y.min() == y.max():
        return None
    s = np.asarray(score_probe, dtype=np.float64)
    mu, sd = s.mean(), s.std() + 1e-12
    F = np.column_stack([np.ones(len(s)), (s - mu) / sd])
    beta, _ = logistic_map(F, y, np.zeros(2), lam)
    return expit(beta[0] + beta[1] * (np.asarray(score_apply) - mu) / sd)


def ece(p, y, bins=15):
    p = np.clip(np.asarray(p, dtype=np.float64), 0, 1)
    y = np.asarray(y)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.sum() * abs(p[m].mean() - y[m].mean())
    return tot / len(p)


def metrics(p, y):
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
    return {"auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
            "f1": float(f1), "ece": float(ece(p, y)), "brier": float(np.mean((p - y) ** 2))}


def auc_fast(score, y):
    """Mann-Whitney AUC with ties counted 1/2."""
    y = np.asarray(y)
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prep_features(X, ref, tier):
    """Linear-channel features: signed log for NetFlow counts (tier R), NaN -> reference median,
    standardisation with the reference (unlabelled) sample, clipping at +/-10."""
    f = (lambda A: np.sign(A) * np.log1p(np.abs(A))) if str(tier).startswith("R") else (lambda A: np.asarray(A, dtype=np.float64))
    R = f(np.asarray(ref, dtype=np.float64))
    med = np.nan_to_num(np.nanmedian(R, axis=0))
    R = np.where(np.isnan(R), med, R)
    mu, sd = R.mean(axis=0), R.std(axis=0)
    keep = sd > 1e-9
    Z = f(np.asarray(X, dtype=np.float64))
    Z = np.where(np.isnan(Z), med, Z)
    return np.clip((Z[:, keep] - mu[keep]) / sd[keep], -10, 10)
