"""Cost of the unlabelled and supervised stages as the coalition grows.

Synthetic coalitions with K member scorers (two learners per member, K/2 members, a share of members
inverted, member-level noise shared by the two learners), n_unl = 20,000 unlabelled flows, b = 200 labels.
Stages timed (median over repetitions) with peak traced memory:
  rank transform, rank covariance, edge construction, synchronisation (exact triangle enumeration of
  src/core.py and a capped variant with at most T sampled triangles per node), diagnostics (fit index,
  frustration, bootstrap tetrad test on at most 500 sampled tetrads with 50 replicates), supervised head.
Also records the size of the artefacts a member ships (frozen scorers) from the real cache.
usage: python3 experiments/exp_scale.py
"""
import glob
import os
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import (SQ12, RankTransform, auc_fast, edges_from_groups, fit_index, logistic_map,  # noqa: E402
                  rank_cov, synchronize)

OUT = os.path.join(ROOT, "results", "deploy")


# --------------------------------------------------------------------------- capped synchronisation
def synchronize_capped(C, groups_arr, T=50, seed=0):
    """Spanning-forest signs and triangle-median magnitudes with at most T sampled triangles per node.
    Edges = pairs from different groups.  Vectorised; O(K^2) memory, O(K^2 log K + K T) time."""
    rng = np.random.default_rng(seed)
    K = C.shape[0]
    A = groups_arr[:, None] != groups_arr[None, :]
    absC = np.abs(C)
    W = np.where(A, absC.max() + 1e-9 - absC + 1e-12, 0.0)
    mst = minimum_spanning_tree(csr_matrix(W))
    sym = mst + mst.T
    ncomp, comp = connected_components(sym, directed=False)
    signs = np.zeros(K)
    for c in range(ncomp):
        root = int(np.flatnonzero(comp == c)[0])
        order, pred = breadth_first_order(sym, root, directed=False)
        signs[root] = 1.0
        for v in order[1:]:
            p = pred[v]
            signs[v] = signs[p] * (np.sign(C[p, v]) or 1.0)
    mag = np.zeros(K)
    tri_prod = []
    for i in range(K):
        nb = np.flatnonzero(A[i])
        if len(nb) < 2:
            continue
        j = rng.choice(nb, 3 * T)
        k = rng.choice(nb, 3 * T)
        ok = (j != k) & A[j, k]
        j, k = j[ok][:T], k[ok][:T]
        if len(j) == 0:
            continue
        den = C[j, k]
        good = np.abs(den) > 1e-12
        vals = np.abs(C[i, j[good]] * C[i, k[good]] / den[good])
        if len(vals):
            mag[i] = np.sqrt(np.median(vals))
        tri_prod.append(C[i, j] * C[i, k] * C[j, k])
    u = signs * mag
    tp = np.concatenate(tri_prod) if tri_prod else np.array([])
    fr = float(np.mean(tp < 0)) if len(tp) else None
    return u, fr


def fit_index_vec(C, u, A):
    iu = np.triu_indices(C.shape[0], 1)
    m = A[iu]
    c = C[iu][m]
    a = np.outer(u, u)[iu][m]
    aa = float(a @ a)
    cs = float(c @ a) / aa if aa > 0 else 0.0
    return float(max(0.0, 1 - np.sum((c - cs * a) ** 2) / np.sum(c ** 2)))


def tetrad_boot(R, A, n_tet=500, B=50, seed=0):
    rng = np.random.default_rng(seed)
    K = R.shape[1]
    tets = []
    tries = 0
    while len(tets) < n_tet and tries < 50 * n_tet:
        tries += 1
        i, j, k, l = rng.choice(K, 4, replace=False)
        if A[i, j] and A[k, l] and A[i, k] and A[j, l]:
            tets.append((i, j, k, l))
    if not tets:
        return None
    T = np.array(tets)
    n = R.shape[0]
    C = rank_cov(R)

    def tv(M):
        return M[T[:, 0], T[:, 1]] * M[T[:, 2], T[:, 3]] - M[T[:, 0], T[:, 2]] * M[T[:, 1], T[:, 3]]
    t0 = tv(C)
    tb = np.array([tv(rank_cov(R[rng.integers(0, n, n)])) for _ in range(B)])
    se = tb.std(0) + 1e-15
    stat = np.max(np.abs(t0) / se)
    null = np.max(np.abs(tb - t0) / se, axis=1)
    return float((1 + np.sum(null >= stat)) / (B + 1))


# --------------------------------------------------------------------------- generator
def make(K, n=20000, b=200, seed=0, pi=0.3, q=0.3):
    rng = np.random.default_rng(seed)
    M = K // 2
    y = (rng.random(n + b) < pi).astype(float)
    amp = rng.uniform(0.3, 1.2, M)
    sgn = np.where(rng.random(M) < q, -1.0, 1.0)
    Z = np.empty((n + b, K), dtype=np.float64)
    for m in range(M):
        sh = rng.normal(size=n + b)
        for l in range(2):
            Z[:, 2 * m + l] = amp[m] * sgn[m] * (y - pi) * (1.0 if l == 0 else 0.8) + 0.8 * sh + 0.6 * rng.normal(size=n + b)
    groups = np.repeat(np.arange(M), 2)
    return Z[:n], y[:n], Z[n:], y[n:], groups


def timed(fn, *a, mem=True, **k):
    """Wall-clock time without tracing; peak traced memory from a second, traced call (mem=True)."""
    t = time.perf_counter()
    out = fn(*a, **k)
    dt = time.perf_counter() - t
    peak = np.nan
    if mem:
        tracemalloc.start()
        fn(*a, **k)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak = peak / 2 ** 20
    return out, dt, peak


def run():
    rows = []
    for K in (10, 20, 50, 100, 200, 500):
        reps = 3 if K <= 100 else 1
        for rep in range(reps):
            Zu, yu, Zp, yp, groups = make(K, seed=rep)
            names = [f"s{i}" for i in range(K)]
            gdict = {names[i]: int(groups[i]) for i in range(K)}
            row = dict(K=K, rep=rep)
            R, row["t_rank"], row["mem_rank"] = timed(
                lambda: np.column_stack([RankTransform(Zu[:, j])(Zu[:, j]) for j in range(K)]))
            C, row["t_cov"], row["mem_cov"] = timed(rank_cov, R)
            E, row["t_edges"], row["mem_edges"] = timed(edges_from_groups, names, gdict)
            uo = np.array([auc_fast(R[:, j], yu) - 0.5 for j in range(K)])
            A = groups[:, None] != groups[None, :]
            if K <= 200:
                s, row["t_sync_exact"], row["mem_sync_exact"] = timed(synchronize, C, E, mem=K <= 50)
                row["cos_exact"] = float(abs(s.u @ uo) / np.linalg.norm(s.u) / np.linalg.norm(uo))
            for T in (20, 50):
                (u_c, fr_c), dt, mem = timed(synchronize_capped, C, groups, T, rep)
                row[f"t_sync_cap{T}"], row[f"mem_sync_cap{T}"] = dt, mem
                row[f"cos_cap{T}"] = float(abs(u_c @ uo) / np.linalg.norm(u_c) / np.linalg.norm(uo))
            u_c, _ = synchronize_capped(C, groups, 50, rep)
            phi, row["t_fit"], _ = timed(fit_index_vec, C, u_c, A)
            p, row["t_tetrad"], row["mem_tetrad"] = timed(tetrad_boot, R, A, 500, 50, rep)
            row["phi"], row["tetrad_p"] = phi, p
            # supervised head at b = 200 on [1, fused score, K rank columns]
            Rp = np.column_stack([SQ12 * (RankTransform(Zu[:, j])(Zp[:, j]) - 0.5) for j in range(K)])
            f = Rp @ (u_c / np.linalg.norm(u_c))
            F = np.column_stack([np.ones(len(yp)), f / (f.std() + 1e-12), Rp])
            m = np.zeros(K + 2)
            m[1] = 1.0
            lam = np.array([0.01, 0.5] + [5.0] * K)
            _, row["t_head"], row["mem_head"] = timed(logistic_map, F, yp, m, lam)
            rows.append(row)
            print(K, rep, {k: round(v, 3) for k, v in row.items() if k.startswith("t_") or k.startswith("cos")},
                  flush=True)
    return pd.DataFrame(rows)


def artefacts():
    out = []
    for tier in ("R", "H"):
        d = os.path.join(ROOT, "cache", tier, "split0", "models")
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            out.append(dict(tier=tier, file=os.path.basename(f), kib=os.path.getsize(f) / 1024))
    return pd.DataFrame(out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = run()
    df.to_csv(os.path.join(OUT, "scale.csv"), index=False)
    med = df.groupby("K").median(numeric_only=True)
    print(med.round(4).to_string())
    exps = {}
    for col in [c for c in med.columns if c.startswith("t_")]:
        s = med[col].dropna()
        s = s[s.index >= 20]
        if len(s) >= 3:
            exps[col] = float(np.polyfit(np.log(s.index.values), np.log(s.values), 1)[0])
    pd.Series(exps, name="exponent").to_csv(os.path.join(OUT, "scale_exponents.csv"))
    print("scaling exponents (log t ~ a log K, K >= 20):", {k: round(v, 2) for k, v in exps.items()})
    art = artefacts()
    art.to_csv(os.path.join(OUT, "artefact_sizes.csv"), index=False)
    print(art.groupby("tier").kib.describe().round(1))
