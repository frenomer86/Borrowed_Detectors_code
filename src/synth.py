"""Controlled synthetic coalitions with the same interface as context.Ctx.

Newcomer: mixture of R Gaussian regions in R^d with region-specific linear log-odds.
Member m supplies two learners whose logits equal a_m * s_{m,r} * (true log-odds) plus
member-level noise shared by its two learners (declared dependence), learner noise,
gamma * a nuisance factor common to all members (independent of y), and optional
twin dependence: members in the same twin pair share an extra noise term of strength rho
that is NOT declared in the dependence groups unless declare_twins=True.
"""
from __future__ import annotations

import numpy as np

from core import local_channel


class SynthCtx:
    def __init__(self, seed=0, M=4, R=6, d=6, q=0.2, gamma=0.0, rho=0.0, twins=(), declare_twins=False,
                 pi=0.3, n_unl=20000, n_probe=5000, n_eval=20000, n_hold=5000, heavy_tail=0.0, flip_level="region"):
        rng = np.random.default_rng(seed)
        self.seed, self.tier, self.split, self.T = seed, "S", seed, "SYN"
        self.S = tuple(f"M{m}" for m in range(M))
        centers = rng.normal(scale=3.0, size=(R, d))
        W = rng.normal(size=(R, d))
        if flip_level == "member":  # one orientation per member on the whole newcomer
            flips = np.repeat(np.where(rng.random((M, 1)) < q, -1.0, 1.0), R, axis=1)
        else:  # orientation varies by member and region
            flips = np.where(rng.random((M, R)) < q, -1.0, 1.0)
        amp = rng.uniform(0.5, 1.5, size=M)
        twin_of = {}
        for a, b in twins:
            twin_of[a] = (a, b)
            twin_of[b] = (a, b)
        # intercept chosen so the newcomer prevalence is close to pi
        Xc = centers[rng.integers(R, size=50000)] + rng.normal(size=(50000, d))
        rc = np.argmin(((Xc[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        base = np.einsum("nd,nd->n", Xc, W[rc]) / np.sqrt(d)
        lo, hi = -20.0, 20.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(base + mid)))).mean() > pi:
                hi = mid
            else:
                lo = mid
        self.b0 = (lo + hi) / 2
        self._data = {}
        self._z = {}
        sizes = {"unl": n_unl, "probe": n_probe, "eval": n_eval}
        for role, n in sizes.items():
            r = rng.integers(R, size=n)
            X = centers[r] + rng.normal(size=(n, d))
            eta = np.einsum("nd,nd->n", X, W[r]) / np.sqrt(d) + self.b0
            y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
            nuis = rng.normal(size=n)
            twin_noise = {p: rng.normal(size=n) for p in set(twin_of.values())}
            z = {}
            for m in range(M):
                shared = rng.normal(size=n)
                for l in ("gbt", "mlp"):
                    eps = rng.normal(size=n)
                    if heavy_tail > 0:
                        eps = eps + heavy_tail * rng.standard_t(2, size=n)
                    sig = amp[m] * flips[m, r] * eta * (0.8 if l == "mlp" else 1.0)
                    val = sig + 0.8 * shared + 0.6 * eps + gamma * nuis
                    if f"M{m}" in twin_of:
                        val = val + rho * twin_noise[twin_of[f"M{m}"]]
                    z[f"M{m}:{l}"] = val
            z["pool:" + "+".join(self.S)] = np.mean([z[f"M{m}:gbt"] for m in range(M)], axis=0) + 0.3 * rng.normal(size=n)
            self._data[role] = (X, y, r)
            self._z[role] = z
        # members' own hold-outs: each member's scorers are correctly oriented on its own traffic, and a
        # member's scorers on another member's traffic carry an orientation drawn independently of the
        # newcomer's (the coalition cannot observe the newcomer's inversions)
        hold_flips = np.where(rng.random((M, M, R)) < q, -1.0, 1.0)
        self._hold = []
        for m in range(M):
            r = rng.integers(R, size=n_hold)
            X = centers[r] + rng.normal(size=(n_hold, d))
            eta = np.einsum("nd,nd->n", X, W[r]) / np.sqrt(d) + self.b0
            y = (rng.random(n_hold) < 1 / (1 + np.exp(-eta))).astype(int)
            zh = {}
            for mm in range(M):
                sh = rng.normal(size=n_hold)
                for l in ("gbt", "mlp"):
                    sgn = 1.0 if mm == m else hold_flips[m, mm, r]
                    zh[f"M{mm}:{l}"] = amp[mm] * sgn * eta + 0.8 * sh + 0.6 * rng.normal(size=n_hold)
            zh["pool:" + "+".join(self.S)] = np.mean([zh[f"M{mm}:gbt"] for mm in range(M)], axis=0)
            self._hold.append((zh, y, f"M{m}"))
        self.members = [f"M{m}:{l}" for m in range(M) for l in ("gbt", "mlp")]
        self.pooled = "pool:" + "+".join(self.S)
        self.groups = {k: k.split(":")[0] for k in self.members}
        if declare_twins:
            for a, b in twins:
                for l in ("gbt", "mlp"):
                    self.groups[f"{b}:{l}"] = a
        self.groups[self.pooled] = "POOL"
        self.flips, self.twins = flips, twins
        self.key = f"S|{seed}|q{q}|g{gamma}|rho{rho}"
        self._local = {}

    def X(self, role):
        return self._data[role][0]

    def y(self, role):
        return self._data[role][1]

    def region(self, role):
        return self._data[role][2]

    def z(self, role, names=None, corpus=None):
        names = names or (self.members + [self.pooled])
        return {k: self._z[role][k] for k in names}

    def hold(self, names=None):
        names = names or (self.members + [self.pooled])
        Z = np.concatenate([np.column_stack([zh[k] for k in names]) for zh, _, _ in self._hold])
        y = np.concatenate([yy for _, yy, _ in self._hold])
        g = np.concatenate([np.full(len(yy), m) for _, yy, m in self._hold])
        return Z, y, g, names

    def local(self, b):
        if b not in self._local:
            res = local_channel(self.X("probe")[:b], self.y("probe")[:b], {"eval": self.X("eval")}, seed=self.seed)
            self._local[b] = None if res is None else (res[0], res[1]["eval"])
        return self._local[b]
