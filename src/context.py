"""Configuration context shared by VANE and every competing system.

A configuration is (tier, split, newcomer T, coalition S).  Data arrays and the scorer
cache are loaded once per (tier, split) and reused.
"""
from __future__ import annotations

import functools
import itertools
import os

import numpy as np

from scorers import CORPORA, ROOT, load_split, peers

BUDGETS = [0, 10, 20, 50, 100, 200, 500]
CEIL_B = 5000


@functools.lru_cache(maxsize=4)
def _scores(tier, split):
    d = np.load(os.path.join(ROOT, "cache", tier, f"split{split}", "scores.npz"))
    return {k: d[k] for k in d.files}


@functools.lru_cache(maxsize=16)
def _data(tier, split, corpus):
    return load_split(tier, split, corpus)


def configs(tier):
    """(newcomer, coalition) pairs: every subset of size 1.. of the newcomer's peers (all other corpora of the
    tier; in Rs the other parts of the newcomer's capture)."""
    cs = CORPORA[tier]
    out = []
    for T in cs:
        others = peers(tier, T)
        for k in range(1, len(others) + 1):
            for S in itertools.combinations(others, k):
                out.append((T, S))
    return out


class Ctx:
    def __init__(self, tier, split, T, S):
        self.tier, self.split, self.T, self.S = tier, split, T, tuple(S)
        self.corpora = CORPORA[tier]
        self.members = [f"{M}:{l}" for M in self.S for l in ("gbt", "mlp")]
        self.pooled = "pool:" + "+".join([c for c in self.corpora if c in self.S])
        self.groups = {k: k.split(":")[0] for k in self.members}
        self.groups[self.pooled] = "POOL"
        self.seed = 1000 + split
        self.key = f"{tier}|{split}|{T}|{'+'.join(self.S)}"

    # newcomer data -------------------------------------------------------
    def data(self, corpus=None):
        return _data(self.tier, self.split, corpus or self.T)

    def X(self, role):
        return self.data()[f"X_{role}"]

    def y(self, role):
        return self.data()[f"y_{role}"]

    def z(self, role, names=None, corpus=None):
        sc = _scores(self.tier, self.split)
        names = names or (self.members + [self.pooled])
        return {k: sc[f"{k}|{corpus or self.T}|{role}"].astype(np.float64) for k in names}

    # members' hold-out outputs (for stacking priors) ---------------------
    def hold(self, names=None):
        names = names or (self.members + [self.pooled])
        sc = _scores(self.tier, self.split)
        Z, y, g = [], [], []
        for M in self.S:
            Z.append(np.column_stack([sc[f"{k}|{M}|hold"].astype(np.float64) for k in names]))
            y.append(self.data(M)["y_hold"])
            g.append(np.full(len(y[-1]), M))
        return np.concatenate(Z), np.concatenate(y), np.concatenate(g), names

    # local channel -------------------------------------------------------
    def local(self, b):
        p = os.path.join(ROOT, "cache", self.tier, f"split{self.split}", f"local_{self.T}.npz")
        if not os.path.exists(p):
            return None
        d = np.load(p)
        if f"{b}|oof" not in d.files:
            return None
        return d[f"{b}|oof"], d[f"{b}|eval"]
