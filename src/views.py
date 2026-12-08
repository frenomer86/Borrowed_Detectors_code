"""Context views that change what the newcomer observes without touching the stored data.

FamilyHeldOut: the probe excludes one attack family; evaluation is restricted to benign flows and that
family, so the score measures detection of an attack the newcomer never labeled.
ProbeView: replaces the probe ordering (enriched or alert-driven probes) and optionally flips labels.
PrevalenceView: subsamples the unlabeled and evaluation roles to a target attack rate.
All views keep the interface of context.Ctx used by VANE and the competing systems.
"""
from __future__ import annotations

import numpy as np

from core import local_channel


class _Base:
    def __init__(self, ctx):
        self._c = ctx
        for a in ("tier", "split", "T", "S", "corpora", "members", "pooled", "groups", "seed"):
            setattr(self, a, getattr(ctx, a))
        self._idx = {}
        self._yover = {}
        self._loc = {}
        self.key = ctx.key

    def data(self, corpus=None):
        return self._c.data(corpus)

    def hold(self, names=None):
        return self._c.hold(names)

    def _sel(self, role):
        return self._idx.get(role)

    def X(self, role):
        x = self._c.X(role)
        i = self._sel(role)
        return x if i is None else x[i]

    def y(self, role):
        if role in self._yover:
            return self._yover[role]
        yy = self._c.y(role)
        i = self._sel(role)
        return yy if i is None else yy[i]

    def fam(self, role):
        f = self._c.data()[f"fam_{role}"]
        i = self._sel(role)
        return f if i is None else f[i]

    def z(self, role, names=None, corpus=None):
        zz = self._c.z(role, names, corpus)
        i = self._sel(role)
        return zz if i is None or corpus not in (None, self.T) else {k: v[i] for k, v in zz.items()}

    def local(self, b):
        if b not in self._loc:
            Xp, yp = self.X("probe")[:b], self.y("probe")[:b]
            r = local_channel(Xp, yp, {"eval": self.X("eval")}, seed=self.seed)
            self._loc[b] = None if r is None else (r[0], r[1]["eval"])
        return self._loc[b]


class FamilyHeldOut(_Base):
    def __init__(self, ctx, family):
        super().__init__(ctx)
        d = ctx.data()
        fp, fe = d["fam_probe"], d["fam_eval"]
        self._idx["probe"] = np.where(fp != family)[0]
        self._idx["eval"] = np.where((d["y_eval"] == 0) | (fe == family))[0]
        self.family = family
        self.key = f"{ctx.key}|heldout={family}"


class ProbeView(_Base):
    def __init__(self, ctx, order, flip_attacks=0, tag="custom"):
        super().__init__(ctx)
        self._idx["probe"] = np.asarray(order)
        if flip_attacks:
            yp = ctx.y("probe")[self._idx["probe"]].copy()
            pos = np.where(yp == 1)[0][:flip_attacks]
            yp[pos] = 0
            self._yover["probe"] = yp
        self.key = f"{ctx.key}|probe={tag}"


class PrevalenceView(_Base):
    def __init__(self, ctx, rate, seed=0, roles=("unl", "eval", "probe")):
        super().__init__(ctx)
        rng = np.random.default_rng(seed)
        for role in roles:
            y = ctx.y(role)
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            n_pos = min(len(pos), max(1, int(round(rate * len(neg) / (1 - rate)))))
            keep = np.concatenate([rng.choice(pos, n_pos, replace=False), neg])
            self._idx[role] = np.sort(keep) if role != "probe" else rng.permutation(keep)
        # the subsample seed is part of the key: run_vane caches its diagnostics by key, and two seeds
        # give different unlabelled roles
        self.key = f"{ctx.key}|rate={rate}|seed={seed}"


# --------------------------------------------------------------------------- threats
_CANON = [
    ("ddos", ("ddos",)),
    ("dos", ("dos", "neptune", "smurf", "teardrop", "pod", "land", "apache2", "processtable", "udpstorm",
             "mailbomb")),
    ("scan", ("recon", "scan", "portsweep", "ipsweep", "nmap", "satan", "mscan", "saint")),
    ("xss", ("xss",)),
    ("injection", ("injection", "sql")),
    ("bruteforce", ("password", "brute", "patator", "guess_passwd", "ftp_write")),
    ("backdoor", ("backdoor",)),
    ("bot", ("bot",)),
    ("infiltration", ("infilt",)),
]


def canon(f):
    """Canonical attack-family name shared across captures (dos, ddos, scan, xss, injection, bruteforce,
    backdoor, bot, infiltration); other names are lower-cased and kept."""
    s = str(f).lower()
    if s == "back":
        return "dos"
    for c, keys in _CANON:
        if any(k in s for k in keys):
            return c
    return s


class MemberTamper(_Base):
    """One or more malicious members tamper with both of their shipped detectors (the pooled scorer is not
    under their control).
    mode='invert' (threat T1): logits negated.
    mode='backdoor' (threat T2): flows whose canonical attack family equals `family` receive logits drawn
    from the member's own benign-score distribution on the same role (same corpus for hold-outs).
    member: one member name or a tuple of names (collusion: every listed member tampers in the same way).
    tamper_hold: True (T1, T2) tampers on every flow the member scores, the members' hold-outs included;
    False (selective, T1s and T1c) tampers only on the newcomer's flows (unlabelled role, probe pool and
    evaluation role) and leaves the hold-out outputs, which set the coalition prior and the stacking
    weights, honest."""

    def __init__(self, ctx, member, mode="invert", family=None, seed=0, tamper_hold=True):
        super().__init__(ctx)
        self.bad = (member,) if isinstance(member, str) else tuple(member)
        self.member = "+".join(self.bad)
        self.mode, self.family, self.tamper_hold = mode, family, tamper_hold
        self._rng_seed = seed
        self.key = f"{ctx.key}|tamper={self.member}:{mode}:{family}:{'all' if tamper_hold else 'newcomer'}"

    def _cols(self, names):
        return [n for n in names if n.split(":")[0] in self.bad and n != self.pooled]

    def _tamper(self, v, y, fam, rng):
        v = np.asarray(v, dtype=np.float64).copy()
        if self.mode == "invert":
            return -v
        hit = np.array([canon(f) == self.family for f in fam]) & (np.asarray(y) == 1)
        ben = v[np.asarray(y) == 0]
        if hit.any() and len(ben):
            v[hit] = rng.choice(ben, int(hit.sum()), replace=True)
        return v

    def z(self, role, names=None, corpus=None):
        zz = dict(super().z(role, names, corpus))
        if corpus not in (None, self.T):
            return zz
        y, fam = self.y(role), self.fam(role)
        for k in self._cols(list(zz)):
            zz[k] = self._tamper(zz[k], y, fam, np.random.default_rng(
                self._rng_seed + {"unl": 1, "probe": 2, "eval": 3, "hold": 4}.get(role, 5)))
        return zz

    def hold(self, names=None):
        Z, y, g, nm = self._c.hold(names)
        if not self.tamper_hold:
            return Z, y, g, nm
        Z = Z.copy()
        cols = [j for j, n in enumerate(nm) if n in self._cols(nm)]
        if cols:
            fam = np.concatenate([self._c.data(M)["fam_hold"] for M in self.S])
            for M in np.unique(g):
                m = g == M
                for j in cols:
                    Z[m, j] = self._tamper(Z[m, j], y[m], fam[m], np.random.default_rng(self._rng_seed + 7))
        return Z, y, g, nm
