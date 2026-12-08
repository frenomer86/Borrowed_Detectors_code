"""Frozen member scorers and pooled scorers, trained once per tier and split, outputs cached.

usage: python3 src/scorers.py TIER SPLIT
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPORA = {"R": ["UNSW", "BOT", "TON", "C18"], "H": ["NSL", "UNSW", "TON", "C17"],
           "heart": ["cleveland", "hungarian", "switzerland", "va"]}
# variants: Rnf = tier R without testbed-fingerprint fields; Rc/Hc = conflicting vectors kept;
# Rt = temporal newcomer roles (built by src/vane_data.py)
for _v, _b in (("Rnf", "R"), ("Rc", "R"), ("Hc", "H"), ("Rt", "R")):
    CORPORA[_v] = CORPORA[_b]
# Rs = positive control (similar networks, `python3 src/vane_data.py similar`): the deduplicated tier-R pool of
# one capture is split at random into four parts that act as four member networks of the same kind; a
# coalition only combines parts of the newcomer's own capture.  Built for the reported splits 1-4 only.
RS_CAPTURES = ("UNSW", "TON")
RS_NPARTS = 4
CORPORA["Rs"] = [f"{c}_P{j}" for c in RS_CAPTURES for j in range(1, RS_NPARTS + 1)]
TIER_SPLITS = {"Rs": (1, 2, 3, 4)}
FINGERPRINT = ["MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "DNS_TTL_ANSWER"]
DATA_DIR = {"Rnf": "R"}
ROLES = ["hold", "unl", "probe", "eval"]


def capture_groups(tier):
    """Corpora that may form coalitions with each other: one group per capture in Rs, the whole tier otherwise."""
    cs = CORPORA[tier]
    if tier == "Rs":
        return [[c for c in cs if c.rsplit("_P", 1)[0] == cap] for cap in RS_CAPTURES]
    return [list(cs)]


def peers(tier, T):
    """Corpora that may join newcomer T's coalition, in CORPORA order."""
    for g in capture_groups(tier):
        if T in g:
            return [c for c in g if c != T]
    raise KeyError(f"{T} is not a corpus of tier {tier}")


def tier_splits(tier):
    """Splits for which a tier has data (every tier but Rs has splits 0-4)."""
    return TIER_SPLITS.get(tier, (0, 1, 2, 3, 4))


def sanitize(X):
    """Some NetFlow-v3 rate fields overflow float32 in the source files; clip to +/-1e15, NaN -> 0."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=1e15, neginf=-1e15)
    return np.clip(X, -1e15, 1e15)


def _drop_cols(tier):
    import json
    names = json.load(open(os.path.join(ROOT, "data", DATA_DIR.get(tier, tier), "features.json")))
    names = names if isinstance(names, list) else names["features"]
    return [j for j, n in enumerate(names) if n in FINGERPRINT] if tier == "Rnf" else []


def load_split(tier, split, corpus):
    d = np.load(os.path.join(ROOT, "data", DATA_DIR.get(tier, tier), f"split{split}", f"{corpus}.npz"), allow_pickle=True)
    drop = _drop_cols(tier)
    if drop:
        keep = lambda X: np.delete(X, drop, axis=1)  # noqa: E731
        return {k: (sanitize(keep(d[k])) if k.startswith("X_") else d[k]) for k in d.files}
    if tier == "heart":  # small clinical tables: keep NaN (trees handle it; the MLP imputes medians)
        return {k: (np.asarray(d[k], dtype=np.float32) if k.startswith("X_") else d[k]) for k in d.files}
    return {k: (sanitize(d[k]) if k.startswith("X_") else d[k]) for k in d.files}


def slog(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def gbt_model(seed, n_estimators=300):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=n_estimators, num_leaves=63, max_depth=6, learning_rate=0.05,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                              reg_lambda=1.0, random_state=seed, n_jobs=1, verbose=-1)


class MLPScorer:
    """sklearn MLP (64-32, ReLU) on standardised (signed-log for tier R) features; returns exact logits."""

    def __init__(self, tier, seed):
        self.tier, self.seed = tier, seed

    def _prep(self, X):
        X = slog(X) if self.tier.startswith("R") else np.asarray(X, dtype=np.float64)
        X = np.where(np.isnan(X), self.med, X)
        return (X - self.mu) / self.sd

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        Xp = slog(X) if self.tier.startswith("R") else np.asarray(X, dtype=np.float64)
        self.med = np.nan_to_num(np.nanmedian(Xp, axis=0)) if np.isnan(Xp).any() else np.zeros(Xp.shape[1])
        Xp = np.where(np.isnan(Xp), self.med, Xp)
        self.mu = Xp.mean(axis=0)
        self.sd = Xp.std(axis=0) + 1e-9
        self.m = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-4, batch_size=256,
                               learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                               n_iter_no_change=5, random_state=self.seed)
        self.m.fit((Xp - self.mu) / self.sd, y)
        return self

    def logit(self, X):
        h = self._prep(X)
        W, B = self.m.coefs_, self.m.intercepts_
        for i in range(len(W) - 1):
            h = np.maximum(h @ W[i] + B[i], 0.0)
        return (h @ W[-1] + B[-1]).ravel()

    def state(self):
        return {"mu": self.mu, "sd": self.sd, "coefs": self.m.coefs_, "intercepts": self.m.intercepts_}


def balanced_weights(y):
    y = np.asarray(y)
    n1, n0 = y.sum(), len(y) - y.sum()
    return np.where(y == 1, 0.5 / max(n1, 1), 0.5 / max(n0, 1)) * len(y)


def build(tier, split):
    out_dir = os.path.join(ROOT, "cache", tier, f"split{split}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "scores.npz")
    if os.path.exists(out_path):
        print("exists", out_path)
        return
    corpora = CORPORA[tier]
    D = {c: load_split(tier, split, c) for c in corpora}
    seed = 1000 + split
    scores = {}
    meta = {"tier": tier, "split": split, "time": {}}
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    groups = capture_groups(tier)       # one group (the whole tier) except in Rs, where members only meet their capture
    for grp in groups:
        for M in grp:
            t0 = time.time()
            Xtr, ytr = D[M]["X_train"], D[M]["y_train"]
            gbt = gbt_model(seed).fit(Xtr, ytr)
            mlp = MLPScorer(tier, seed).fit(Xtr, ytr)
            gbt.booster_.save_model(os.path.join(out_dir, "models", f"{M}_gbt.txt"))
            np.savez_compressed(os.path.join(out_dir, "models", f"{M}_mlp.npz"),
                                mu=mlp.mu, sd=mlp.sd, **{f"W{i}": w for i, w in enumerate(mlp.m.coefs_)},
                                **{f"B{i}": b for i, b in enumerate(mlp.m.intercepts_)})
            for C_ in grp:
                roles = ROLES if C_ != M else ["hold"]
                for r in roles:
                    X = D[C_][f"X_{r}"]
                    scores[f"{M}:gbt|{C_}|{r}"] = gbt.predict(X, raw_score=True).astype(np.float32)
                    scores[f"{M}:mlp|{C_}|{r}"] = mlp.logit(X).astype(np.float32)
            meta["time"][M] = time.time() - t0
            print(tier, split, M, f"{time.time() - t0:.1f}s", flush=True)
    for grp in groups:
        for k in range(1, len(grp)):
            for S in itertools.combinations(grp, k):
                t0 = time.time()
                Xs = np.concatenate([D[M]["X_train"] for M in S])
                ys = np.concatenate([D[M]["y_train"] for M in S])
                pool = gbt_model(seed).fit(Xs, ys, sample_weight=balanced_weights(ys))
                name = "pool:" + "+".join(S)
                for C_ in grp:
                    roles = ROLES if C_ not in S else ["hold"]
                    for r in roles:
                        scores[f"{name}|{C_}|{r}"] = pool.predict(D[C_][f"X_{r}"], raw_score=True).astype(np.float32)
                meta["time"][name] = time.time() - t0
                print(tier, split, name, f"{time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(out_path, **scores)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]))
