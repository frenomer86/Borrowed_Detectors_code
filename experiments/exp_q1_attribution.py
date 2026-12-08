"""Q1 attribution: which features carry the inversions?

(A) Univariate AUC of every feature on every capture (evaluation role, mean over splits 1-4), tiers R
    and H; spread across captures.
(B) For every inverted member detector of tier R (learner-newcomer pair with AUC < 0.5 in a reporting
    split), the drop of |AUC - 1/2| when one feature of the newcomer's evaluation flows is permuted
    (one fixed permutation, 8,000 stratified evaluation flows); the three features that move the AUC
    most toward 1/2 are recorded.  The same is done for tier Rnf inversions.
Outputs (results/q1/): feature_auc.csv, feature_auc_spread.csv, attribution_rows.csv,
attribution_top3.csv, attribution_summary.csv
usage: python3 experiments/exp_q1_attribution.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import auc_fast  # noqa: E402
from scorers import CORPORA, DATA_DIR, FINGERPRINT, load_split, slog  # noqa: E402

OUT = os.path.join(ROOT, "results", "q1")
REPORT = [1, 2, 3, 4]


def feature_names(tier):
    names = json.load(open(os.path.join(ROOT, "data", DATA_DIR.get(tier, tier), "features.json")))
    names = names if isinstance(names, list) else names["features"]
    if tier == "Rnf":
        names = [n for n in names if n not in FINGERPRINT]
    return names


def univariate():
    rows = []
    for tier in ("R", "H"):
        names = feature_names(tier)
        for split in REPORT:
            for T in CORPORA[tier]:
                D = load_split(tier, split, T)
                X, y = D["X_eval"], D["y_eval"]
                for j, n in enumerate(names):
                    rows.append(dict(tier=tier, split=split, capture=T, feature=n, auc=auc_fast(X[:, j], y)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "feature_auc.csv"), index=False)
    m = df.groupby(["tier", "feature", "capture"]).auc.mean().unstack("capture")
    sp = m.copy()
    sp["spread"] = m.max(1) - m.min(1)
    sp["opposite_orientations"] = (m.max(1) > 0.5) & (m.min(1) < 0.5)
    sp["fingerprint"] = [f in FINGERPRINT for f in sp.index.get_level_values("feature")]
    sp = sp.reset_index().sort_values(["tier", "spread"], ascending=[True, False])
    sp.to_csv(os.path.join(OUT, "feature_auc_spread.csv"), index=False)
    return sp


class Member:
    def __init__(self, tier, split, M, learner):
        d = os.path.join(ROOT, "cache", tier, f"split{split}", "models")
        self.tier, self.learner = tier, learner
        if learner == "gbt":
            import lightgbm as lgb
            self.b = lgb.Booster(model_file=os.path.join(d, f"{M}_gbt.txt"))
        else:
            z = np.load(os.path.join(d, f"{M}_mlp.npz"))
            self.mu, self.sd = z["mu"], z["sd"]
            nl = len([k for k in z.files if k.startswith("W")])
            self.W = [z[f"W{i}"] for i in range(nl)]
            self.B = [z[f"B{i}"] for i in range(nl)]

    def logit(self, X):
        if self.learner == "gbt":
            return self.b.predict(X, raw_score=True)
        h = (slog(X) - self.mu) / self.sd
        for i in range(len(self.W) - 1):
            h = np.maximum(h @ self.W[i] + self.B[i], 0.0)
        return (h @ self.W[-1] + self.B[-1]).ravel()


def strat_idx(y, n, seed):
    if len(y) <= n:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n1 = max(2, int(round(n * len(i1) / len(y))))
    return np.sort(np.concatenate([rng.choice(i1, n1, replace=False), rng.choice(i0, n - n1, replace=False)]))


def permutation(tier):
    names = feature_names(tier)
    inv = pd.read_csv(os.path.join(OUT, "inversion_rows.csv"))
    inv = inv[(inv.tier == tier) & inv.split.isin(REPORT) & (inv.auc < 0.5)]
    rows, top = [], []
    for split, g in inv.groupby("split"):
        cache = {}
        for _, r in g.iterrows():
            D = cache.setdefault(r.newcomer, load_split(tier, split, r.newcomer))
            idx = strat_idx(D["y_eval"], 8000, 7 + split)
            X, y = D["X_eval"][idx].astype(np.float64), D["y_eval"][idx]
            m = Member(tier, split, r.source, r.learner)
            a0 = auc_fast(m.logit(X), y)
            rng = np.random.default_rng(100 + split)
            res = []
            for j, n in enumerate(names):
                Xp = X.copy()
                Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
                a = auc_fast(m.logit(Xp), y)
                res.append(dict(tier=tier, split=split, pair=r.pair, source=r.source, learner=r.learner,
                                newcomer=r.newcomer, feature=n, auc0=a0, auc_perm=a,
                                toward_half=abs(a0 - 0.5) - abs(a - 0.5), fingerprint=n in FINGERPRINT))
            rows.extend(res)
            best = sorted(res, key=lambda x: -x["toward_half"])[:3]
            top.append(dict(tier=tier, split=split, pair=r.pair, auc0=a0,
                            **{f"f{k + 1}": b["feature"] for k, b in enumerate(best)},
                            **{f"d{k + 1}": b["toward_half"] for k, b in enumerate(best)},
                            fingerprint_top1=best[0]["fingerprint"], fingerprint_top3=any(b["fingerprint"] for b in best)))
        print(tier, split, len(g), "inverted detectors", flush=True)
    return rows, top


def main():
    os.makedirs(OUT, exist_ok=True)
    sp = univariate()
    pd.set_option("display.width", 250)
    print(sp[sp.tier == "R"].head(15).round(3).to_string())
    print(sp[sp.tier == "H"].round(3).to_string())
    rows, top = [], []
    for tier in ("R", "Rnf"):
        r, t = permutation(tier)
        rows += r
        top += t
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "attribution_rows.csv"), index=False)
    tp = pd.DataFrame(top)
    tp.to_csv(os.path.join(OUT, "attribution_top3.csv"), index=False)
    summ = []
    for tier, g in tp.groupby("tier"):
        feats = pd.concat([g.f1, g.f2, g.f3]).value_counts()
        summ.append(dict(tier=tier, n_inverted_detector_splits=len(g),
                         share_fingerprint_top1=g.fingerprint_top1.mean(), share_fingerprint_top3=g.fingerprint_top3.mean(),
                         mean_drop_top1=g.d1.mean(), median_drop_top1=g.d1.median(),
                         top_features=";".join(f"{k}:{v}" for k, v in feats.head(10).items()),
                         top1_features=";".join(f"{k}:{v}" for k, v in g.f1.value_counts().head(8).items())))
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT, "attribution_summary.csv"), index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
