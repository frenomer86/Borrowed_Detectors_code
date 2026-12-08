"""Q3, label cost of orientation.

For every borrowed detector that is inverted on a newcomer (evaluation AUC below 1/2), tiers R, Rnf and H,
reporting splits 1-4: 200 random orders of the newcomer's probe pool, nested prefixes on a geometric grid
of budgets, and the share of orders whose probe Mann-Whitney AUC falls on the correct side of 1/2 (ties
and one-class probes count as failures).  b95 is the smallest budget from which that share stays at or
above 0.95.  Compared with
  upper bound (Proposition, random probe):  b_H = 2 log(4/eps) / (p u^2),   p = min(pi, 1 - pi),
  two-point lower bound (Le Cam, Bretagnolle-Huber):  b_L = log(1/(4 eps)) / KL_1(u, pi),
where KL_1 is an upper bound (chi-square) on the per-label Kullback-Leibler divergence between two
probe laws with the same score marginal and prevalence pi and utilities +u and -u (binary score with
P(S=1)=1/2, posterior pi +/- delta, delta = 4 pi (1-pi) u; defined when delta < min(pi, 1-pi)).
eps = 0.05.  The same is done for the coalition's native fusion score as shipped and, per full
coalition, for all member signs at once (union bound b_U = 2 log(4K/eps) / (p min_i u_i^2)).
A prevalence of 1% (PrevalenceView, one subsample) shows the 1/p growth.
usage: python3 experiments/exp_sign_cost.py
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from context import Ctx  # noqa: E402
from core import SQ12, RankTransform, auc_fast  # noqa: E402
from scorers import CORPORA  # noqa: E402
from views import PrevalenceView  # noqa: E402

OUT = os.path.join(ROOT, "results", "q3_signcost")
EPS = 0.05
N_ORD = 200
GRID = np.unique(np.round(np.geomspace(2, 5000, 46)).astype(int))


def b_upper(u, pi, eps=EPS, K=1):
    p = min(pi, 1 - pi)
    return 2 * np.log(4 * K / eps) / (p * u ** 2)


def kl1_upper(u, pi):
    d = 4 * pi * (1 - pi) * u
    if d >= min(pi, 1 - pi):
        return np.nan
    a, c = pi + d, pi - d
    chi = lambda x, z: (x - z) ** 2 / (z * (1 - z))  # noqa: E731  chi-square >= KL
    return 0.5 * (chi(a, c) + chi(c, a))


def b_lower(u, pi, eps=EPS):
    k = kl1_upper(u, pi)
    return np.log(1 / (4 * eps)) / k if np.isfinite(k) and k > 0 else np.nan


def correct_share(s, y, truth, rng, grid=GRID, n_ord=N_ORD, all_cols=False):
    """Share of random orders whose prefix probe AUC is on the side `truth` (+1/-1) of 1/2.
    s: (n,) or (n, K) scores; with K columns and all_cols=True the event is 'all K correct'."""
    n = len(y)
    S = s.reshape(n, -1)
    tr = np.atleast_1d(truth).astype(float)
    perms = np.array([rng.permutation(n) for _ in range(n_ord)])
    out = []
    for b in grid[grid <= n]:
        P = perms[:, :b]
        Y = y[P]
        n1 = Y.sum(1)
        n0 = b - n1
        ok_cls = (n1 > 0) & (n0 > 0)
        good = np.ones(n_ord, dtype=bool)
        for k in range(S.shape[1]):
            R = rankdata(S[:, k][P], axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                auc = ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            good &= ok_cls & (np.sign(auc - 0.5) == tr[k])
        out.append((int(b), float(good.mean())))
    return out


def b95(curve):
    bs = np.array([b for b, _ in curve])
    ps = np.array([p for _, p in curve])
    ok = ps >= 0.95
    for i in range(len(bs)):
        if ok[i:].all():
            return int(bs[i])
    return np.nan  # censored at the pool size


def run():
    rows, curves = [], []
    t0 = time.time()
    for tier in ("R", "Rnf", "H"):
        for split in (1, 2, 3, 4):
            for T in CORPORA[tier]:
                S = tuple(c for c in CORPORA[tier] if c != T)
                base = Ctx(tier, split, T, S)
                for rate in ("natural", 0.01):
                    ctx = base if rate == "natural" else PrevalenceView(base, 0.01, seed=split)
                    names = ctx.members
                    zu, zp, ze = ctx.z("unl", names), ctx.z("probe", names), ctx.z("eval", names)
                    yp, ye = ctx.y("probe"), ctx.y("eval")
                    pi = float(yp.mean())
                    rng = np.random.default_rng(10_000 * split + zlib.crc32(f"{tier}|{T}|{rate}".encode()) % 10_000)
                    us, truths = [], []
                    for k in names:
                        a_eval = auc_fast(ze[k], ye)
                        a_pool = auc_fast(zp[k], yp)
                        truth = np.sign(a_eval - 0.5)
                        us.append(abs(a_pool - 0.5))
                        truths.append(truth)
                        if a_eval >= 0.5:
                            continue
                        u = abs(a_pool - 0.5)
                        cur = correct_share(zp[k], yp, truth, rng)
                        rows.append(dict(tier=tier, split=split, newcomer=T, coalition="+".join(S), detector=k,
                                         kind="inverted detector", rate=str(rate), pi=pi, auc_eval=a_eval,
                                         auc_pool=a_pool, u=u, pool_side_agrees=bool(np.sign(a_pool - 0.5) == truth),
                                         b95=b95(cur), b_upper=b_upper(u, pi), b_lower=b_lower(u, pi),
                                         n_pool=len(yp)))
                        curves += [dict(tier=tier, split=split, newcomer=T, detector=k, rate=str(rate), b=b, p=p)
                                   for b, p in cur]
                    # all member signs at once (full coalition, every learner, inverted or not)
                    Z = np.column_stack([zp[k] for k in names])
                    tr = np.array(truths)
                    keep = np.array(us) >= 0.02  # signs of near-chance detectors are not worth buying
                    if keep.any():
                        cur = correct_share(Z[:, keep], yp, tr[keep], rng)
                        umin = float(np.min(np.array(us)[keep]))
                        rows.append(dict(tier=tier, split=split, newcomer=T, coalition="+".join(S),
                                         detector=f"all {int(keep.sum())} member signs", kind="all signs",
                                         rate=str(rate), pi=pi, u=umin, b95=b95(cur),
                                         b_upper=b_upper(umin, pi, K=int(keep.sum())), b_lower=b_lower(umin, pi),
                                         n_pool=len(yp)))
                    # native fusion as shipped (mean member rank, no reorientation)
                    f_p = np.mean([SQ12 * (RankTransform(zu[k])(zp[k]) - 0.5) for k in names], axis=0)
                    f_e = np.mean([SQ12 * (RankTransform(zu[k])(ze[k]) - 0.5) for k in names], axis=0)
                    a_e, a_p = auc_fast(f_e, ye), auc_fast(f_p, yp)
                    cur = correct_share(f_p, yp, np.sign(a_e - 0.5), rng)
                    u = abs(a_p - 0.5)
                    rows.append(dict(tier=tier, split=split, newcomer=T, coalition="+".join(S),
                                     detector="native fusion", kind="native fusion", rate=str(rate), pi=pi,
                                     auc_eval=a_e, auc_pool=a_p, u=u, b95=b95(cur), b_upper=b_upper(u, pi),
                                     b_lower=b_lower(u, pi), n_pool=len(yp)))
            print(tier, split, f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "sign_cost.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "sign_cost_curves.csv"), index=False)
    return df


def run_retrain():
    """Q5: labels to re-establish orientation after a member retrains (member retraining runs of Q1, tier R,
    splits 1-2: two seeds at full size and two 5,000-flow subsamples).  For each detector-newcomer pair and
    each transition old -> new, the new detector's orientation on the newcomer's evaluation role is compared
    with the old one; when it changed, the newcomer must buy the sign again, and b95 is measured on the
    probe pool for the retrained detector."""
    rows = []
    trans = [("full_s0", "full_s1", "reseed, full size"), ("full_s0", "n5k_a", "full size -> 5,000 flows"),
             ("n5k_a", "n5k_b", "new 5,000-flow sample")]
    for split in (1, 2):
        p = os.path.join(ROOT, "results", "q1", f"retrain_scores_split{split}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        keys = {tuple(k.split("|")) for k in d.files}
        pairs = sorted({(k[0], k[2]) for k in keys})
        for det, T in pairs:
            ctx = Ctx("R", split, T, ())
            yp, ye = ctx.y("probe"), ctx.y("eval")
            pi = float(yp.mean())
            for a, b_, lab in trans:
                ka, kb = f"{det}|{a}|{T}|eval", f"{det}|{b_}|{T}|eval"
                if ka not in d.files or kb not in d.files:
                    continue
                auc_a, auc_b = auc_fast(d[ka], ye), auc_fast(d[kb], ye)
                changed = np.sign(auc_a - 0.5) != np.sign(auc_b - 0.5)
                zp = d[f"{det}|{b_}|{T}|probe"]
                u = abs(auc_fast(zp, yp) - 0.5)
                b95v = np.nan
                if changed:
                    rng = np.random.default_rng(zlib.crc32(f"{split}|{det}|{T}|{lab}".encode()))
                    b95v = b95(correct_share(zp, yp, np.sign(auc_b - 0.5), rng))
                rows.append(dict(tier="R", split=split, newcomer=T, detector=det, transition=lab, auc_before=auc_a,
                                 auc_after=auc_b, orientation_changed=bool(changed), u_after=u, pi=pi,
                                 b95_resign=b95v, b_upper=b_upper(u, pi) if changed else np.nan,
                                 n_pool=len(yp)))
    out = os.path.join(ROOT, "results", "q5")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "retrain_resign.csv"), index=False)
    return df


if __name__ == "__main__":
    if "--retrain" in sys.argv:
        r = run_retrain()
        print(r.groupby("transition").agg(n=("orientation_changed", "size"), changed=("orientation_changed", "sum"),
                                          b95_median=("b95_resign", "median"), b95_max=("b95_resign", "max")))
        sys.exit(0)
    df = run()
    d = df[df.kind == "inverted detector"]
    g = d.groupby(["tier", "rate"])
    print(g.agg(n=("b95", "size"), censored=("b95", lambda x: int(x.isna().sum())), b95_median=("b95", "median"),
                u_median=("u", "median"), bH_median=("b_upper", "median"), bL_median=("b_lower", "median")).round(1))
    print("measured / upper bound (median):", (d.b95 / d.b_upper).groupby([d.tier, d.rate]).median().round(3))
    print(df[df.kind != "inverted detector"].groupby(["kind", "tier", "rate"]).b95.describe().round(1))
