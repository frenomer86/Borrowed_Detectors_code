"""Q4, low prevalence and probe design, with zero-attack probes.

Prevalence: natural, 0.05 and 0.01 on the unlabelled role, the probe pool and the evaluation role
(PrevalenceView, three subsample seeds for 0.05 and 0.01).  Probe designs, all nested prefixes of a fixed
order of the probe pool:
  random       the pool in random order;
  enriched     attack and benign flows alternating, each drawn at random (half attacks while attacks
               last, benign only afterwards);
  alert        the analyst labels the flows the coalition alerts on first: the pool ranked by the native
               fusion score as shipped (mean member rank, higher = attack, no reorientation);
  alert-IF     the pool ranked by the newcomer's own Isolation Forest score on U.
Zero-attack probes (rate 0.01 only): random orders of the benign flows of the pool, so every prefix holds
no attack; systems then fall back to their zero-label output.
Full coalitions, tiers R and H, reporting splits 1-4.
Resumable: the CSV is rewritten after every (split, newcomer) unit; (rate, seed, design) cells whose systems are all
present are skipped, and a system whose rows were deleted (exp_q4_common.py drop) is recomputed alone.  The
alert-IF design ranks the pool by the tuned Isolation Forest, so its rows are deleted for every system when
that setting changes.
usage: python3 experiments/exp_q4_prevalence.py TIER [--test]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import gammaln

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_q4_common import (REPORT_SPLITS, ROOT, SYS_IF, SYS_LOCAL, MAIN, coalition_label, load_partial,  # noqa: E402
                           metrics_ext, registry, run_systems, save_rows, share_local, systems_present, _LOC)
from context import Ctx  # noqa: E402
from core import SQ12, RankTransform  # noqa: E402
from scorers import CORPORA  # noqa: E402
from views import PrevalenceView, ProbeView  # noqa: E402

BUDGETS = [0, 20, 50, 200, 500]
ZB = [20, 50, 200]
DESIGNS = ["random", "enriched", "alert", "alert-IF"]
RATES = [("natural", 0), (0.05, 0), (0.05, 1), (0.05, 2), (0.01, 0), (0.01, 1), (0.01, 2)]
OUT = os.path.join(ROOT, "results", "q4")


def enriched_order(y, rng):
    pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
    k = min(len(pos), len(neg))
    head = np.empty(2 * k, dtype=int)
    head[0::2], head[1::2] = pos[:k], neg[:k]
    return np.concatenate([head, neg[k:], pos[k:]])


def alert_order(view):
    names = view.members
    zu, zp = view.z("unl", names), view.z("probe", names)
    f = np.mean([SQ12 * (RankTransform(zu[k])(zp[k]) - 0.5) for k in names], axis=0)
    return np.argsort(-f, kind="stable")


def if_order(view, max_samples=256):
    from baselines import _impute, _tf
    from sklearn.ensemble import IsolationForest
    Xu = view.X("unl")
    f = lambda A: _impute(_tf(view)(A), _tf(view)(Xu))  # noqa: E731
    forest = IsolationForest(n_estimators=100, max_samples=min(max_samples, len(Xu)), random_state=view.seed,
                             n_jobs=1).fit(f(Xu))
    return np.argsort(forest.score_samples(f(view.X("probe"))), kind="stable")  # most anomalous first


def p_no_attack(n_pos, n, b):
    """Probability that a random probe of b flows from a pool of n with n_pos attacks holds no attack."""
    if b > n - n_pos:
        return 0.0
    lg = gammaln(n - n_pos + 1) - gammaln(n - n_pos - b + 1) - gammaln(n + 1) + gammaln(n - b + 1)
    return float(np.exp(lg))


def run(tier, test=False):
    os.makedirs(OUT, exist_ok=True)
    tag = "_test" if test else ""
    path = os.path.join(OUT, f"prevalence_probe_{tier}{tag}.csv")
    reg = registry(which=MAIN + [SYS_IF, SYS_LOCAL])
    from exp_q4_common import load_tuned, _kw
    ms = _kw(load_tuned(), SYS_IF).get("max_samples", 256)
    rows, done = load_partial(path, ["split", "newcomer"])
    kcols = ["split", "newcomer", "rate", "rate_seed", "design"]
    have = systems_present(rows, kcols)
    t0 = time.time()
    for split in ((1,) if test else REPORT_SPLITS):
        for T in (CORPORA[tier][:1] if test else CORPORA[tier]):
            S = tuple(c for c in CORPORA[tier] if c != T)
            ctx = Ctx(tier, split, T, S)
            n_run = 0
            for rate, seed in (RATES[:1] + RATES[4:5] if test else RATES):
                names = DESIGNS + (["zero-attack"] if rate == 0.01 else [])
                todo = {d: {k: v for k, v in reg.items()
                            if k not in have.get((str(split), str(T), str(rate), str(seed), d), set())} for d in names}
                if not any(todo.values()):
                    continue
                pv = ctx if rate == "natural" else PrevalenceView(ctx, rate, seed=1000 * split + 17 * seed)
                yp_pool = pv.y("probe")
                rng = np.random.default_rng(1000 * split + 31 * seed + 7)
                designs = {"random": np.arange(len(yp_pool)), "enriched": enriched_order(yp_pool, rng),
                           "alert": alert_order(pv), "alert-IF": if_order(pv, ms)}
                if rate == 0.01:
                    designs["zero-attack"] = rng.permutation(np.flatnonzero(yp_pool == 0))
                for dname, order in designs.items():
                    if not todo[dname]:
                        continue
                    n_run += 1
                    v = ProbeView(pv, order, tag=dname)
                    v.key = pv.key  # the diagnostics depend on the unlabelled role only
                    share_local(v, (tier, split, T, str(rate), seed, dname))
                    buds = ZB if dname == "zero-attack" else BUDGETS
                    yv, fam = v.y("eval"), v.fam("eval")
                    res = run_systems(v, buds, todo[dname])
                    for name, r in res.items():
                        for b, p in r.items():
                            m, _ = metrics_ext(p, yv)
                            rows.append(dict(tier=tier, split=split, newcomer=T, coalition=coalition_label(S),
                                             system=name, budget=b, rate=str(rate), rate_seed=seed, design=dname,
                                             pi_eval=float(yv.mean()), n_pos_pool=int(yp_pool.sum()),
                                             n1_probe=int(v.y("probe")[:b].sum()),
                                             p_no_attack_random=p_no_attack(int(yp_pool.sum()), len(yp_pool), b),
                                             **m))
                _LOC.clear()
            if n_run:
                print(tier, split, T, f"{time.time() - t0:.0f}s", flush=True)
                save_rows(rows, path)
    save_rows(rows, path)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run(sys.argv[1], "--test" in sys.argv)
    print(df.pivot_table(index=["rate", "design", "system"], columns="budget", values="auc", aggfunc="mean").round(3)
          .to_string())
