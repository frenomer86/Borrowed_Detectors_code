"""Q2 prevalence sweep (tier R, also Rnf), single certification rule.

The newcomer's unlabelled, probe and evaluation roles are pooled and subsampled to attack rates
{0.01, 0.02, 0.05, 0.1, 0.2, 0.5} at a size fixed per newcomer (largest feasible at every rate, at most
20,000); two subsample draws per rate.  For every multi-member coalition: class share of the
cross-member rank covariance, direction quality against the oracle utilities, diagnostics
(diagnose(use_tetrad=True)) and certification.
Outputs (results/q2/): prevalence_rows.csv, prevalence_summary.csv
usage: python3 experiments/exp_q2_prevalence.py [TIER ...]
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from context import Ctx, _data, _scores, configs  # noqa: E402
from core import RankTransform, auc_fast, edges_from_groups  # noqa: E402
from diagnostics import diagnose  # noqa: E402
from exp_diag_real import direction_quality  # noqa: E402

OUT = os.path.join(ROOT, "results", "q2")
RATES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
REPS = 2
REPORT = [1, 2, 3, 4]


def main(tiers):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for tier in tiers:
        for split in range(5):
            if not os.path.exists(os.path.join(ROOT, "cache", tier, f"split{split}", "scores.npz")):
                continue
            for T, S in configs(tier):
                if len(S) < 2:
                    continue
                ctx = Ctx(tier, split, T, S)
                names = list(ctx.members)
                Z = {k: np.concatenate([ctx.z(r, names)[k] for r in ("unl", "probe", "eval")]) for k in names}
                y = np.concatenate([ctx.y(r) for r in ("unl", "probe", "eval")])
                ia, ib = np.where(y == 1)[0], np.where(y == 0)[0]
                n_fix = int(min(20000, min(min(len(ia) / p, len(ib) / (1 - p)) for p in RATES)))
                E = edges_from_groups(names, ctx.groups)
                for p in RATES:
                    for rep in range(REPS):
                        rng = np.random.default_rng(10_000 * split + 100 * rep + int(1000 * p))
                        n1 = max(2, int(round(p * n_fix)))
                        idx = np.concatenate([rng.choice(ia, n1, replace=False), rng.choice(ib, n_fix - n1, replace=False)])
                        yy = y[idx]
                        R = np.column_stack([RankTransform(Z[k][idx])(Z[k][idx]) for k in names])
                        d = diagnose(R, names, ctx.groups, n_boot=100, seed=rep)
                        uo = np.array([auc_fast(R[:, j], yy) - 0.5 for j in range(len(names))])
                        s, cos, sign_e, _ = direction_quality(d["u"], uo, E, len(S) == 2)
                        kap = yy.mean() * (1 - yy.mean())
                        Rc = R - R.mean(0)
                        C = Rc.T @ Rc / len(R)
                        cls = np.array([kap * uo[i] * uo[j] for i, j in E])
                        rem = np.array([C[i, j] for i, j in E]) - cls
                        rows.append(dict(tier=tier, split=split, newcomer=T, coalition="+".join(S), k=len(S), rate=p,
                                         rep=rep, n=n_fix, cos=cos, sign_acc_edges=sign_e, phi=d["phi"],
                                         frustration=d["frustration"], tetrad_rel=d["tetrad_rel"], status=d["status"],
                                         certified=d["status"] == "certified",
                                         class_share=float(np.sum(np.abs(cls)) / np.sum(np.abs(cls) + np.abs(rem))),
                                         mean_abs_class=float(np.mean(np.abs(cls))), mean_abs_rem=float(np.mean(np.abs(rem)))))
            _scores.cache_clear()
            _data.cache_clear()
            print(tier, split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "prevalence_rows.csv"), index=False)
    d = df[df.split.isin(REPORT)]
    g = d.groupby(["tier", "rate"])
    summ = pd.DataFrame({"n_runs": g.size(), "cos": g.cos.mean(), "sign_acc_edges": g.sign_acc_edges.mean(),
                         "phi": g.phi.mean(), "certified": g.certified.mean(), "class_share": g.class_share.mean(),
                         "mean_abs_class": g.mean_abs_class.mean(), "mean_abs_rem": g.mean_abs_rem.mean()}).reset_index()
    summ.to_csv(os.path.join(OUT, "prevalence_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print(summ.round(4).to_string())
    print(d.groupby(["tier", "rate", "k"]).certified.mean().unstack().round(3))


if __name__ == "__main__":
    main(sys.argv[1:] or ["R", "Rnf"])
