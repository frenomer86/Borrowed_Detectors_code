"""Q2: orientation of every zero-label score a newcomer can build.

Tiers R, Rnf, H; every split; every newcomer.  Coalition-based scores for every coalition:
  native fusion  mean of the member learners' rank scores (ranks fitted on U)
  SUMMA          SUMMA weights on the member rank scores, majority-sign convention (baselines.summa_direction)
  pooled         logit of the pooled LightGBM trained on the union of the coalition members' training roles
Newcomer-only score (one per newcomer and split):
  isolation forest  sklearn IsolationForest (200 trees, max_samples 256) fitted on U, signed-log features
                    for the NetFlow tiers; higher = more anomalous = attack (the usual convention)
AUC on the newcomer's evaluation role; orientation correct when AUC >= 1/2.
Outputs (results/q2/): zero_label_rows.csv, zero_label_summary.csv
usage: python3 experiments/exp_q2_zero_label.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from baselines import summa_direction  # noqa: E402
from context import Ctx, _data, _scores, configs  # noqa: E402
from core import SQ12, RankTransform, auc_fast  # noqa: E402
from scorers import CORPORA, load_split, slog  # noqa: E402

OUT = os.path.join(ROOT, "results", "q2")
TIERS = ["R", "Rnf", "H"]
REPORT = [1, 2, 3, 4]


def iforest_auc(tier, split, T):
    from sklearn.ensemble import IsolationForest
    D = load_split(tier, split, T)
    f = (lambda X: slog(X)) if tier.startswith("R") else (lambda X: np.asarray(X, dtype=np.float64))
    m = IsolationForest(n_estimators=200, max_samples=256, random_state=1000 + split, n_jobs=1).fit(f(D["X_unl"]))
    return auc_fast(-m.score_samples(f(D["X_eval"])), D["y_eval"])


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for tier in TIERS:
        for split in range(5):
            if not os.path.exists(os.path.join(ROOT, "cache", tier, f"split{split}", "scores.npz")):
                continue
            for T in CORPORA[tier]:
                rows.append(dict(tier=tier, split=split, newcomer=T, coalition="", k=0, score="Isolation forest",
                                 auc=iforest_auc(tier, split, T)))
            for T, S in configs(tier):
                ctx = Ctx(tier, split, T, S)
                names = ctx.members
                zu, ze = ctx.z("unl", names), ctx.z("eval", names)
                Re = np.column_stack([SQ12 * (RankTransform(zu[k])(ze[k]) - 0.5) for k in names])
                ye = ctx.y("eval")
                key = dict(tier=tier, split=split, newcomer=T, coalition="+".join(S), k=len(S))
                rows.append(dict(key, score="Native fusion", auc=auc_fast(Re.mean(1), ye)))
                rows.append(dict(key, score="SUMMA", auc=auc_fast(Re @ summa_direction(ctx, names), ye)))
                rows.append(dict(key, score="Pooled", auc=auc_fast(ctx.z("eval", [ctx.pooled])[ctx.pooled], ye)))
            _scores.cache_clear()
            _data.cache_clear()
            print(tier, split, flush=True)
    df = pd.DataFrame(rows)
    df["inverted"] = df.auc < 0.5
    df.to_csv(os.path.join(OUT, "zero_label_rows.csv"), index=False)
    d = df[df.split.isin(REPORT)]
    full = d[(d.k == 3) | (d.score == "Isolation forest")]
    s1 = full.groupby(["tier", "score", "newcomer"]).agg(mean_auc=("auc", "mean"), min_auc=("auc", "min"),
                                                         max_auc=("auc", "max"), inverted_splits=("inverted", "sum")).reset_index()
    s1["scope"] = "full coalition"
    s2 = d.groupby(["tier", "score"]).agg(mean_auc=("auc", "mean"), share_inverted=("inverted", "mean"),
                                          n=("auc", "size")).reset_index()
    s1.to_csv(os.path.join(OUT, "zero_label_summary.csv"), index=False)
    s2.to_csv(os.path.join(OUT, "zero_label_overall.csv"), index=False)
    pd.set_option("display.width", 220)
    print(s1.round(3).to_string())
    print(s2.round(3).to_string())


if __name__ == "__main__":
    main()
