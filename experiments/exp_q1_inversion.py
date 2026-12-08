"""Q1: how often are borrowed detectors inverted, and how stable is their orientation?

For every data variant with a scorer cache (R, Rnf, H, Rc, Hc, Rt) and every split, the AUC of each
member learner (gradient-boosted ensemble and perceptron of every corpus) on every other corpus's
evaluation role.  Reporting splits are 1-4; split 0 (tuning) is kept in the rows but not in summaries.

Outputs (results/q1/):
  inversion_rows.csv     tier, split, source, learner, newcomer, auc
  inversion_pairs.csv    per tier and learner-newcomer pair over splits 1-4: mean, min, max AUC,
                         number of inverted splits, orientation changes across splits
  inversion_counts.csv   per tier: inverted pairs per split (of 24), mean / min / max over splits 1-4,
                         pairs inverted on average, pairs whose orientation changes across splits
  rnf_vanish.csv         R inversions (pair-split level and pair-mean level) that vanish in Rnf
usage: python3 experiments/exp_q1_inversion.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from context import _scores  # noqa: E402
from core import auc_fast  # noqa: E402
from scorers import CORPORA, load_split  # noqa: E402

OUT = os.path.join(ROOT, "results", "q1")
TIERS = ["R", "Rnf", "H", "Rc", "Hc", "Rt"]
REPORT = [1, 2, 3, 4]


def available(tier):
    return [s for s in range(5) if os.path.exists(os.path.join(ROOT, "cache", tier, f"split{s}", "scores.npz"))]


def rows_for(tier):
    rows = []
    for split in available(tier):
        sc = _scores(tier, split)
        C = CORPORA[tier]
        ye = {T: load_split(tier, split, T)["y_eval"] for T in C}
        for M in C:
            for T in C:
                if T == M:
                    continue
                for l in ("gbt", "mlp"):
                    rows.append(dict(tier=tier, split=split, source=M, learner=l, newcomer=T,
                                     pair=f"{M}:{l}->{T}", auc=auc_fast(sc[f"{M}:{l}|{T}|eval"], ye[T])))
        _scores.cache_clear()
    return rows


def pair_table(df):
    d = df[df.split.isin(REPORT)]
    g = d.groupby(["tier", "pair", "source", "learner", "newcomer"])
    t = pd.DataFrame({"n_splits": g.size(), "mean_auc": g.auc.mean(), "min_auc": g.auc.min(),
                      "max_auc": g.auc.max(), "n_inverted": g.auc.apply(lambda x: int((x < 0.5).sum()))}).reset_index()
    t["changes_orientation"] = (t.n_inverted > 0) & (t.n_inverted < t.n_splits)
    t["inverted_on_mean"] = t.mean_auc < 0.5
    return t


def count_table(df, pairs):
    out = []
    for tier, d in df[df.split.isin(REPORT)].groupby("tier"):
        per = d.groupby("split").auc.apply(lambda x: int((x < 0.5).sum()))
        p = pairs[pairs.tier == tier]
        out.append(dict(tier=tier, n_splits=len(per), n_pairs=int(d.groupby("split").size().iloc[0]),
                        inverted_mean=per.mean(), inverted_min=int(per.min()), inverted_max=int(per.max()),
                        inverted_per_split=";".join(f"{s}:{v}" for s, v in per.items()),
                        pairs_inverted_on_mean=int(p.inverted_on_mean.sum()),
                        pairs_inverted_every_split=int((p.n_inverted == p.n_splits).sum()),
                        pairs_changing_orientation=int(p.changes_orientation.sum()),
                        share_changing=p.changes_orientation.mean(),
                        mean_auc_inverted_on_mean=p.loc[p.inverted_on_mean, "mean_auc"].mean(),
                        min_pair_mean_auc=p.mean_auc.min()))
    return pd.DataFrame(out)


def rnf_vanish(df):
    if not {"R", "Rnf"} <= set(df.tier):
        return pd.DataFrame()
    a = df[(df.tier == "R") & df.split.isin(REPORT)].set_index(["split", "pair"]).auc
    b = df[(df.tier == "Rnf") & df.split.isin(REPORT)].set_index(["split", "pair"]).auc
    m = pd.concat([a.rename("R"), b.rename("Rnf")], axis=1).dropna()
    inv = m[m.R < 0.5]
    pm = m.groupby("pair").mean()
    pinv = pm[pm.R < 0.5]
    rows = [dict(level="pair-split", n_inverted_R=len(inv), vanish_in_Rnf=int((inv.Rnf >= 0.5).sum()),
                 share_vanish=float((inv.Rnf >= 0.5).mean()), n_inverted_Rnf=int((m.Rnf < 0.5).sum()),
                 new_in_Rnf=int(((m.R >= 0.5) & (m.Rnf < 0.5)).sum())),
            dict(level="pair-mean", n_inverted_R=len(pinv), vanish_in_Rnf=int((pinv.Rnf >= 0.5).sum()),
                 share_vanish=float((pinv.Rnf >= 0.5).mean()), n_inverted_Rnf=int((pm.Rnf < 0.5).sum()),
                 new_in_Rnf=int(((pm.R >= 0.5) & (pm.Rnf < 0.5)).sum()))]
    out = pd.DataFrame(rows)
    pm.reset_index().to_csv(os.path.join(OUT, "rnf_pair_means.csv"), index=False)
    return out


def main(tiers=None):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for t in tiers or TIERS:
        if available(t):
            rows.extend(rows_for(t))
            print(t, "splits", available(t), flush=True)
        else:
            print(t, "no cache yet", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "inversion_rows.csv"), index=False)
    pairs = pair_table(df)
    pairs.to_csv(os.path.join(OUT, "inversion_pairs.csv"), index=False)
    counts = count_table(df, pairs)
    counts.to_csv(os.path.join(OUT, "inversion_counts.csv"), index=False)
    van = rnf_vanish(df)
    van.to_csv(os.path.join(OUT, "rnf_vanish.csv"), index=False)
    pd.set_option("display.width", 250)
    print(counts.round(3).to_string())
    print(van.to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or None)
