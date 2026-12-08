"""Q1: does a member's orientation on a newcomer depend on its training size and training randomness?

Tier R, splits 1-2.  Every member is retrained (LightGBM and MLP, settings of src/scorers.py) in four
variants, evaluated on every other corpus's evaluation role:
  full_s0   all training flows of the member role (30,000, or fewer where the corpus is smaller), seed 1000+split
  full_s1   same flows, seed 2000+split (training randomness only)
  n5k_a     a stratified random subsample of 5,000 training flows, seed 1000+split
  n5k_b     a second, independent subsample of 5,000 flows, seed 2000+split
Outputs (results/q1/): trainsize_rows.csv, trainsize_summary.csv, and retrained scores on the newcomer
roles (unl, probe, eval) in retrain_scores_split{s}.npz with keys '{M}:{l}|{variant}|{T}|{role}'
(for the threat and re-orientation experiments).
usage: python3 experiments/exp_q1_trainsize.py
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import auc_fast  # noqa: E402
from scorers import CORPORA, MLPScorer, gbt_model, load_split  # noqa: E402

OUT = os.path.join(ROOT, "results", "q1")
TIER = "R"


def subsample(y, n, seed):
    rng = np.random.default_rng(seed)
    if n >= len(y):
        return np.arange(len(y))
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    n1 = int(round(n * len(i1) / len(y)))
    return np.sort(np.concatenate([rng.choice(i1, n1, replace=False), rng.choice(i0, n - n1, replace=False)]))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for split in (1, 2):
        C = CORPORA[TIER]
        D = {c: load_split(TIER, split, c) for c in C}
        store = {}
        for M in C:
            Xtr, ytr = D[M]["X_train"], D[M]["y_train"]
            variants = {"full_s0": (np.arange(len(ytr)), 1000 + split), "full_s1": (np.arange(len(ytr)), 2000 + split),
                        "n5k_a": (subsample(ytr, 5000, 1000 + split), 1000 + split),
                        "n5k_b": (subsample(ytr, 5000, 2000 + split), 2000 + split)}
            for vname, (idx, seed) in variants.items():
                gbt = gbt_model(seed).fit(Xtr[idx], ytr[idx])
                mlp = MLPScorer(TIER, seed).fit(Xtr[idx], ytr[idx])
                for T in C:
                    if T == M:
                        continue
                    for role in ("unl", "probe", "eval"):
                        X = D[T][f"X_{role}"]
                        store[f"{M}:gbt|{vname}|{T}|{role}"] = gbt.predict(X, raw_score=True).astype(np.float32)
                        store[f"{M}:mlp|{vname}|{T}|{role}"] = mlp.logit(X).astype(np.float32)
                    for l in ("gbt", "mlp"):
                        rows.append(dict(tier=TIER, split=split, source=M, learner=l, newcomer=T,
                                         pair=f"{M}:{l}->{T}", variant=vname, n_train=len(idx),
                                         auc=auc_fast(store[f"{M}:{l}|{vname}|{T}|eval"], D[T]["y_eval"])))
            print(split, M, flush=True)
        np.savez_compressed(os.path.join(OUT, f"retrain_scores_split{split}.npz"), **store)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "trainsize_rows.csv"), index=False)
    w = df.pivot_table(index=["split", "pair"], columns="variant", values="auc").reset_index()
    out = []
    for a, b, label in (("full_s0", "full_s1", "seed only (full size)"), ("n5k_a", "n5k_b", "two 5,000-flow subsamples"),
                        ("full_s0", "n5k_a", "full vs 5,000 (same seed)"), ("full_s1", "n5k_b", "full vs 5,000 (second seed)")):
        flip = (np.sign(w[a] - 0.5) != np.sign(w[b] - 0.5))
        out.append(dict(comparison=label, a=a, b=b, n_pair_splits=len(w), orientation_changes=int(flip.sum()),
                        share_changes=float(flip.mean()), mean_abs_diff=float(np.mean(np.abs(w[a] - w[b]))),
                        max_abs_diff=float(np.max(np.abs(w[a] - w[b]))),
                        inverted_a=int((w[a] < 0.5).sum()), inverted_b=int((w[b] < 0.5).sum())))
    summ = pd.DataFrame(out)
    summ.to_csv(os.path.join(OUT, "trainsize_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    # the cached detectors must agree with full_s0 (same flows, same seed)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from context import _scores
    chk = []
    for split in (1, 2):
        sc = _scores(TIER, split)
        for _, r in df[(df.split == split) & (df.variant == "full_s0")].iterrows():
            yv = load_split(TIER, split, r.newcomer)["y_eval"]
            chk.append(abs(auc_fast(sc[f"{r.source}:{r.learner}|{r.newcomer}|eval"], yv) - r.auc))
    print("max |AUC(cache) - AUC(full_s0 retrain)| =", max(chk))


if __name__ == "__main__":
    main()
