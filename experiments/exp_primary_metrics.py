"""Operating-point and multiplicity-weighted metrics of the systems behind the primary comparisons.

For tiers R, Rnf and H, reporting splits 1-4, every configuration (newcomer x coalition) and the budgets
b in {0, 10, 20, 50, 100, 200, 500} (budgets above the probe pool are skipped, as in run_grid.py), the
predictions of seven systems are recomputed with the frozen split-0 settings and the functions the main grid
uses (experiments/run_grid.get_systems):

  Newcomer-only head, Certified joint head, Sign-constrained joint head,
  Matched control (all channels, no polarity), SNI-CIDS as published, SNI-CIDS + local channels,
  Pooled fine-tuning.

Every recomputed AUC is checked against results/store.parquet for the same key (tier, split, newcomer,
coalition, system, budget); the script stops with exit code 2 at the first unit whose AUC differs by more
than 1e-9.  Per prediction it records
  auc, ap, f1            as in the store (core.metrics; F1 at the threshold 0.5 of each system's output)
  tpr_at_fpr1/01         true-positive rate at FPR 1% and 0.1%, threshold set on the evaluation benign
                         scores (exp_q4_common.tpr_at, as in the Q4 and Q5 experiments)
  auc_weighted           AUC with every evaluation row weighted by the number of pooled flows it stands for
                         (pool multiplicity of its (vector, label) pair, experiments/build_eval_multiplicity.py)
  f1_weighted            F1 at 0.5 with the same weights; its class balance is that of the evaluation role's rows
                         weighted by their pool multiplicity, not the capture's natural attack rate (the roles have
                         planned attack rates and the pools are class-stratified samples), whereas AUC is unaffected
                         by any weight that is constant within a class
  probe_case             'no labels' (b = 0), 'one-class fallback' (the probe holds one class: every system
                         returns its fallback output) or 'fitted' (both classes; the head is fitted)
  system_case            the case reported by run_vane for the three heads of src/vane.py
Output: results/primary_metrics/rows.csv, one row per (tier, split, newcomer, coalition, system, budget).
The contrasts and intervals built on these rows are computed by experiments/exp_stats_extra.py.
Resumable: the CSV is rewritten after every (tier, split, newcomer) unit; finished units are skipped.  A system
whose rows are deleted from the CSV (e.g. after a change of its frozen setting) is recomputed alone.
usage: python3 experiments/exp_primary_metrics.py [TIER ...]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from build_eval_multiplicity import load_weights  # noqa: E402
from context import BUDGETS, Ctx, configs  # noqa: E402
from core import metrics  # noqa: E402
from exp_q4_common import load_partial, save_rows, tpr_at  # noqa: E402
from run_grid import get_systems  # noqa: E402
from scorers import CORPORA  # noqa: E402

OUT = os.path.join(ROOT, "results", "primary_metrics")
TIERS = ["R", "Rnf", "H"]
SPLITS = (1, 2, 3, 4)
TOL = 1e-9
# name in the manuscript -> name in the main grid and the store
SYSTEMS = {
    "Newcomer-only head": "Newcomer-only head",
    "Certified joint head": "VANE",
    "Sign-constrained joint head": "VANE sign-constrained",
    "Matched control (all channels, no polarity)": "Matched control (all channels, no polarity)",
    "SNI-CIDS as published": "SNI-CIDS as published",
    "SNI-CIDS + local channels": "SNI-CIDS + local channels",
    "Pooled fine-tuning": "Pooled fine-tuning",
}
UNIT = ["tier", "split", "newcomer"]


def f1_w(p, y, w):
    pred = np.asarray(p) >= 0.5
    y = np.asarray(y) == 1
    tp, fp, fn = w[pred & y].sum(), w[pred & ~y].sum(), w[~pred & y].sum()
    return float(2 * tp / (2 * tp + fp + fn)) if tp > 0 else 0.0


def store_auc(tiers):
    s = pd.read_parquet(os.path.join(ROOT, "results", "store.parquet"),
                        columns=["tier", "split", "T", "S", "system", "b", "auc"])
    s = s[s.tier.isin(tiers) & s.split.isin(SPLITS) & s.system.isin(list(SYSTEMS.values()))]
    return {(t, int(sp), T, S, sy, int(b)): a for t, sp, T, S, sy, b, a in s.itertuples(index=False, name=None)}


def main(tiers):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "rows.csv")
    rows, _ = load_partial(path, UNIT)
    have = {}
    for r in rows:
        have.setdefault((r["tier"], str(r["split"]), r["newcomer"]), set()).add(r["system"])
    fns = {**get_systems("vane"), **get_systems("base")}
    fns = {name: fns[store_name] for name, store_name in SYSTEMS.items()}
    ref = store_auc(tiers)
    t0 = time.time()
    for tier in tiers:
        for split in SPLITS:
            for T in CORPORA[tier]:
                todo = [n for n in SYSTEMS if n not in have.get((tier, str(split), T), set())]
                if not todo:
                    continue
                w = load_weights(tier, split, T)
                n_before = len(rows)
                bad = []
                for T_, S in [c for c in configs(tier) if c[0] == T]:
                    ctx = Ctx(tier, split, T_, S)
                    ye, yp_all = ctx.y("eval"), ctx.y("probe")
                    if w is not None and len(w) != len(ye):
                        raise RuntimeError(f"multiplicity of {tier} {split} {T} has {len(w)} rows, eval {len(ye)}")
                    budgets = [b for b in BUDGETS if b <= len(yp_all)]
                    for name in todo:
                        res = fns[name](ctx, budgets)
                        for b in budgets:
                            val = res.get(b)
                            if val is None:
                                continue
                            p, info = (val if isinstance(val, tuple) else (val, {}))
                            n1 = int(yp_all[:b].sum())
                            m = metrics(p, ye)
                            key = (tier, split, T, "+".join(S), SYSTEMS[name], b)
                            a_ref = ref.get(key, np.nan)
                            if not np.isfinite(a_ref) or abs(m["auc"] - a_ref) > TOL:
                                bad.append((key, m["auc"], a_ref))
                            tp1, _ = tpr_at(p, ye, 0.01)
                            tp01, _ = tpr_at(p, ye, 0.001)
                            row = dict(tier=tier, split=split, newcomer=T, coalition="+".join(S), k=len(S),
                                       system=name, store_system=SYSTEMS[name], budget=b, n1_probe=n1,
                                       probe_case=("no labels" if b == 0 else
                                                   "one-class fallback" if n1 in (0, b) else "fitted"),
                                       system_case=str(info.get("case", "")), auc=m["auc"], store_auc=a_ref,
                                       ap=m["ap"], f1=m["f1"], tpr_at_fpr1=tp1, tpr_at_fpr01=tp01,
                                       auc_weighted=(float(roc_auc_score(ye, p, sample_weight=w))
                                                     if w is not None else np.nan),
                                       f1_weighted=f1_w(p, ye, w) if w is not None else np.nan,
                                       eval_rows=len(ye), eval_flows=int(w.sum()) if w is not None else np.nan)
                            rows.append(row)
                if bad:
                    save_rows(rows[:n_before], path)
                    pd.DataFrame([dict(key=str(k), auc=a, store_auc=r) for k, a, r in bad]).to_csv(
                        os.path.join(OUT, "auc_mismatch.csv"), index=False)
                    print(f"STOP: {len(bad)} recomputed AUCs differ from the store, first: {bad[:3]}", flush=True)
                    sys.exit(2)
                save_rows(rows, path)
                print(tier, split, T, f"{len(todo)} systems", f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    save_rows(rows, path)
    print(f"{len(df)} rows; max |AUC - store| = {np.nanmax(np.abs(df.auc - df.store_auc)):.2e}")
    print(df[df.split.isin(SPLITS)].groupby(["tier", "system", "budget"])[["auc", "auc_weighted", "f1", "tpr_at_fpr1"]]
          .mean().unstack("budget").round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or TIERS)
