"""Q4, temporal drift.

Tier Rt (built by the dataset agent from FLOW_START_MILLISECONDS): the newcomer's unlabelled role and
probe pool come from the earliest 60% of its time range and its evaluation role from the latest 40%;
member roles are unchanged.  The same configurations are run on tier R (random roles) as the reference.
All coalitions, reporting splits 1-4.  Family overlap between probe and evaluation is recorded per
newcomer, split and budget: the share of evaluation attack flows whose family occurs among the attacks of
the probe prefix, and the Jaccard index of the attack-family sets of the whole probe pool and of the
evaluation role.
The cross-fitted tree channel is read from the scorer cache, as in the main grid, so the rows of systems that
the grid also runs on tier R or Rt equal the store's rows.
Resumable: the CSV is rewritten after every (split, newcomer) unit; finished units are skipped on restart and a
system whose rows were deleted (exp_q4_common.py drop) is recomputed alone.
usage: python3 experiments/exp_q4_temporal.py TIER [--test]     (TIER = Rt or R)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_q4_common import (MAIN, REPORT_SPLITS, ROOT, SYS_IF, SYS_LOCAL, cached_local_or_shared,  # noqa: E402
                           coalition_label, load_partial, metrics_ext, registry, run_systems, save_rows,
                           systems_present, _LOC)
from context import Ctx, configs  # noqa: E402

BUDGETS = [0, 20, 50, 200]
OUT = os.path.join(ROOT, "results", "q4")


def overlap(ctx, b):
    d = ctx.data()
    fe = d["fam_eval"][d["y_eval"] == 1]
    fp_pool = set(d["fam_probe"][d["y_probe"] == 1])
    fp_b = set(d["fam_probe"][:b][d["y_probe"][:b] == 1])
    fe_set = set(fe)
    jac = len(fp_pool & fe_set) / max(1, len(fp_pool | fe_set))
    cov = float(np.mean([f in fp_b for f in fe])) if len(fe) else np.nan
    return jac, cov


def run(tier, test=False):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"temporal_{tier}{'_test' if test else ''}.csv")
    reg = registry(which=MAIN + [SYS_IF, SYS_LOCAL])
    rows, done = load_partial(path, ["split", "newcomer"])
    have = systems_present(rows, ["split", "newcomer"])
    t0 = time.time()
    for split in ((1,) if test else REPORT_SPLITS):
        cfgs = configs(tier)
        if test:
            cfgs = [c for c in cfgs if len(c[1]) == 3][:1]
        for T0 in dict.fromkeys(T for T, _ in cfgs):
            reg_u = {k: v for k, v in reg.items() if k not in have.get((str(split), str(T0)), set())}
            if not reg_u:
                continue
            for T, S in [c for c in cfgs if c[0] == T0]:
                ctx = cached_local_or_shared(Ctx(tier, split, T, S), (tier, split, T, "base"))
                ye = ctx.y("eval")
                res = run_systems(ctx, BUDGETS, reg_u)
                for name, r in res.items():
                    for b, p in r.items():
                        m, _ = metrics_ext(p, ye)
                        jac, cov = overlap(ctx, b)
                        rows.append(dict(tier=tier, split=split, newcomer=T, coalition=coalition_label(S), k=len(S),
                                         system=name, budget=b, pi_eval=float(ye.mean()),
                                         n1_probe=int(ctx.y("probe")[:b].sum()), family_jaccard_pool_eval=jac,
                                         eval_attacks_family_in_probe=cov, **m))
            _LOC.clear()
            print(tier, split, T0, f"{time.time() - t0:.0f}s", flush=True)
            save_rows(rows, path)
    save_rows(rows, path)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run(sys.argv[1], "--test" in sys.argv)
    print(df.pivot_table(index="system", columns="budget", values=["auc", "tpr_fpr1"], aggfunc="mean").round(3))
