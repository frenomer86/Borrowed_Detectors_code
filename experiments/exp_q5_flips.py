"""Q5, label flips in small attack-enriched probes.

Attack-enriched probes (alternating attack and benign flows, natural prevalence of the pools) at b in
{20, 50}; the first 1, 2 or 3 attack flows in probe order are relabelled benign (missed alerts).  Full
coalitions, tiers R and H, reporting splits 1-4.
Resumable: the CSV is rewritten after every (tier, split, newcomer) unit; finished units are skipped and a system
whose rows were deleted (exp_q4_common.py drop) is recomputed alone.
usage: python3 experiments/exp_q5_flips.py [--test]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_q4_common import (MAIN, REPORT_SPLITS, ROOT, SYS_IF, SYS_LOCAL, coalition_label, load_partial,  # noqa: E402
                           metrics_ext, registry, run_systems, save_rows, share_local, systems_present, _LOC)
from exp_q4_prevalence import enriched_order  # noqa: E402
from context import Ctx  # noqa: E402
from scorers import CORPORA  # noqa: E402
from views import ProbeView  # noqa: E402

BUDGETS = [20, 50]
OUT = os.path.join(ROOT, "results", "q5")


def run(test=False):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"label_flips{'_test' if test else ''}.csv")
    reg = registry(which=MAIN + [SYS_IF, SYS_LOCAL])
    rows, done = load_partial(path, ["tier", "split", "newcomer"])
    have = systems_present(rows, ["tier", "split", "newcomer"])
    t0 = time.time()
    for tier in (("R",) if test else ("R", "H")):
        for split in ((1,) if test else REPORT_SPLITS):
            for T in (CORPORA[tier][:1] if test else CORPORA[tier]):
                reg_u = {k: v for k, v in reg.items() if k not in have.get((tier, str(split), str(T)), set())}
                if not reg_u:
                    continue
                S = tuple(c for c in CORPORA[tier] if c != T)
                ctx = Ctx(tier, split, T, S)
                order = enriched_order(ctx.y("probe"), np.random.default_rng(1000 * split + 5))
                for k in (0, 1, 2, 3):
                    v = ProbeView(ctx, order, flip_attacks=k, tag=f"enriched-flip{k}")
                    v.key = ctx.key
                    share_local(v, (tier, split, T, "flip", k))
                    yv = v.y("eval")
                    res = run_systems(v, BUDGETS, reg_u)
                    for name, r in res.items():
                        for b, p in r.items():
                            m, _ = metrics_ext(p, yv)
                            rows.append(dict(tier=tier, split=split, newcomer=T, coalition=coalition_label(S),
                                             system=name, budget=b, flips=k, n1_probe=int(v.y("probe")[:b].sum()),
                                             n1_true=int(ctx.y("probe")[order[:b]].sum()), **m))
                _LOC.clear()
                print(tier, split, T, f"{time.time() - t0:.0f}s", flush=True)
                save_rows(rows, path)
    save_rows(rows, path)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run("--test" in sys.argv)
    print(df.pivot_table(index=["tier", "system"], columns=["budget", "flips"], values="auc", aggfunc="mean").round(3)
          .to_string())
