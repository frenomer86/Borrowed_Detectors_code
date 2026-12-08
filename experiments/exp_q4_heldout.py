"""Q4, attack families absent from the probe.

For every attack family with at least 30 evaluation flows, the probe pool loses every flow of that family
(FamilyHeldOut), and evaluation keeps the benign flows and that family only, so AUC and the recall at
FPR 1% measure detection of an attack the newcomer never labeled.  Coalitions: the full coalition and
each single member.  A family is "seen by the coalition" when its canonical name occurs among the attack
families of at least one member's training role (that is where borrowing could help).
Resumable: the CSV is rewritten after every (split, newcomer) unit; finished units are skipped on restart and a
system whose rows were deleted (exp_q4_common.py drop) is recomputed alone.
usage: python3 experiments/exp_q4_heldout.py TIER [--test]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_q4_common import (MAIN, REPORT_SPLITS, ROOT, coalition_label, load_partial, load_tuned, metrics_ext,  # noqa: E402
                           registry, run_systems, save_rows, share_local, systems_present, _LOC)
from context import Ctx  # noqa: E402
from scorers import CORPORA  # noqa: E402
from views import FamilyHeldOut  # noqa: E402

BUDGETS = [20, 50, 200]
OUT = os.path.join(ROOT, "results", "q4")

_CANON = [
    ("ddos", ("ddos",)),
    ("dos", ("dos", "neptune", "smurf", "teardrop", "pod", "land", "apache2", "processtable", "udpstorm",
             "mailbomb", "back")),
    ("scan", ("recon", "scan", "portsweep", "ipsweep", "nmap", "satan", "mscan", "saint")),
    ("xss", ("xss",)),
    ("injection", ("injection", "sql")),
    ("bruteforce", ("password", "brute", "patator", "guess_passwd", "ftp_write")),
    ("backdoor", ("backdoor",)),
    ("bot", ("bot",)),
    ("infiltration", ("infilt",)),
]


def canon(f):
    s = str(f).lower()
    if s in ("back",):
        return "dos"
    for c, keys in _CANON:
        if any(k in s for k in keys):
            return c
    return s


def coalition_families(ctx):
    fams = set()
    for M in ctx.S:
        d = ctx.data(M)
        fams |= {canon(f) for f in np.unique(d["fam_train"][d["y_train"] == 1])}
    return fams


def run(tier, test=False):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"heldout_family_{tier}{'_test' if test else ''}.csv")
    reg = registry(which=MAIN)
    rows, done = load_partial(path, ["split", "newcomer"])
    have = systems_present(rows, ["split", "newcomer"])
    t0 = time.time()
    splits = (1,) if test else REPORT_SPLITS
    for split in splits:
        for T in CORPORA[tier]:
            reg_u = {k: v for k, v in reg.items() if k not in have.get((str(split), str(T)), set())}
            if not reg_u:
                continue
            others = [c for c in CORPORA[tier] if c != T]
            coals = [tuple(others)] + [(m,) for m in others]
            base = Ctx(tier, split, T, coals[0])
            d = base.data()
            fe = d["fam_eval"][d["y_eval"] == 1]
            fams, cnt = np.unique(fe, return_counts=True)
            fams = [f for f, c in zip(fams, cnt) if c >= 30]
            if test:
                fams = fams[:1]
            for fam in fams:
                for S in (coals[:1] if test else coals):
                    ctx = Ctx(tier, split, T, S)
                    v = share_local(FamilyHeldOut(ctx, fam), (tier, split, T, "heldout", str(fam)))
                    seen = canon(fam) in coalition_families(ctx)
                    yv = v.y("eval")
                    res = run_systems(v, BUDGETS, reg_u)
                    for name, r in res.items():
                        for b, p in r.items():
                            m, _ = metrics_ext(p, yv)
                            rows.append(dict(tier=tier, split=split, newcomer=T, coalition=coalition_label(S),
                                             k=len(S), system=name, budget=b, family=str(fam),
                                             family_canon=canon(fam), seen_by_coalition=seen,
                                             n_family_eval=int(yv.sum()),
                                             n1_probe=int(v.y("probe")[:b].sum()), **m))
                print(tier, split, T, fam, f"{time.time() - t0:.0f}s", flush=True)
            _LOC.clear()
            save_rows(rows, path)
    save_rows(rows, path)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tier = sys.argv[1]
    test = "--test" in sys.argv
    df = run(tier, test)
    print(df.pivot_table(index=["k", "system"], columns="budget", values=["auc", "tpr_fpr1"], aggfunc="mean").round(3))
    print("tuned settings used:", {k: v for k, v in load_tuned().items()} if not test else "")
