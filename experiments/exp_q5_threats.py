"""Q5, malicious members (threats T1, T1s, T1c and T2).

T1 (inverted member): the first member of the full coalition ships both detectors negated on every flow
it scores, its hold-outs included, so the coalition prior and the SNI-CIDS initialisation see the
inversion too.
T1s (selective inversion): the same member keeps its hold-out outputs honest, since they set the coalition
prior and the stacking weights, and negates its scores only on the newcomer's flows (unlabelled role,
probe pool and evaluation role).
T1c (collusion): the first two members of the three-member coalition apply T1s together, so they also
form the majority that anchors the unlabelled synchronisation.
T2 (backdoor): the first member's detectors score one attack family as benign, i.e. flows of that family
receive logits drawn from the member's own benign-score distribution on the same role.  The family is the
most frequent canonical family of the member's training attacks that also occurs among the newcomer's
evaluation attacks; when there is none, the newcomer's most frequent evaluation family is used and the
row is marked.
Tiers R and H, reporting splits 1-4, clean runs on the same configurations for paired differences; tier Rs
(positive control: the newcomer's coalition is the other three random parts of its own capture), splits 1-4,
with T1, T1s and T1c only.  Every
condition uses the clean configuration's cross-fitted tree channel (from the scorer cache; the probe and
evaluation flows are untouched by the threats), so the clean rows equal the store's and a difference
between conditions comes from the tampered scores alone.
Resumable: the CSV is rewritten after every (tier, split, newcomer) unit; finished units are skipped and a system
whose rows were deleted (exp_q4_common.py drop) is recomputed alone.
usage: python3 experiments/exp_q5_threats.py [--test] [TIER ...]   (default tiers R H Rs)
"""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_q4_common import (MAIN, REPORT_SPLITS, ROOT, SYS_LOCAL, cached_local_or_shared, coalition_label,  # noqa: E402
                           load_partial, metrics_ext, registry, run_systems, save_rows, systems_present, _LOC)
from context import Ctx  # noqa: E402
from scorers import CORPORA, peers, tier_splits  # noqa: E402
from views import MemberTamper, canon  # noqa: E402

BUDGETS = [0, 20, 50, 200]
OUT = os.path.join(ROOT, "results", "q5")
CONDITIONS = ["clean", "T1 inverted member", "T1s selective inversion", "T1c two colluding members",
              "T2 backdoored member"]


def backdoor_family(ctx, member):
    d_m, d_t = ctx.data(member), ctx.data()
    tr = collections.Counter(canon(f) for f in d_m["fam_train"][d_m["y_train"] == 1])
    ev = collections.Counter(canon(f) for f in d_t["fam_eval"][d_t["y_eval"] == 1])
    common = [f for f, _ in tr.most_common() if ev.get(f, 0) > 0]
    if common:
        return common[0], True
    return ev.most_common(1)[0][0], False


TIERS = ("R", "H", "Rs")
# tier Rs (positive control: random parts of one capture as members): the inversion threats only
TIER_CONDITIONS = {"Rs": ["clean", "T1 inverted member", "T1s selective inversion", "T1c two colluding members"]}


def threat_views(ctx, S, fam, split):
    bad, pair = S[0], tuple(S[:2])
    return {"clean": (ctx, ""),
            "T1 inverted member": (MemberTamper(ctx, bad, "invert", seed=split), bad),
            "T1s selective inversion": (MemberTamper(ctx, bad, "invert", seed=split, tamper_hold=False), bad),
            "T1c two colluding members": (MemberTamper(ctx, pair, "invert", seed=split, tamper_hold=False),
                                          "+".join(pair)),
            "T2 backdoored member": (MemberTamper(ctx, bad, "backdoor", family=fam, seed=split), bad)}


def run(test=False, tiers=TIERS):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"threats{'_test' if test else ''}.csv")
    reg = registry(which=MAIN + [SYS_LOCAL])
    rows, done = load_partial(path, ["tier", "split", "newcomer"])
    have = systems_present(rows, ["tier", "split", "newcomer"])
    t0 = time.time()
    for tier in (("R",) if test else tiers):
        for split in ((1,) if test else [s_ for s_ in REPORT_SPLITS if s_ in tier_splits(tier)]):
            for T in (CORPORA[tier][:2] if test else CORPORA[tier]):
                reg_u = {k: v for k, v in reg.items() if k not in have.get((tier, str(split), str(T)), set())}
                if not reg_u:
                    continue
                S = tuple(peers(tier, T))   # full coalition: every other corpus (in Rs: the other parts of T's capture)
                ctx = cached_local_or_shared(Ctx(tier, split, T, S), (tier, split, T, "base"))
                fam, shared = backdoor_family(ctx, S[0])
                ye = ctx.y("eval")
                fe = np.array([canon(f) for f in ctx.data()["fam_eval"]])
                n_fam = int(((fe == fam) & (ye == 1)).sum())
                conds = TIER_CONDITIONS.get(tier, CONDITIONS)
                for cond, (v, bad) in threat_views(ctx, S, fam, split).items():
                    if cond not in conds:
                        continue
                    if cond != "clean":
                        v.local = ctx.local  # probe and evaluation flows are untouched by every threat
                    res = run_systems(v, BUDGETS, reg_u)
                    for name, r in res.items():
                        for b, p in r.items():
                            m, fr = metrics_ext(p, ye, fe)
                            rows.append(dict(tier=tier, split=split, newcomer=T, coalition=coalition_label(S),
                                             system=name, budget=b, condition=cond, malicious_member=bad or S[0],
                                             backdoor_family=fam, family_in_member_training=shared,
                                             n_family_eval=n_fam, n1_probe=int(ctx.y("probe")[:b].sum()),
                                             recall_backdoor_family_fpr1=fr.get(fam, (np.nan, 0))[0], **m))
                _LOC.clear()
                print(tier, split, T, S[0], fam, f"{time.time() - t0:.0f}s", flush=True)
                save_rows(rows, path)
    save_rows(rows, path)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tiers = tuple(a for a in sys.argv[1:] if not a.startswith("--")) or TIERS
    df = run("--test" in sys.argv, tiers)
    print(df.pivot_table(index=["tier", "system"], columns=["condition", "budget"], values="auc", aggfunc="mean")
          .round(3).to_string())
    print(df.pivot_table(index=["tier", "system"], columns=["condition", "budget"],
                         values="recall_backdoor_family_fpr1", aggfunc="mean").round(3).to_string())
