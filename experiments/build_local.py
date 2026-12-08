"""Cross-fitted local channel per (tier, split, newcomer, budget), shared by every system.

usage: python3 experiments/build_local.py TIER SPLIT
Stores for each budget b: '{b}|oof' (out-of-fold logits on the probe prefix, unit variance),
'{b}|eval' (logits of the full-probe refit on X_eval, same scale) and '{b}|eval_raw'
(unscaled logits used by the local-only system), plus '{b}|n1'.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from context import BUDGETS, CEIL_B  # noqa: E402
from core import _lgb  # noqa: E402
from scorers import CORPORA, ROOT, load_split  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402


def run(tier, split):
    for T in CORPORA[tier]:
        path = os.path.join(ROOT, "cache", tier, f"split{split}", f"local_{T}.npz")
        if os.path.exists(path):
            continue
        D = load_split(tier, split, T)
        seed = 1000 + split
        out = {}
        for b in [x for x in BUDGETS if 0 < x <= len(D["y_probe"])] + [CEIL_B]:
            b_eff = min(b, len(D["y_probe"]))
            Xp, yp = D["X_probe"][:b_eff], D["y_probe"][:b_eff]
            n1 = int(yp.sum())
            n0 = b_eff - n1
            out[f"{b}|n1"] = np.array([n1])
            if min(n1, n0) < 3:
                continue
            k = min(5, n1, n0)
            oof = np.zeros(b_eff)
            for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(Xp, yp):
                oof[te] = _lgb(len(tr), seed).fit(Xp[tr], yp[tr]).predict(Xp[te], raw_score=True)
            full = _lgb(b_eff, seed).fit(Xp, yp)
            raw = full.predict(D["X_eval"], raw_score=True)
            sd = float(np.std(oof)) + 1e-9
            out[f"{b}|oof"] = (oof / sd).astype(np.float32)
            out[f"{b}|eval"] = (raw / sd).astype(np.float32)
            out[f"{b}|eval_raw"] = raw.astype(np.float32)
        np.savez_compressed(path, **out)
        print(tier, split, T, "done", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
