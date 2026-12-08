"""Main grid: every configuration x system x budget, one results store.

usage: python3 experiments/run_grid.py TIER SPLIT [group]
group: 'vane' (VANE, ablations, local, ceilings), 'base' (fast baselines from src/baselines.py),
       'deep' (torch baselines from src/deep_baselines.py), 'all', or 'reduced' (the system lists of
       REDUCED for the Rc, Hc and Rt data variants, no ceilings; and for the positive control Rs, with the
       coalition and local ceilings).
Rows are appended to results/grid/{tier}_{split}_{group}.parquet; reruns skip finished configs.
"""
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from context import BUDGETS, CEIL_B, Ctx, configs  # noqa: E402
from core import metrics  # noqa: E402
from vane import run_vane  # noqa: E402

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION = "v1"

VANE_VARIANTS = {
    "VANE": {},
    "VANE -sync": {"sync": False},
    "VANE -prior": {"prior": False},
    "VANE -gate": {"gate": False},
    "VANE -pooled": {"pooled": False},
    "VANE -local": {"local": False},
    "VANE -lin": {"lin": False},
    "VANE -local -lin": {"local": False, "lin": False},
    "VANE explicit sign test": {"sign": True},
    "VANE sign-pattern posterior": {"head": "signpost"},
    "VANE z-score": {"transform": "z"},
    "VANE -local -sync": {"local": False, "sync": False},
    # tuned on split 0 (experiments/tune_split0.py; results/tuning/split0_choices.json)
    "VANE sign-constrained": {"nonneg_scorers": True, "lam_x": 5.0, "lam_dir": 20.0},
    # lam_x selected on the extended grid (80 added beyond the nine-setting edge 20; results/tuning/split0_extended.json)
    "Newcomer-only head": {"coalition": False, "lam_x": 80.0, "lam_loc": 0.25},
}


def cfg_hash(tier, split, T, S, system, b):
    s = json.dumps([VERSION, tier, split, T, list(S), system, b])
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def local_only(ctx, budgets):
    out = {}
    path = os.path.join(ROOT, "cache", ctx.tier, f"split{ctx.split}", f"local_{ctx.T}.npz")
    d = np.load(path)
    from scipy.special import expit
    for b in budgets:
        key = f"{b}|eval_raw"
        if b > 0 and key in d.files:
            out[b] = expit(d[key].astype(np.float64))
        elif b > 0:
            yp = ctx.y("probe")[:b]
            out[b] = np.full(len(ctx.y("eval")), (yp.mean() if len(yp) else 0.5))
    return out


def vane_systems():
    sys_ = {}
    for name, opts in VANE_VARIANTS.items():
        sys_[name] = (lambda o: (lambda ctx, budgets: run_vane(ctx, budgets, **o)))(opts)
    sys_["Local only"] = local_only
    return sys_


def ceilings(ctx):
    """Coalition ceiling: VANE head without local channel on the whole probe pool; local ceiling."""
    out = {}
    r = run_vane(ctx, [CEIL_B], local=False, lin=False)
    out["Coalition ceiling"] = r[CEIL_B][0]
    d = np.load(os.path.join(ROOT, "cache", ctx.tier, f"split{ctx.split}", f"local_{ctx.T}.npz"))
    from scipy.special import expit
    if f"{CEIL_B}|eval_raw" in d.files:
        out["Local ceiling"] = expit(d[f"{CEIL_B}|eval_raw"].astype(np.float64))
    return out


# reduced grids: Rc and Hc carry the five systems of the deduplication check, Rt the main systems
REDUCED_Q3 = ["Newcomer-only head", "VANE", "Matched control (all channels, no polarity)", "Local tree only",
              "SNI-CIDS as published"]
REDUCED_MAIN = REDUCED_Q3 + ["VANE sign-constrained", "SNI-CIDS + local channels", "HTL, all channels",
                             "Pooled fine-tuning", "FedAvg + personal head", "DANN fine-tuned", "Native fusion",
                             "Pooled", "SUMMA", "Isolation Forest"]
# positive control (tier Rs, similar networks): the four systems of the positive-control figure and the joint heads of the
# borrowing comparison; the coalition ceilings are added as in the main grid
REDUCED_RS = ["Newcomer-only head", "VANE", "VANE sign-constrained", "Matched control (all channels, no polarity)",
              "SNI-CIDS as published", "SNI-CIDS + local channels", "Local tree only"]
REDUCED = {"Rc": REDUCED_Q3, "Hc": REDUCED_Q3, "Rt": REDUCED_MAIN, "Rs": REDUCED_RS}
CEILING_TIERS = {"Rs"}   # reduced grids that also carry the coalition and local ceilings
REDUCED_NO_DEEP = {"Rs"}  # reduced lists without torch systems (the deep baselines are not imported)


def get_systems(group, tier=None):
    systems = {}
    if group in ("vane", "all", "reduced"):
        systems.update(vane_systems())
    if group in ("base", "all", "reduced"):
        from baselines import SYSTEMS as B
        systems.update(B)
    if group in ("deep", "all") or (group == "reduced" and tier not in REDUCED_NO_DEEP):
        from deep_baselines import SYSTEMS as DB
        systems.update(DB)
    if group == "reduced":
        keep = REDUCED.get(tier, REDUCED_MAIN)
        systems = {k: systems[k] for k in keep}
    return systems


def main(tier, split, group="vane", only=None):
    out_dir = os.path.join(ROOT, "results", "grid")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tier}_{split}_{group}.parquet")
    done = set()
    rows = []
    if os.path.exists(path):
        old = pd.read_parquet(path)
        rows = old.to_dict("records")
        done = set(zip(old["T"], old["S"], old["system"]))
    systems = get_systems(group, tier)
    if only:
        systems = {k: v for k, v in systems.items() if k in only}
    t_start = time.time()
    for (T, S) in configs(tier):
        ctx = Ctx(tier, split, T, S)
        ye = ctx.y("eval")
        budgets = [b for b in BUDGETS if b <= len(ctx.y("probe"))]
        n1s = {b: int(ctx.y("probe")[:b].sum()) for b in budgets}
        todo = {k: v for k, v in systems.items() if (T, "+".join(S), k) not in done}
        with_ceil = group in ("vane", "all") or (group == "reduced" and tier in CEILING_TIERS)
        if with_ceil and (T, "+".join(S), "Coalition ceiling") not in done:
            for name, p in ceilings(ctx).items():
                rows.append(dict(hash=cfg_hash(tier, split, T, S, name, CEIL_B), tier=tier, split=split, T=T,
                                 S="+".join(S), k=len(S), system=name, b=CEIL_B, n1=-1, **metrics(p, ye)))
        for name, fn in todo.items():
            t0 = time.time()
            try:
                res = fn(ctx, budgets)
            except Exception:
                traceback.print_exc()
                print("FAILED", name, ctx.key, flush=True)
                continue
            dt = time.time() - t0
            for b, val in res.items():
                p, info = (val if isinstance(val, tuple) else (val, {}))
                if p is None:
                    continue
                if not np.all(np.isfinite(p)):
                    print("FAILED (non-finite output)", name, ctx.key, b, flush=True)
                    continue
                row = dict(hash=cfg_hash(tier, split, T, S, name, b), tier=tier, split=split, T=T,
                           S="+".join(S), k=len(S), system=name, b=b, n1=n1s.get(b, -1), seconds=dt,
                           **metrics(p, ye))
                for f in ("phi", "frustration", "certified", "phi_eff", "sign", "tetrad_rel", "flips"):
                    if f in info:
                        row[f] = float(info[f]) if info[f] is not None else np.nan
                for f in ("case", "status"):
                    if f in info:
                        row[f] = str(info[f])
                rows.append(row)
        pd.DataFrame(rows).to_parquet(path)
        print(f"{tier} {split} {T} <- {'+'.join(S)}  {len(todo)} systems  {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    g = sys.argv[3] if len(sys.argv) > 3 else "vane"
    main(sys.argv[1], int(sys.argv[2]), g)
