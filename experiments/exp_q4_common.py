"""Shared pieces of the realism (Q4), threat (Q5) and sign-cost (Q3) experiments.

- tuned system registry built from results/tuning/split0_choices.json (frozen split-0 choices)
- low-FPR metrics: AUC, AP, TPR at FPR 1% and 0.1% (threshold from the evaluation benign scores),
  per-family recall at the FPR-1% threshold
- a view-level cache for the cross-fitted tree channel, so that one refit per (newcomer, view, budget)
  serves every coalition and every system
Rows carry the key tier, split, newcomer, coalition, system, budget required by the statistics agent.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import auc_fast, local_channel  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

TUNED_PATH = os.path.join(ROOT, "results", "tuning", "split0_choices.json")
REPORT_SPLITS = (1, 2, 3, 4)

# names used in tables and text -> how each is called
SYS_NEWCOMER = "Newcomer-only head"
SYS_CERT = "Certified joint head"
SYS_SIGNC = "Sign-constrained joint head"
SYS_MATCHED = "Matched control"
SYS_SNI = "SNI-CIDS as published"
SYS_NATIVE = "Native fusion"
SYS_IF = "Isolation Forest"
SYS_LOCAL = "Local tree only"
MAIN = [SYS_NEWCOMER, SYS_CERT, SYS_SIGNC, SYS_MATCHED, SYS_SNI, SYS_NATIVE]


# --------------------------------------------------------------------------- tuning
def wait_for_tuning(poll=60, timeout=None):
    t0 = time.time()
    while not os.path.exists(TUNED_PATH):
        if timeout is not None and time.time() - t0 > timeout:
            return False
        time.sleep(poll)
    return True


def load_tuned():
    if not os.path.exists(TUNED_PATH):
        return {}
    with open(TUNED_PATH) as f:
        d = json.load(f)
    return d.get("choices", d)


def _kw(tuned, *names):
    for n in names:
        if n in tuned:
            v = tuned[n]
            if isinstance(v, dict):
                return dict(v.get("params", v.get("setting", v)))
    return {}


def registry(tuned=None, which=None):
    """{name: fn(ctx, budgets) -> {b: p}} with the frozen split-0 settings: baselines are rebuilt with
    baselines.build_systems(settings) and the three heads of the former VANE get run_vane keyword
    arguments from the same file."""
    import baselines
    from vane import run_vane
    tuned = load_tuned() if tuned is None else tuned
    base_settings = {k: _kw(tuned, k) for k in baselines.SETTINGS if _kw(tuned, k)}
    B = baselines.build_systems(base_settings)
    kw_new = _kw(tuned, SYS_NEWCOMER)
    kw_cert = _kw(tuned, SYS_CERT, "VANE")
    kw_sc = _kw(tuned, SYS_SIGNC, SYS_CERT)
    kw_sc = {k: v for k, v in kw_sc.items() if k != "nonneg_scorers"}
    reg = {
        SYS_NEWCOMER: lambda c, b: run_vane(c, b, **dict(kw_new, coalition=False)),
        SYS_CERT: lambda c, b: run_vane(c, b, **kw_cert),
        SYS_SIGNC: lambda c, b: run_vane(c, b, **dict(kw_sc, nonneg_scorers=True)),
        SYS_NATIVE: B["Native fusion"],
        SYS_MATCHED: B["Matched control (all channels, no polarity)"],
        SYS_SNI: B["SNI-CIDS as published"],
        SYS_IF: B["Isolation Forest"],
        SYS_LOCAL: B["Local tree only"],
    }
    if which is not None:
        reg = {k: v for k, v in reg.items() if k in which}
    return reg


def settings_used(tuned=None):
    """The settings actually passed, for the run log."""
    import baselines
    tuned = load_tuned() if tuned is None else tuned
    out = {k: (_kw(tuned, k) or baselines.SETTINGS[k]) for k in baselines.SETTINGS}
    for k in (SYS_NEWCOMER, SYS_CERT, SYS_SIGNC):
        out[k] = _kw(tuned, k) or "run_vane defaults"
    return out


def local_only(ctx, budgets):
    """Tree channel alone; below three flows per class it returns the probe prevalence as a constant."""
    from scipy.special import expit
    out = {}
    n = len(ctx.y("eval"))
    for b in budgets:
        if b == 0:
            continue
        loc = ctx.local(b)
        if loc is not None:
            out[b] = expit(loc[1])
        else:
            yp = ctx.y("probe")[:b]
            out[b] = np.full(n, yp.mean() if len(yp) else 0.5)
    return out


def run_systems(view, budgets, reg):
    res = {}
    for name, fn in reg.items():
        try:
            r = fn(view, budgets)
        except Exception as e:  # recorded, never silently dropped
            print("FAILED", name, view.key, repr(e)[:200], flush=True)
            continue
        res[name] = {b: (v[0] if isinstance(v, tuple) else v) for b, v in r.items()}
    return res


# --------------------------------------------------------------------------- metrics
def tpr_at(p, y, fpr):
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y)
    neg = p[y == 0]
    if len(neg) == 0 or (y == 1).sum() == 0:
        return np.nan, np.nan
    t = np.quantile(neg, 1 - fpr, method="higher")
    return float(np.mean(p[y == 1] > t)), float(t)


def metrics_ext(p, y, fam=None):
    """AUC, AP, TPR at FPR 1% and 0.1%, and per-family recall at the FPR-1% threshold."""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y)
    tp1, t1 = tpr_at(p, y, 0.01)
    tp01, _ = tpr_at(p, y, 0.001)
    out = dict(auc=auc_fast(p, y), ap=float(average_precision_score(y, p)) if y.sum() else np.nan,
               tpr_fpr1=tp1, tpr_fpr01=tp01)
    fam_rec = {}
    if fam is not None and np.isfinite(t1):
        fam = np.asarray(fam)
        for f in np.unique(fam[y == 1]):
            m = (y == 1) & (fam == f)
            fam_rec[str(f)] = (float(np.mean(p[m] > t1)), int(m.sum()))
    return out, fam_rec


# --------------------------------------------------------------------------- caching of the tree channel
_LOC = {}


def share_local(view, key):
    """Make view.local(b) use a process-wide cache keyed by `key` (the view's probe and evaluation rows
    do not depend on the coalition, so one refit serves every coalition)."""
    def loc(b, _v=view):
        k = key + (b,)
        if k not in _LOC:
            Xp, yp = _v.X("probe")[:b], _v.y("probe")[:b]
            r = local_channel(Xp, yp, {"eval": _v.X("eval")}, seed=_v.seed)
            _LOC[k] = None if r is None else (r[0], r[1]["eval"])
        return _LOC[k]
    view.local = loc
    return view


def coalition_label(S):
    return "+".join(S)


# --------------------------------------------------------------------------- resumable output
def load_partial(path, unit_cols):
    """Rows already written to `path` by an interrupted run and the set of finished units (tuples of the
    `unit_cols` values as strings).  Each script writes its CSV only after a whole unit is finished, so a
    unit present in the file is complete."""
    import pandas as pd
    if not os.path.exists(path):
        return [], set()
    df = pd.read_csv(path)
    if df.empty:
        return [], set()
    done = set(map(tuple, df[unit_cols].astype(str).values.tolist()))
    return df.to_dict("records"), done


def systems_present(rows, key_cols):
    """{key tuple (values as strings): set of systems with rows}; a system whose rows were deleted (e.g. after a
    change of its frozen setting, drop_systems below) is then recomputed alone by the run scripts."""
    out = {}
    for r in rows:
        out.setdefault(tuple(str(r[c]) for c in key_cols), set()).add(r["system"])
    return out


def drop_systems(systems, paths=None):
    """Delete the rows of `systems` from the Q4/Q5 result CSVs, so that the resumable scripts recompute them
    (and only them).  usage: python3 experiments/exp_q4_common.py drop "System A" ["System B" ...]"""
    import glob
    import pandas as pd
    paths = paths or (sorted(glob.glob(os.path.join(ROOT, "results", "q4", "heldout_family_*.csv")))
                      + sorted(glob.glob(os.path.join(ROOT, "results", "q4", "prevalence_probe_*.csv")))
                      + sorted(glob.glob(os.path.join(ROOT, "results", "q4", "temporal_*.csv")))
                      + [os.path.join(ROOT, "results", "q5", f) for f in ("label_flips.csv", "threats.csv")])
    for p in paths:
        if not os.path.exists(p) or p.endswith("_test.csv"):
            continue
        df = pd.read_csv(p)
        keep = ~df.system.isin(systems)
        if (~keep).any():
            save_rows(df[keep].to_dict("records"), p)
            print(f"{os.path.relpath(p, ROOT)}: {int((~keep).sum())} rows of {sorted(set(df.system[~keep]))} dropped")


def save_rows(rows, path):
    """Atomic CSV write (a restart never sees a half-written file)."""
    import pandas as pd
    tmp = path + f".tmp{os.getpid()}"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def cached_local_or_shared(ctx, key):
    """Plain contexts use the cross-fitted tree channel of the scorer cache (as the main grid does, so that
    the rows equal the store's); without a cache file the channel is refitted and shared by `key`."""
    p = os.path.join(ROOT, "cache", ctx.tier, f"split{ctx.split}", f"local_{ctx.T}.npz")
    return ctx if os.path.exists(p) else share_local(ctx, key)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "drop":
        drop_systems(sys.argv[2:])
