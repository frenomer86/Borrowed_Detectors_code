"""Operating points an operator can set before deployment.

For the newcomer-only head, the certified and sign-constrained joint heads, the matched control, SNI-CIDS as
published and SNI-CIDS + local channels (frozen split-0 settings, the functions of experiments/run_grid.py), on
tiers R, Rnf, H and Rs, reporting splits 1-4, every configuration and b in {10, 20, 50, 200}, each fitted model
scores the evaluation flows and the newcomer's unlabeled sample U in one call: a view appends U to the evaluation
role (every system scores rows independently once fitted; the cross-fitted tree channel on U is the refit of
experiments/build_local.py with the same folds and seed, checked against the cached evaluation channel).  The
evaluation part is checked against results/store.parquet (the script stops on a difference above 1e-9).

Label-free thresholds, fixed from U before any evaluation flow is seen (an alert is a score strictly above it):
  q99, q999   the 99th and 99.9th percentile of the system's scores on U
  prev        the (1 - pi_hat) quantile of the scores on U, pi_hat = (attacks in the probe + 1) / (b + 2)
At each threshold, on the evaluation flows: TPR, FPR, precision, F1 and the alert rate, and the alert rate on U
(below the nominal rate when scores are tied at the top); F1 at the default threshold 0.5 for reference.

Two derived systems evaluate the protocol the paper recommends: the certified joint head and the matched
control, each replaced by the newcomer-only head's output (its Isolation Forest on U) whenever the probe holds
one class ("..., newcomer fallback").

Outputs: results/operating_point/rows_<tier>.csv (resumable per (split, newcomer)); --summary combines them into
results/operating_point/rows.csv and writes summary.csv: per tier, system, budget, threshold rule and metric, the
level and the difference to the newcomer-only head (paired within configurations).  R, Rnf, H: unit =
newcomer-split mean over coalitions, cluster = newcomer (mean over splits 1-4), 95% t interval on the four cluster
means (df = 3).  Rs: unit = newcomer part within its capture (mean over its coalitions and splits 1-4), 95% t
interval on the four part means of each capture (df = 3; parts of one capture are dependent, so descriptive), and
the mean of the two capture means without interval (src/stats.capture_summary, as results/positive_control).
usage: python3 experiments/exp_operating_point.py TIER [TIER ...] | --summary
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from context import Ctx, configs  # noqa: E402
from core import _lgb, metrics  # noqa: E402
from exp_q4_common import load_partial, save_rows  # noqa: E402
from scorers import CORPORA, tier_splits  # noqa: E402

OUT = os.path.join(ROOT, "results", "operating_point")
TIERS = ["R", "Rnf", "H", "Rs"]
SPLITS = (1, 2, 3, 4)
BUDGETS = [10, 20, 50, 200]
TOL = 1e-9
NEW = "Newcomer-only head"
SYSTEMS = {  # name in the manuscript -> name in the grid and the store
    NEW: "Newcomer-only head",
    "Certified joint head": "VANE",
    "Sign-constrained joint head": "VANE sign-constrained",
    "Matched control": "Matched control (all channels, no polarity)",
    "SNI-CIDS as published": "SNI-CIDS as published",
    "SNI-CIDS + local channels": "SNI-CIDS + local channels",
}
DERIVED = {"Certified joint head, newcomer fallback": "Certified joint head",
           "Matched control, newcomer fallback": "Matched control"}
RULES = ["q99", "q999", "prev"]
UNIT = ["split", "newcomer"]

_LOCU = {}


def local_unl(ctx, b):
    """Tree channel of budget b on U, refitted exactly as experiments/build_local.py (same folds, seed and scale);
    the refit's evaluation channel must equal the cached one."""
    from sklearn.model_selection import StratifiedKFold
    key = (ctx.tier, ctx.split, ctx.T, b)
    if key in _LOCU:
        return _LOCU[key]
    D = ctx.data()
    b_eff = min(b, len(D["y_probe"]))
    Xp, yp = D["X_probe"][:b_eff], D["y_probe"][:b_eff]
    n1 = int(yp.sum())
    n0 = b_eff - n1
    if min(n1, n0) < 3:
        _LOCU[key] = None
        return None
    seed = 1000 + ctx.split
    k = min(5, n1, n0)
    oof = np.zeros(b_eff)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(Xp, yp):
        oof[te] = _lgb(len(tr), seed).fit(Xp[tr], yp[tr]).predict(Xp[te], raw_score=True)
    full = _lgb(b_eff, seed).fit(Xp, yp)
    sd = float(np.std(oof)) + 1e-9
    ev = (full.predict(D["X_eval"], raw_score=True) / sd).astype(np.float32)
    cached = ctx.local(b)
    if cached is None or not np.array_equal(ev, cached[1]):
        raise RuntimeError(f"tree channel refit differs from the cache: {key}")
    _LOCU[key] = (full.predict(D["X_unl"], raw_score=True) / sd).astype(np.float32)
    return _LOCU[key]


class EvalPlusUnl:
    """The configuration with U appended to the evaluation role (all other roles unchanged)."""

    def __init__(self, ctx):
        self._c = ctx
        for a in ("tier", "split", "T", "S", "corpora", "members", "pooled", "groups", "seed", "key"):
            setattr(self, a, getattr(ctx, a))
        self.n_eval = len(ctx.y("eval"))

    def data(self, corpus=None):
        return self._c.data(corpus)

    def hold(self, names=None):
        return self._c.hold(names)

    def X(self, role):
        x = self._c.X(role)
        return np.vstack([x, self._c.X("unl")]) if role == "eval" else x

    def y(self, role):
        y = self._c.y(role)
        return np.concatenate([y, self._c.y("unl")]) if role == "eval" else y

    def z(self, role, names=None, corpus=None):
        zz = self._c.z(role, names, corpus)
        if role != "eval" or corpus not in (None, self.T):
            return zz
        zu = self._c.z("unl", names, corpus)
        return {k: np.concatenate([v, zu[k]]) for k, v in zz.items()}

    def local(self, b):
        loc = self._c.local(b)
        if loc is None:
            return None
        return loc[0], np.concatenate([loc[1], local_unl(self._c, b)])


def op_metrics(pe, ye, pu, thr):
    alert = pe > thr
    pos = ye == 1
    tp, fp = int((alert & pos).sum()), int((alert & ~pos).sum())
    fn = int((~alert & pos).sum())
    return dict(thr=float(thr), tpr=tp / max(int(pos.sum()), 1), fpr=fp / max(int((~pos).sum()), 1),
                precision=tp / (tp + fp) if tp + fp else np.nan, f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                alert_rate_eval=float(alert.mean()), alert_rate_unl=float((pu > thr).mean()))


def thresholds(pu, b, n1):
    pi = (n1 + 1) / (b + 2)
    return {"q99": np.quantile(pu, 0.99, method="higher"), "q999": np.quantile(pu, 0.999, method="higher"),
            "prev": np.quantile(pu, 1 - pi, method="higher")}


def store_auc(tiers):
    s = pd.read_parquet(os.path.join(ROOT, "results", "store.parquet"),
                        columns=["tier", "split", "T", "S", "system", "b", "auc"])
    s = s[s.tier.isin(tiers) & s.split.isin(SPLITS) & s.system.isin(list(SYSTEMS.values()))]
    return {(t, int(sp), T, S, sy, int(b)): a for t, sp, T, S, sy, b, a in s.itertuples(index=False, name=None)}


def run(tier):
    from run_grid import get_systems
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"rows_{tier}.csv")
    rows, done = load_partial(path, UNIT)
    allf = {**get_systems("vane"), **get_systems("base")}
    fns = {name: allf[sname] for name, sname in SYSTEMS.items()}
    ref = store_auc([tier])
    t0 = time.time()
    for split in [s for s in SPLITS if s in tier_splits(tier)]:
        for T in CORPORA[tier]:
            if (str(split), str(T)) in done:
                continue
            n_before = len(rows)
            bad = []
            for T_, S in [c for c in configs(tier) if c[0] == T]:
                ctx = Ctx(tier, split, T_, S)
                v = EvalPlusUnl(ctx)
                ne = v.n_eval
                ye, yp_all = ctx.y("eval"), ctx.y("probe")
                budgets = [b for b in BUDGETS if b <= len(yp_all)]
                out = {name: fn(v, budgets) for name, fn in fns.items()}
                for b in budgets:
                    n1 = int(yp_all[:b].sum())
                    one_class = n1 in (0, b)
                    preds = {name: (r[b][0] if isinstance(r[b], tuple) else r[b]) for name, r in out.items()}
                    for dname, base in DERIVED.items():
                        preds[dname] = preds[NEW] if one_class else preds[base]
                    for name, p in preds.items():
                        p = np.asarray(p, dtype=np.float64)
                        pe, pu = p[:ne], p[ne:]
                        m = metrics(pe, ye)
                        sname = SYSTEMS.get(name)
                        a_ref = ref.get((tier, split, T, "+".join(S), sname, b), np.nan) if sname else np.nan
                        if sname and (not np.isfinite(a_ref) or abs(m["auc"] - a_ref) > TOL):
                            bad.append(((tier, split, T, "+".join(S), sname, b), m["auc"], a_ref))
                        row = dict(tier=tier, split=split, newcomer=T, coalition="+".join(S), k=len(S), system=name,
                                   budget=b, n1_probe=n1, probe_case="one-class fallback" if one_class else "fitted",
                                   auc=m["auc"], store_auc=a_ref, f1_at_05=m["f1"], eval_attack_rate=float(ye.mean()))
                        for rule, thr in thresholds(pu, b, n1).items():
                            for kk, vv in op_metrics(pe, ye, pu, thr).items():
                                row[f"{kk}_{rule}"] = vv
                        rows.append(row)
            if bad:
                save_rows(rows[:n_before], path)
                print(f"STOP: {len(bad)} evaluation AUCs differ from the store, first: {bad[:3]}", flush=True)
                sys.exit(2)
            save_rows(rows, path)
            print(tier, split, T, f"{time.time() - t0:.0f}s", flush=True)
    save_rows(rows, path)


def summary():
    import stats as st
    parts = [pd.read_csv(os.path.join(OUT, f"rows_{t}.csv")) for t in TIERS
             if os.path.exists(os.path.join(OUT, f"rows_{t}.csv"))]
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(os.path.join(OUT, "rows.csv"), index=False)
    mets = ["f1_at_05"] + [f"{m}_{r}" for r in RULES for m in ("tpr", "fpr", "precision", "f1", "alert_rate_unl")]
    key = ["tier", "split", "newcomer", "coalition", "budget"]
    base = df[df.system == NEW].set_index(key)
    out = []
    for (tier, sysn, b), g in df.groupby(["tier", "system", "budget"]):
        e = g.set_index(key)
        for met in mets + ["auc"]:
            for kind, vals in (("level", e[met]), ("diff_vs_newcomer_only", (e[met] - base[met]).dropna()
                                                     if sysn != NEW else None)):
                if vals is None or not len(vals):
                    continue
                u = vals.rename("v").reset_index().groupby(["newcomer", "split"]).v.mean().reset_index()
                common = dict(tier=tier, system=sysn, budget=b, metric=met, kind=kind,
                              share_one_class=float((g.probe_case != "fitted").mean()))
                if tier == "Rs":
                    units = u.rename(columns={"newcomer": "T"})
                    per, over = st.capture_summary(units)
                    for x in per + ([over] if over else []):
                        out.append(dict(common, **{k: x.get(k) for k in ("capture", "mean", "lo", "hi", "n_units",
                                                                           "unit", "interval")}))
                else:
                    cl = u.groupby("newcomer").v.mean()
                    r = st.t_interval(cl.values)
                    out.append(dict(common, capture="all", mean=r["mean"], lo=r["lo"], hi=r["hi"], n_units=r["n"],
                                    unit="newcomer (cluster; mean of its newcomer-split units over splits 1-4)",
                                    interval=f"t on {r['n']} cluster means, df = {r['df']}"))
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    show = s[(s.kind == "level") & s.metric.isin(["tpr_q99", "f1_q99", "f1_at_05"]) & s.budget.isin([20, 50])
             & s.capture.isin(["all", "both"])]
    print(show.pivot_table(index=["tier", "system"], columns=["metric", "budget"], values="mean").round(3).to_string())


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        for t in sys.argv[1:] or TIERS:
            run(t)
