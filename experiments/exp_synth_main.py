"""Controlled synthetic study: when conditional independence holds, does the unlabeled stage pay?

Synthetic coalitions (src/synth.py) with four members and six regions; inversion rate q per member and
region, nuisance strength gamma shared by all members. Systems: VANE (the certified joint head), VANE -sync,
VANE -gate, the newcomer-only head (run_vane with coalition=False and the split-0 tuned settings, exactly
the "Newcomer-only head" variant of experiments/run_grid.py), the matched control, the tree channel alone
and native fusion (Platt-scaled on the probe).
Writes results/synthetic/rows.csv and paper/tables/tab_synthetic.tex.  Resumable: rows.csv is rewritten
after every (seed, level, q, gamma) cell and cells already holding every system are skipped on restart.
usage: python3 experiments/exp_synth_main.py [--tables]
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

B = [0, 10, 20, 50, 200]
NEWCOMER = "Newcomer-only head"
SYSTEMS = ["VANE", "VANE -sync", "VANE -gate", NEWCOMER, "Matched control", "Native fusion", "Local only"]
CELL = ["seed", "level", "q", "gamma"]


def main():
    from baselines import crossfit_stack_lin, native_fusion
    from core import auc_fast
    from run_grid import VANE_VARIANTS
    from synth import SynthCtx
    from vane import run_vane
    out = os.path.join(ROOT, "results", "synthetic")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "rows.csv")
    rows, done = [], set()
    if os.path.exists(path):
        old = pd.read_csv(path)
        full = old.groupby(CELL).system.agg(lambda s: set(SYSTEMS) <= set(s))
        done = {k for k, v in full.items() if v}
        rows = old[old.set_index(CELL).index.isin(list(done))].to_dict("records")
    nc_opts = VANE_VARIANTS[NEWCOMER]
    for seed, lvl, q, g in itertools.product(range(10), ["member", "region"], [0.0, 0.25, 0.5], [0.0, 1.0]):
        if lvl == "region" and q == 0.0:
            continue
        if (seed, lvl, q, g) in done:
            continue
        ctx = SynthCtx(seed=500 + seed, q=q, gamma=g, n_unl=10000, n_eval=10000, flip_level=lvl)
        ye = ctx.y("eval")
        res = {"VANE": run_vane(ctx, B), "VANE -sync": run_vane(ctx, B, sync=False),
               "VANE -gate": run_vane(ctx, B, gate=False), NEWCOMER: run_vane(ctx, B, **nc_opts),
               "Matched control": crossfit_stack_lin(ctx, B), "Native fusion": native_fusion(ctx, B)}
        for name, r in res.items():
            for b, v in r.items():
                p = v[0] if isinstance(v, tuple) else v
                info = v[1] if isinstance(v, tuple) else {}
                rows.append(dict(seed=seed, level=lvl, q=q, gamma=g, system=name, b=b, auc=auc_fast(p, ye),
                                 certified=info.get("certified", np.nan), case=info.get("case", "")))
        for b in B[1:]:
            loc = ctx.local(b)
            rows.append(dict(seed=seed, level=lvl, q=q, gamma=g, system="Local only", b=b,
                             auc=auc_fast(loc[1], ye) if loc is not None else 0.5, certified=np.nan, case=""))
        tmp = path + f".tmp{os.getpid()}"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, path)
        print(seed, lvl, q, g, flush=True)
    df = pd.DataFrame(rows)
    write_table(df)


def write_table(df):
    t = df.groupby(["level", "q", "gamma", "system", "b"]).auc.mean().unstack("b")
    cert = df[(df.system == "VANE") & (df.b == 0)].groupby(["level", "q", "gamma"]).certified.mean()
    systems = ["VANE", NEWCOMER, "Matched control", "Local only"]
    shown = {"VANE": "Certified joint head", NEWCOMER: "Newcomer-only head", "Matched control": "Matched control",
             "Local only": "Local tree only"}
    lines = ["% source: script experiments/exp_synth_main.py --tables", "\\begin{table*}[t]", "\\centering",
             "\\caption{Controlled synthetic coalitions (four members with two learners each, six regions, ten seeds per "
             "cell): mean AUC at budgets $b=0$, $20$ and $50$. Inversions are drawn per member (the newcomer reverses a "
             "member on all regions) or per member and region, with probability $q$; $\\gamma$ is the strength of a factor "
             "shared by all members and unrelated to the label. The certification rate of the unlabeled stage is given for "
             "the certified joint head. The newcomer-only head uses the newcomer's tree and linear channels with the "
             "settings tuned on split 0; without labels, or with a probe of one class, it returns its Isolation Forest "
             "on the unlabeled flows. The certified joint head without the unlabeled synchronization is compared in "
             "the ablation table (Table~\\ref{tab:supp_ablation}).}",
             "\\label{tab:synthetic}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{@{}lccc" + "ccc" * len(systems) + "@{}}",
             "\\toprule", "Inversion & $q$ & $\\gamma$ & Cert. & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{shown[s]}}}" for s in systems) + " \\\\",
             " & & & (\\%) & " + " & ".join(["0 & 20 & 50"] * len(systems)) + " \\\\", "\\midrule"]
    for lvl, q, g in [(l, q, g) for l in ["member", "region"] for q in [0.0, 0.25, 0.5] for g in [0.0, 1.0]]:
        if (lvl, q, g) not in cert.index:
            continue
        cells = []
        for s_ in systems:
            for b in [0, 20, 50]:
                v = t.loc[(lvl, q, g, s_)].get(b, np.nan) if (lvl, q, g, s_) in t.index else np.nan
                cells.append("--" if not np.isfinite(v) else f"{v:.3f}")
        lines.append(f"{lvl} & {q:g} & {g:g} & {100 * cert.loc[(lvl, q, g)]:.0f} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(ROOT, "paper", "tables", "tab_synthetic.tex"), "w").write("\n".join(lines) + "\n")
    print(t.round(3).to_string())


if __name__ == "__main__":
    if "--tables" in sys.argv:
        write_table(pd.read_csv(os.path.join(ROOT, "results", "synthetic", "rows.csv")))
    else:
        main()
