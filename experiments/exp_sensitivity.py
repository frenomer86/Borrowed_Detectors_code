"""One-at-a-time sensitivity of the certified joint head (src/vane.py) to its settings on the reporting splits 1-4 (tiers R and H).

Writes results/sensitivity/sensitivity_rows.csv and paper/tables/tab_sensitivity.tex.
The default row is recomputed here with the same function as the grid; check_consistency compares it
with the store.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from context import Ctx, configs  # noqa: E402
from core import auc_fast  # noqa: E402
from vane import DEFAULTS, run_vane  # noqa: E402

B = [0, 20, 50, 200]
GRID = {
    "lam_dir": [1.0, 5.0, 20.0],
    "lam_x": [1.0, 5.0, 20.0],
    "lam_loc": [0.25, 1.0, 5.0],
    "lam_scale": [0.1, 0.5, 2.0],
    "phi0": [0.3, 0.5, 0.8],
    "tetrad_rel": [0.1, 0.25, 1.0],
}
LABEL = {"lam_dir": "$\\lambda$ scorer coefficients", "lam_x": "$\\lambda$ linear channel",
         "lam_loc": "$\\lambda$ tree channel", "lam_scale": "$\\lambda$ slope of $f_0$",
         "phi0": "fit-index threshold", "tetrad_rel": "relative tetrad threshold"}


def main():
    out = os.path.join(ROOT, "results", "sensitivity")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "sensitivity_rows.csv")
    rows = []
    for tier in ["R", "H"]:
        for split in [1, 2, 3, 4]:
            for T, S in configs(tier):
                ctx = Ctx(tier, split, T, S)
                ye = ctx.y("eval")
                for par, vals in GRID.items():
                    for v in vals:
                        if v == DEFAULTS[par] and par != "lam_dir":
                            continue  # the default is computed once, under lam_dir
                        res = run_vane(ctx, B, **{par: v})
                        for b, (p, _) in res.items():
                            rows.append(dict(tier=tier, split=split, T=T, S="+".join(S), par=par, value=v,
                                             default=(v == DEFAULTS[par]), b=b, auc=auc_fast(p, ye)))
            print(tier, split, flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    write_table(pd.DataFrame(rows))


def write_table(df):
    unit = df.groupby(["tier", "par", "value", "b", "T", "split"]).auc.mean().reset_index()
    tab = unit.groupby(["par", "value", "b"]).auc.mean().unstack("b")
    dflt = df[(df.par == "lam_dir") & (df.value == DEFAULTS["lam_dir"])]
    dunit = dflt.groupby(["tier", "b", "T", "split"]).auc.mean().reset_index().groupby("b").auc.mean()
    lines = ["% source: script experiments/exp_sensitivity.py --tables",
             "\\begin{table}[t]", "\\centering",
             "\\caption{Sensitivity of the certified joint head to one setting at a time (mean AUC over the newcomer--split units of both tiers, splits 1--4). The default value is in bold; the first row repeats the default configuration.}",
             "\\label{tab:sensitivity}", "\\footnotesize", "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
             "Setting & Value & $b{=}0$ & $b{=}20$ & $b{=}50$ & $b{=}200$ \\\\", "\\midrule",
             "Default & -- & " + " & ".join(f"{dunit[b]:.3f}" for b in B) + " \\\\", "\\midrule"]
    for par in GRID:
        for v in GRID[par]:
            if v == DEFAULTS[par]:
                vals = dunit
                vs = f"\\textbf{{{v:g}}}"
            else:
                vals = tab.loc[(par, v)]
                vs = f"{v:g}"
            lines.append(f"{LABEL[par] if v == GRID[par][0] else ''} & {vs} & " +
                         " & ".join(f"{vals[b]:.3f}" for b in B) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(ROOT, "paper", "tables", "tab_sensitivity.tex"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if "--tables" in sys.argv:
        write_table(pd.read_csv(os.path.join(ROOT, "results", "sensitivity", "sensitivity_rows.csv")))
    else:
        main()
