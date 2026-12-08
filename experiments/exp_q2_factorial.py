"""Q2 factorial decomposition: tiers R, Rnf and H, rows for splits 0-4, summaries over the
reporting splits 1-4 with t intervals over the four newcomer cluster means (df = 3).

Original description:

For every configuration with at least two members (every tier, every split with a scorer cache):
  direction   in {equal, prior, SML, SUMMA, sync, oracle}
  sign        in {anchor, probe10, probe20, probe50, oracle}
  per-scorer  in {as_is, oracle_signs}
A direction is a weight vector over the member scorers (two learners per member) applied to their
rank scores on X_eval.  'anchor' orients it to agree with the coalition prior (no newcomer label),
'probeB' sets the global sign from the Mann-Whitney statistic of the first B probe flows (anchor kept
when the probe has one class), 'oracle' uses the labels of the unlabelled sample U.  'oracle_signs'
replaces the direction's signs by the scorers' true polarities on U and keeps its magnitudes.
Output: results/q2/factorial_rows.csv, factorial_summary.csv, results/figures/fig_factorial.pdf

usage: python3 experiments/exp_q2_factorial.py            (needs the scorer cache)
       python3 experiments/exp_q2_factorial.py --figure   (redraws fig_factorial.pdf from factorial_summary.csv)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
from baselines import sml_direction, summa_direction  # noqa: E402
from context import Ctx, _data, _scores, configs  # noqa: E402
from core import SQ12, RankTransform, auc_fast, edges_from_groups, rank_cov, synchronize  # noqa: E402
from vane import coalition_prior  # noqa: E402
import palette as pal  # noqa: E402

OUT = os.path.join(HERE, "results", "q2")
FIG = os.path.join(HERE, "results", "figures")
TIERS = ["R", "Rnf", "H"]
REPORT = [1, 2, 3, 4]
DIRECTIONS = ["equal", "prior", "SML", "SUMMA", "sync", "oracle"]
SIGNS = ["anchor", "probe10", "probe20", "probe50", "oracle"]


def directions(ctx):
    names = ctx.members
    zu, ze, zp = ctx.z("unl", names), ctx.z("eval", names), ctx.z("probe", names)
    rk = lambda z: np.column_stack([SQ12 * (RankTransform(zu[k])(z[k]) - 0.5) for k in names])
    Ru, Re, Rp = rk(zu), rk(ze), rk(zp)
    yu = ctx.y("unl")
    u_or = np.array([auc_fast(Ru[:, j], yu) - 0.5 for j in range(len(names))])
    nu = coalition_prior(ctx, names)
    if not np.any(nu > 0):
        nu = np.ones(len(names))
    C = rank_cov(Ru / SQ12 + 0.5)
    sync = synchronize(C, edges_from_groups(names, ctx.groups))
    D = {"equal": np.ones(len(names)), "prior": nu, "SML": sml_direction(ctx, names),
         "SUMMA": summa_direction(ctx, names), "sync": sync.u.copy(), "oracle": u_or.copy()}
    return D, nu, u_or, Ru, Rp, Re


def run():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for tier in TIERS:
        for split in range(5):
            if not os.path.exists(os.path.join(HERE, "cache", tier, f"split{split}", "scores.npz")):
                continue
            for T, S in configs(tier):
                if len(S) < 2:
                    continue
                ctx = Ctx(tier, split, T, S)
                D, nu, u_or, Ru, Rp, Re = directions(ctx)
                yu, ye, yp_all = ctx.y("unl"), ctx.y("eval"), ctx.y("probe")
                for dname, d0 in D.items():
                    for ps in ("as_is", "oracle_signs"):
                        d = np.abs(d0) * np.where(u_or < 0, -1.0, 1.0) if ps == "oracle_signs" else d0.copy()
                        if not np.any(d != 0):
                            d = np.ones(len(d))
                        # unlabelled anchor: agree with the coalition prior (ties: majority of weight)
                        a = d @ nu
                        if a < 0 or (a == 0 and d.sum() < 0):
                            d = -d
                        fu, fp, fe = Ru @ d, Rp @ d, Re @ d
                        anchor_ok = auc_fast(fu, yu) >= 0.5
                        for sname in SIGNS:
                            if sname == "anchor":
                                s = 1.0
                            elif sname == "oracle":
                                s = 1.0 if anchor_ok else -1.0
                            else:
                                b = int(sname[5:])
                                yp = yp_all[:b]
                                s = 1.0 if (yp.min() == yp.max() or auc_fast(fp[:b], yp) >= 0.5) else -1.0
                            rows.append(dict(tier=tier, split=split, newcomer=T, coalition="+".join(S), k=len(S), direction=dname,
                                             perscorer=ps, sign=sname, auc=auc_fast(s * fe, ye),
                                             anchor_ok=bool(anchor_ok)))
            _scores.cache_clear()
            _data.cache_clear()
            print(tier, split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "factorial_rows.csv"), index=False)
    return df


def t_interval(g):
    """Mean over the four newcomer clusters of each tier: unit = newcomer-split mean over coalitions,
    cluster mean = mean over reporting splits, 95% t interval on the cluster means (df = clusters - 1)."""
    from scipy.stats import t as tdist
    g = g[g.split.isin(REPORT)]
    cl = g.groupby(["newcomer", "split"]).auc.mean().groupby("newcomer").mean()
    m, n = float(cl.mean()), len(cl)
    if n < 3:
        return m, np.nan, np.nan, n
    h = tdist.ppf(0.975, n - 1) * cl.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, n


def summarise(df):
    out = []
    for (tier, d, ps, s), g in df.groupby(["tier", "direction", "perscorer", "sign"]):
        est, lo, hi, n = t_interval(g)
        gg = g[g.split.isin(REPORT)]
        out.append(dict(tier=tier, direction=d, perscorer=ps, sign=s, auc=est, lo=lo, hi=hi, n_clusters=n,
                        n_cfg=len(gg), anchor_correct=gg.anchor_ok.mean()))
    sm = pd.DataFrame(out)
    sm.to_csv(os.path.join(OUT, "factorial_summary.csv"), index=False)
    return sm


def figure(sm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                         "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "Helvetica"],
                         "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "hatch.linewidth": 0.6,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(FIG, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
    shades = {"anchor": pal.ORANGE, "probe10": pal.light(pal.BLUE, 0.6), "probe20": pal.SKY, "probe50": pal.BLUE,
              "oracle": pal.GREEN}
    # hatching keeps the bars apart in grey print as well
    hatches = {"anchor": "///", "probe10": "", "probe20": "\\\\\\\\", "probe50": "----", "oracle": ""}
    hcolor = {"anchor": "0.2", "probe10": "0.2", "probe20": "0.0", "probe50": "white", "oracle": "0.2"}
    labels = {"anchor": "unlabeled anchor", "probe10": "probe sign, b = 10", "probe20": "probe sign, b = 20",
              "probe50": "probe sign, b = 50", "oracle": "oracle sign"}
    names = {"R": "R (NetFlow-v3)", "Rnf": "Rnf (no TTL/window fields)", "H": "H (coarse)"}
    # direction names on two staggered rows so that horizontal labels do not collide
    ticklab = ["equal", "\nprior", "SML", "\nSUMMA", "sync", "\noracle u"]
    for ax, tier in zip(axes, TIERS):
        t = sm[(sm.tier == tier) & (sm.perscorer == "as_is")]
        x = np.arange(len(DIRECTIONS))
        w = 0.16
        for i, s in enumerate(SIGNS):
            r = t[t.sign == s].set_index("direction").reindex(DIRECTIONS)
            ax.bar(x + (i - 2) * w, r.auc, w, yerr=[r.auc - r.lo, r.hi - r.auc], color=shades[s], hatch=hatches[s],
                   hatchcolor=hcolor[s], edgecolor="0.2", lw=0.4, label=labels[s],
                   error_kw=dict(lw=0.5, capsize=1.2, ecolor=pal.GREY))
        o = sm[(sm.tier == tier) & (sm.perscorer == "oracle_signs") & (sm.sign == "oracle")].set_index("direction").reindex(DIRECTIONS)
        ax.plot(x, o.auc, "k_", ms=10, mew=1.4, label="oracle per-detector signs")
        ax.axhline(0.5, color=pal.GREY, lw=0.5, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(ticklab)
        for k, tk in enumerate(ax.xaxis.get_major_ticks()):
            tk.tick1line.set_markersize(3.5 if k % 2 == 0 else 11)  # longer ticks lead to the lower row
        ax.set_xlim(-0.5, len(DIRECTIONS) - 0.5)
        ax.set_xlabel("direction of the joint score")
        ax.set_title(names[tier])
        ax.set_ylim(0.25, 1.0)
    axes[0].set_ylabel("AUC on the newcomer")
    h, l = axes[0].get_legend_handles_labels()
    h = [plt.Line2D([], [], color="black", lw=1.6) if lab == "oracle per-detector signs" else hh for hh, lab in zip(h, l)]
    want = [labels[s] for s in SIGNS] + ["oracle per-detector signs"]
    pos = [l.index(lab) for lab in want]
    pos = [pos[i] for i in (0, 3, 1, 4, 2, 5)]  # legend fills by column: rows read anchor, b=10, b=20 / b=50, oracle
    h, l = [h[i] for i in pos], [l[i] for i in pos]
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.8)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=2.0, handleheight=1.2,
               columnspacing=1.5, handletextpad=0.5)
    fig.savefig(os.path.join(FIG, "fig_factorial.pdf"))


if __name__ == "__main__":
    if "--figure" in sys.argv:
        figure(pd.read_csv(os.path.join(OUT, "factorial_summary.csv")))
        sys.exit(0)
    df = run()
    sm = summarise(df)
    figure(sm)
    piv = sm[sm.perscorer == "as_is"].pivot_table(index=["tier", "direction"], columns="sign", values="auc")
    print(piv[SIGNS].round(3).to_string())
    print(sm[(sm.perscorer == "oracle_signs") & (sm.sign == "oracle")][["tier", "direction", "auc"]].round(3).to_string())
