"""Figures for Q2 (colour, src/palette.py; 8 pt): fig_ci_violation.pdf and fig_zero_label_orientation.pdf in
results/figures/ (fig_factorial.pdf is written by exp_q2_factorial.py).  Reads results/q2/*.csv.
usage: python3 experiments/exp_q2_figures.py
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q2 = os.path.join(ROOT, "results", "q2")
FIG = os.path.join(ROOT, "results", "figures")
sys.path.insert(0, os.path.join(ROOT, "src"))
import palette as pal  # noqa: E402
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                     "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "Helvetica"], "mathtext.fontset": "dejavusans",
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
REPORT = [1, 2, 3, 4]
ORDER = {"R": ["UNSW", "BOT", "TON", "C18"], "Rnf": ["UNSW", "BOT", "TON", "C18"], "H": ["NSL", "UNSW", "TON", "C17"]}


def ci_violation():
    dec = pd.read_csv(os.path.join(Q2, "cov_decomposition.csv"))
    pv = pd.read_csv(os.path.join(Q2, "prevalence_rows.csv"))
    pv = pv[pv.split.isin(REPORT)]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.0, 1.25]})
    cats = ["cross-member", "within-member", "pooled-member"]
    shades = {"cross-member": pal.VERMILLION, "within-member": pal.SKY, "pooled-member": pal.BLUE}
    hatch = {"cross-member": "///", "within-member": "", "pooled-member": ""}
    tiers = ["R", "Rnf", "H"]
    x = np.arange(len(tiers))
    w = 0.26
    for i, c in enumerate(cats):
        r = dec[dec.cat == c].set_index("tier").reindex(tiers)
        ax[0].bar(x + (i - 1) * w, r.within_class_share, w, color=shades[c], hatch=hatch[c], edgecolor="black", lw=0.4,
                  yerr=[r.within_class_share - r.share_split_min, r.share_split_max - r.within_class_share],
                  error_kw=dict(lw=0.6, capsize=1.5), label=c.replace("-", "–"))
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(tiers)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("within-class share of |covariance|")
    leg_a = ax[0].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                         columnspacing=1.2, handlelength=1.6, handletextpad=0.5)
    ax[0].set_title("(a) pairs by dependence category", loc="left")
    rates = sorted(pv.rate.unique())
    styles = {"R": ("-", "o", pal.BLUE), "Rnf": ("--", "s", pal.VERMILLION)}
    for tier, (ls, m, fc) in styles.items():
        t = pv[pv.tier == tier]
        if t.empty:
            continue
        cl = t.groupby(["newcomer", "rate"]).class_share.mean().unstack("rate")
        mean = cl.mean(axis=0).loc[rates]
        ax[1].plot(rates, mean, ls=ls, marker=m, mfc=fc, mec=fc, color=fc, ms=4, label=f"{tier}: class share")
        ax[1].fill_between(rates, cl.min(axis=0).loc[rates], cl.max(axis=0).loc[rates], color=pal.light(fc, 0.75),
                           alpha=0.6, lw=0)
        cos = t.groupby(["newcomer", "rate"]).cos.mean().unstack("rate").mean(axis=0).loc[rates]
        ax[1].plot(rates, cos, ls=ls, marker=m, mfc="white", mec=fc, color=fc, ms=3, lw=0.8, alpha=0.75,
                   label=f"{tier}: cosine with oracle")
    k = np.array(rates)
    ax[1].plot(rates, k * (1 - k) / 0.25 * 0.31, ":", color=pal.GREY, lw=0.9, label="$\\propto\\pi(1-\\pi)$")
    ax[1].set_xscale("log")
    ax[1].set_xticks(rates)
    ax[1].set_xticklabels([f"{r:g}" for r in rates])
    ax[1].minorticks_off()
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("attack rate of the unlabeled sample")
    ax[1].set_ylabel("class share or cosine with oracle")
    ax[1].set_title("(b) cross-member pairs, prevalence sweep", loc="left")
    from matplotlib.patches import Patch
    h, l = ax[1].get_legend_handles_labels()
    h.append(Patch(facecolor=pal.LIGHTGREY, edgecolor="none"))
    l.append("range over newcomers")
    # legend fills by column: R entries and the reference curve on the left, Rnf entries and the band on the right
    pick = [0, 1, 4, 2, 3, 5] if len(h) == 6 else list(range(len(h)))
    leg_b = ax[1].legend([h[i] for i in pick], [l[i] for i in pick], frameon=False, fontsize=7.5, loc="upper center",
                         bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.2, handlelength=2.4, handletextpad=0.5)
    for lg in (leg_a, leg_b):
        lg.set_in_layout(False)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=2.0)
    fig.savefig(os.path.join(FIG, "fig_ci_violation.pdf"))
    plt.close(fig)


def zero_label():
    z = pd.read_csv(os.path.join(Q2, "zero_label_rows.csv"))
    z = z[z.split.isin(REPORT) & ((z.k == 3) | (z.score == "Isolation forest"))]
    scores = ["Native fusion", "SUMMA", "Pooled", "Isolation forest"]
    marks = {"Native fusion": ("o", pal.SYSTEM["Native fusion"]), "SUMMA": ("s", pal.SYSTEM["SUMMA"]),
             "Pooled": ("^", pal.SYSTEM["Pooled"]), "Isolation forest": ("D", pal.PURPLE)}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, tier in zip(axes, ("R", "Rnf", "H")):
        t = z[z.tier == tier]
        for j, T in enumerate(ORDER[tier]):
            for i, s in enumerate(scores):
                v = t[(t.newcomer == T) & (t.score == s)].auc
                if v.empty:
                    continue
                xx = j + (i - 1.5) * 0.18
                m, fc = marks[s]
                ax.plot([xx, xx], [v.min(), v.max()], color=fc, lw=0.9)
                ax.scatter(xx, v.mean(), marker=m, s=18, facecolor=fc, edgecolor="black", lw=0.4, zorder=3,
                           label=s if j == 0 else None)
        ax.axhline(0.5, color=pal.GREY, ls=":", lw=0.7)
        ax.set_xticks(range(4))
        ax.set_xticklabels(ORDER[tier])
        ax.set_xlabel("newcomer")
        ax.set_title({"R": "R", "Rnf": "Rnf", "H": "H"}[tier])
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("zero-label AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.savefig(os.path.join(FIG, "fig_zero_label_orientation.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    if os.path.exists(os.path.join(Q2, "zero_label_rows.csv")):
        zero_label()
    if os.path.exists(os.path.join(Q2, "prevalence_rows.csv")):
        ci_violation()
