"""Figures for Q1 (grayscale-readable, 8 pt): fig_inversion_heatmap.pdf, fig_inversion_stability.pdf,
fig_feature_flips.pdf in results/figures/.  Reads results/q1/*.csv.
usage: python3 experiments/exp_q1_figures.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q1 = os.path.join(ROOT, "results", "q1")
FIG = os.path.join(ROOT, "results", "figures")
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                     "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "Helvetica"], "mathtext.fontset": "dejavusans",
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "legend.title_fontsize": 8,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
ORDER = {"R": ["UNSW", "BOT", "TON", "C18"], "Rnf": ["UNSW", "BOT", "TON", "C18"], "H": ["NSL", "UNSW", "TON", "C17"]}
TITLE = {"R": "R (NetFlow-v3, 46 features)", "Rnf": "Rnf (TTL and window fields removed)", "H": "H (coarse, 6 features)"}
LEARN = {"gbt": "GBT", "mlp": "MLP"}


def heatmap(pairs):
    # Cells print the mean over splits 1-4 only (8 pt); the split ranges (min_auc, max_auc) did not fit at a
    # legible size and are drawn per split in fig_inversion_stability.pdf.
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0))
    for ax, tier in zip(axes, ("R", "Rnf", "H")):
        cs = ORDER[tier]
        rows = [(M, l) for M in cs for l in ("gbt", "mlp")]
        A = np.full((len(rows), len(cs)), np.nan)
        lo, hi = A.copy(), A.copy()
        p = pairs[pairs.tier == tier].set_index(["source", "learner", "newcomer"])
        for i, (M, l) in enumerate(rows):
            for j, T in enumerate(cs):
                if T != M:
                    r = p.loc[(M, l, T)]
                    A[i, j], lo[i, j], hi[i, j] = r.mean_auc, r.min_auc, r.max_auc
        ax.imshow(np.ma.masked_invalid(A), cmap="Greys_r", vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(cs)):
                if np.isnan(A[i, j]):
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec="0.7", hatch="////", lw=0.3))
                    continue
                col = "white" if A[i, j] < 0.45 else "black"
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", color=col, fontsize=8,
                        fontweight="bold" if A[i, j] < 0.5 else "normal")
                if A[i, j] < 0.5:
                    ax.add_patch(Rectangle((j - 0.44, i - 0.42), 0.88, 0.84, fc="none", ec="black" if col == "black" else "white", lw=1.0))
        ax.set_xticks(range(len(cs)))
        ax.set_xticklabels(cs)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{M} {LEARN[l]}" for M, l in rows])
        ax.set_xlabel("newcomer")
        ax.set_title(TITLE[tier], fontsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("member detector")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "fig_inversion_heatmap.pdf"))
    plt.close(fig)


def stability(rows):
    d = rows[rows.split.isin([1, 2, 3, 4])]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 5.4))
    marks = {1: "o", 2: "s", 3: "^", 4: "D"}
    for ax, tier in zip(axes, ("R", "Rnf", "H")):
        t = d[d.tier == tier]
        order = t.groupby("pair").auc.mean().sort_values().index.tolist()
        for y, pr in enumerate(order):
            v = t[t.pair == pr].sort_values("split")
            mn, mx = v.auc.min(), v.auc.max()
            flip = mn < 0.5 <= mx
            ax.plot([mn, mx], [y, y], color="black" if flip else "0.6", lw=1.4 if flip else 0.8, zorder=1)
            for _, r in v.iterrows():
                ax.scatter(r.auc, y, marker=marks[r.split], s=14, facecolor="white" if r.split % 2 else "black",
                           edgecolor="black", lw=0.5, zorder=2, clip_on=False)
            ax.plot([v.auc.mean()] * 2, [y - 0.38, y + 0.38], color="black", lw=1.0, zorder=3)
        ax.axvline(0.5, color="black", ls=":", lw=0.7)
        lab = [p.replace(":gbt", " GBT").replace(":mlp", " MLP").replace("->", " → ") for p in order]
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(lab, fontsize=8)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.tick_params(axis="y", length=2, pad=2)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("AUC on the newcomer")
        ax.set_title(TITLE[tier].replace(" (", "\n("), fontsize=8)
    top = [plt.Line2D([], [], marker=marks[s], ls="", mfc="white" if s % 2 else "black", mec="black", ms=4.5,
                      label=f"split {s}") for s in marks]
    bottom = [plt.Line2D([], [], color="black", marker="|", ls="", ms=8, mew=1.0, label="mean of splits 1–4"),
              plt.Line2D([], [], color="black", lw=1.4, label="range crosses 0.5 (orientation changes)"),
              plt.Line2D([], [], color="0.6", lw=0.8, label="range on one side of 0.5"),
              plt.Line2D([], [], color="black", ls=":", lw=0.7, label="AUC = 0.5")]
    handles = [h for pair in zip(top, bottom) for h in pair]  # legend fills by column: splits in row 1
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=0.8)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, columnspacing=1.2,
               handletextpad=0.5)
    fig.savefig(os.path.join(FIG, "fig_inversion_stability.pdf"))
    plt.close(fig)


def feature_flips(sp):
    t = sp[sp.tier == "R"].sort_values("spread", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    marks = {"UNSW": ("o", "black"), "BOT": ("s", "white"), "TON": ("^", "0.55"), "C18": ("D", "white")}
    for y, (_, r) in enumerate(t.iterrows()):
        vals = [r[c] for c in marks]
        ax.plot([min(vals), max(vals)], [y, y], color="0.7", lw=0.8, zorder=1)
        for c, (m, fc) in marks.items():
            ax.scatter(r[c], y, marker=m, s=16, facecolor=fc, edgecolor="black", lw=0.6, zorder=2, clip_on=False)
    ax.axvline(0.5, color="black", ls=":", lw=0.7)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f + (" †" if fp else "") for f, fp in zip(t.feature, t.fingerprint)], fontsize=7)
    ax.tick_params(axis="y", length=2, pad=2)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xlim(0, 1)
    ax.set_xlabel("univariate AUC of the feature")
    handles = [plt.Line2D([], [], marker=m, ls="", mfc=fc, mec="black", ms=4.5, label=c) for c, (m, fc) in marks.items()]
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8,
               handlelength=0.8, handletextpad=0.5, columnspacing=1.4,
               title="capture (newcomer data set)", title_fontsize=8)
    fig.savefig(os.path.join(FIG, "fig_feature_flips.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    heatmap(pd.read_csv(os.path.join(Q1, "inversion_pairs.csv")))
    stability(pd.read_csv(os.path.join(Q1, "inversion_rows.csv")))
    feature_flips(pd.read_csv(os.path.join(Q1, "feature_auc_spread.csv")))
