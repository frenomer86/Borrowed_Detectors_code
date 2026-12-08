"""Positive control: can the evaluation detect a benefit of borrowing when the members resemble the newcomer?

Tier Rs (src/vane_data.py similar): the deduplicated tier-R pool of UNSW (NF-UNSW-NB15-v3) and of TON
(NF-ToN-IoT-v3) is split, per reported split, into four random parts stratified by label and attack family;
each part plays the newcomer once and the other three parts of its capture form its coalitions (all subsets
of size 1-3).  Member detectors, pooled detector, cross-fitted tree channel and the reduced grid are built
by experiments/build_rs.sh with the frozen split-0 tuning.

Statistics.  Unit within a capture = newcomer part (mean over its coalitions and splits 1-4).  Per capture:
mean of the four part means with the t interval on them (df = 3).  Across captures: mean of the two capture
means with their range; two clusters admit no t interval.  Tier R reference curves use the paper's
convention (mean of the four newcomer cluster means, t interval with df = 3).

Outputs (results/positive_control/)
  rows.csv                every store row of tier Rs (splits 1-4) with the capture of the newcomer part
  summary_auc.csv         AUC by system, budget and capture (Rs), plus tier R reference rows (the tier-R rows of
                          SNI-CIDS as published are appended at the end of the file, after the earlier rows).  Columns: capture
                          (UNSW, TON, 'both' = mean of the two capture means, 'four captures' = tier R); mean;
                          lo, hi (per capture: 95% t on the four part means, df = 3; tier R: 95% t on the four
                          newcomer cluster means, df = 3; truncated to [0, 1] for AUC and [-1, 1] for differences,
                          flag 'truncated'; empty for 'both'); range_lo, range_hi (range of the two
                          capture means, 'both' rows only); unit_min, unit_max (smallest and largest part mean, or
                          newcomer cluster mean in tier R); n_units; n_cfg (configurations paired); unit; interval
  summary_diff.csv        joint head minus newcomer-only head, paired within configurations, by budget
  zero_shot.csv           AUC of every member detector (tree ensemble, perceptron) on every newcomer part of its
                          capture (evaluation role), splits 1-4; tier R rows for reference
  summary_zero_shot.csv   mean, minimum and number of inverted (AUC < 0.5) member-newcomer cases
  design.csv              role sizes, attack rates and scale factor per capture (data/MANIFEST.json)
  probe_positives.csv     attack flows in the probe prefix of every newcomer part, budget and split
  results/figures/fig_positive_control.pdf: three panels, (a) Rs ToN-IoT parts, (b) Rs UNSW-NB15
                          parts (per-capture t intervals on the four part means), (c) tier R (paper's convention)

usage: python3 experiments/exp_positive_control.py [--no-figure]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import stats as st  # noqa: E402
from scorers import CORPORA, capture_groups, peers  # noqa: E402
from store import load_store  # noqa: E402
from release import missing_inputs, write_csv  # noqa: E402
import palette as pal  # noqa: E402

OUT = os.path.join(ROOT, "results", "positive_control")
FIG = os.path.join(ROOT, "results", "figures")
SPL = [1, 2, 3, 4]
BUDGETS = [0, 10, 20, 50, 100, 200, 500]
CEIL_B = 5000
NEWCOMER = "Newcomer-only head"
# display name -> store name
SYSTEMS = {
    "Newcomer-only head": "Newcomer-only head",
    "Certified joint head": "VANE",
    "Sign-constrained joint head": "VANE sign-constrained",
    "Matched control": "Matched control (all channels, no polarity)",
    "SNI-CIDS as published": "SNI-CIDS as published",
    "SNI-CIDS + local channels": "SNI-CIDS + local channels",
    "Local tree only": "Local tree only",
    "Coalition ceiling": "Coalition ceiling",
    "Local ceiling": "Local ceiling",
}
JOINT = ["Certified joint head", "Sign-constrained joint head", "Matched control", "SNI-CIDS as published",
         "SNI-CIDS + local channels"]
FIG_SYSTEMS = ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS + local channels",
               "SNI-CIDS as published"]
# tier-R reference rows of summary_auc.csv in their original order; SNI-CIDS as published is appended after them
R_SYSTEMS = ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS + local channels"]
R_SYSTEMS_APPENDED = ["SNI-CIDS as published"]
# encoding shared with experiments/exp_stats.py and experiments/exp_q4_figures.py:
# (colour, line style, line width, marker, filled marker)
STYLE = {
    "Newcomer-only head": (pal.SYSTEM["Newcomer-only head"], "-", 1.5, "o", True),
    "Certified joint head": (pal.SYSTEM["Certified joint head"], (0, (4, 1.6)), 1.2, "s", False),
    "Matched control": (pal.SYSTEM["Matched control"], (0, (1, 1.2)), 1.3, "D", False),
    "SNI-CIDS + local channels": (pal.SYSTEM["SNI-CIDS + local channels"], (0, (5, 1.5, 1, 1.5)), 1.1, "v", True),
    "SNI-CIDS as published": (pal.SYSTEM["SNI-CIDS as published"], "-", 0.9, "^", False),
}
CEILING_STYLE = (pal.ORANGE, "*")   # coalition ceiling (whole probe pool), drawn in a separate column "pool"
UNIT_RS = "newcomer part (mean over its coalitions and splits 1-4)"
UNIT_R = "newcomer cluster (mean over its coalitions and splits 1-4)"


def units(df, tier, system, b, other=None):
    """Newcomer-split units (mean over coalitions); paired difference to `other` when given."""
    base = df[(df.tier == tier) & (df.b == b) & df.split.isin(SPL)]
    if other is None:
        return st.unit_values(base, system, "auc", tier, b, SPL)
    return st.unit_diffs(base, system, other, "auc", tier, b, SPL)


def summarize_rs(u, **key):
    rows = []
    per, over = st.capture_summary(u)
    for x in per + ([over] if over else []):
        rows.append(dict(tier="Rs", **key, **x))
    return rows


def summarize_r(u, **key):
    cm = st.cluster_means(u)
    r = st.t_interval(cm.values)
    row = dict(tier="R", **key, capture="four captures", unit=UNIT_R,
               interval=f"t on {r['n']} newcomer cluster means, df = {r['df']}", mean=r["mean"], lo=r["lo"],
               hi=r["hi"], n_units=r["n"], unit_min=float(cm.min()), unit_max=float(cm.max()))
    if "n_cfg" in u.columns:
        row["n_cfg"] = int(u["n_cfg"].sum())
    return [row]


def truncate(d, lo_lim, hi_lim):
    """t intervals truncated to the range of the quantity, as in the paper's tables (flag 'truncated')."""
    out = [st.clip_range(a, b, lo_lim, hi_lim) for a, b in zip(d["lo"], d["hi"])]
    d["lo"], d["hi"], d["truncated"] = [x[0] for x in out], [x[1] for x in out], [x[2] for x in out]
    return d


def summaries(df):
    auc, diff = [], []
    for disp, sname in SYSTEMS.items():
        bs = [CEIL_B] if "ceiling" in disp else BUDGETS
        for b in bs:
            u = units(df, "Rs", sname, b)
            if not u.empty:
                auc += summarize_rs(u, system=disp, store_system=sname, b=b)
            u = units(df, "R", sname, b)
            if not u.empty and disp in R_SYSTEMS + ["Coalition ceiling", "Local ceiling"]:
                auc += summarize_r(u, system=disp, store_system=sname, b=b)
    for disp in R_SYSTEMS_APPENDED:   # appended so that every earlier row keeps its place and its bytes
        for b in BUDGETS:
            u = units(df, "R", SYSTEMS[disp], b)
            if not u.empty:
                auc += summarize_r(u, system=disp, store_system=SYSTEMS[disp], b=b)
    for disp in JOINT:
        for b in BUDGETS:
            for tier, fn in (("Rs", summarize_rs), ("R", summarize_r)):
                u = units(df, tier, SYSTEMS[disp], b, other=SYSTEMS[NEWCOMER])
                if u.empty:
                    continue
                diff += fn(u, system=disp, other=NEWCOMER, b=b)
    cols = ["tier", "system", "store_system", "other", "b", "capture", "mean", "lo", "hi", "truncated", "range_lo",
            "range_hi", "unit_min", "unit_max", "n_units", "n_cfg", "unit", "interval"]
    A = truncate(pd.DataFrame(auc), 0.0, 1.0)
    D = truncate(pd.DataFrame(diff), -1.0, 1.0)
    return A[[c for c in cols if c in A.columns]], D[[c for c in cols if c in D.columns]]


def zero_shot(tier, splits):
    """Zero-shot AUC of every member detector on every newcomer's evaluation flows (scorer cache and data arrays).
    Without them (release package) the rows of the shipped results/positive_control/zero_shot.csv are used."""
    from sklearn.metrics import roc_auc_score
    need = [os.path.join(ROOT, "cache", tier, f"split{s}", "scores.npz") for s in splits] + \
           [os.path.join(ROOT, "data", tier, f"split{s}", f"{T}.npz") for s in splits for T in CORPORA[tier]]
    if not all(os.path.exists(q) for q in need):
        shipped = os.path.join(OUT, "zero_shot.csv")
        if not os.path.exists(shipped):
            missing_inputs(f"the scorer cache and data arrays of tier {tier}")
        print(f"zero-shot AUCs of tier {tier}: scorer cache or data arrays absent, shipped {os.path.relpath(shipped, ROOT)} used")
        z = pd.read_csv(shipped, float_precision="round_trip")   # exact floats, so the file is rewritten unchanged
        return z[z.tier == tier].to_dict("records")
    rows = []
    ddir = tier
    for s in splits:
        p = os.path.join(ROOT, "cache", tier, f"split{s}", "scores.npz")
        if not os.path.exists(p):
            continue
        sc = np.load(p)
        for T in CORPORA[tier]:
            y = np.load(os.path.join(ROOT, "data", ddir, f"split{s}", f"{T}.npz"), allow_pickle=True)["y_eval"]
            for M in peers(tier, T):
                for learner in ("gbt", "mlp"):
                    k = f"{M}:{learner}|{T}|eval"
                    if k in sc.files:
                        rows.append(dict(tier=tier, split=s, capture=st.part_capture(T) if tier == "Rs" else T,
                                         member=M, learner=learner, newcomer=T, auc=float(roc_auc_score(y, sc[k]))))
    return rows


def zero_shot_summary(z):
    out = []
    for tier, g in z.groupby("tier"):
        groups = [("all", g)] + ([(c, gc) for c, gc in g.groupby("capture")] if tier == "Rs" else [])
        for cap, gg in groups:
            out.append(dict(tier=tier, capture=cap, n_cases=len(gg), mean_auc=gg.auc.mean(), median_auc=gg.auc.median(),
                            min_auc=gg.auc.min(), max_auc=gg.auc.max(), n_inverted=int((gg.auc < 0.5).sum()),
                            n_below_0_9=int((gg.auc < 0.9).sum()),
                            cases="member detector (tree ensemble or perceptron) x newcomer x split 1-4; "
                                  + ("members = the other three parts of the newcomer's capture" if tier == "Rs"
                                     else "members = the other three captures of tier R")))
    return pd.DataFrame(out)


def design():
    man = json.load(open(os.path.join(ROOT, "data", "MANIFEST.json")))
    pc = man["protocol"]["similar_Rs"]["capture"]
    rows = []
    for cap, d in pc.items():
        for r, pl in d["role_plan"].items():
            rows.append(dict(capture=cap, role=r, benign=pl["benign"], attack=pl["attack"],
                             n=pl["benign"] + pl["attack"], attack_rate=pl["attack"] / (pl["benign"] + pl["attack"]),
                             scale_factor=d["scale_factor"], rows_dedup=d["rows_dedup"],
                             attacks_dedup=d["attacks_dedup"], guaranteed_benign_per_part=d["guaranteed_per_part"]["benign"],
                             guaranteed_attack_per_part=d["guaranteed_per_part"]["attack"]))
    return pd.DataFrame(rows)


def probe_positives():
    shipped = os.path.join(OUT, "probe_positives.csv")
    if not all(os.path.exists(os.path.join(ROOT, "data", "Rs", f"split{s}", f"{T}.npz")) for s in SPL for T in CORPORA["Rs"]):
        if not os.path.exists(shipped):
            missing_inputs("the data arrays of tier Rs")
        print("probe positives of tier Rs: data arrays absent, shipped file kept")
        return None
    rows = []
    for s in SPL:
        for T in CORPORA["Rs"]:
            yp = np.load(os.path.join(ROOT, "data", "Rs", f"split{s}", f"{T}.npz"), allow_pickle=True)["y_probe"]
            for b in BUDGETS[1:] + [CEIL_B]:
                bb = min(b, len(yp))
                rows.append(dict(split=s, newcomer=T, capture=st.part_capture(T), b=b, n=bb, n1=int(yp[:bb].sum()),
                                 pool=len(yp)))
    return pd.DataFrame(rows)


def figure(A, path_pdf):
    """Three panels in one row: (a) tier Rs, ToN-IoT parts; (b) tier Rs, UNSW-NB15 parts (marker = mean of the
    four newcomer-part means of the capture, bar = 95% t interval on them, df = 3); (c) tier R (mean of the four
    newcomer cluster means, 95% t interval, df = 3).  Each panel has its own y range; a mean far below the range (the
    newcomer-only head at b = 0 on ToN-IoT parts) is left out of its line and marked by an arrow with its value.  The column 'pool' gives the
    coalition ceiling (head over the coalition's detectors fitted on the whole probe pool)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                         "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "Helvetica"],
                         "mathtext.fontset": "dejavusans", "axes.titlesize": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.0, "lines.markersize": 4, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    off = {n: (i - (len(FIG_SYSTEMS) - 1) / 2) * 0.1 for i, n in enumerate(FIG_SYSTEMS)}
    xpool = len(BUDGETS) + 0.5
    panels = [("Rs", "TON", "(a) Rs: ToN-IoT parts"), ("Rs", "UNSW", "(b) Rs: UNSW-NB15 parts"),
              ("R", "four captures", "(c) R: members from other captures")]
    for ax, (tier, cap, title) in zip(axes, panels):
        q_all = A[(A.tier == tier) & (A.capture == cap) & A.system.isin(FIG_SYSTEMS) & A.b.isin(BUDGETS)]
        ceil = A[(A.tier == tier) & (A.capture == cap) & (A.system == "Coalition ceiling")]
        # y range: every mean except a b = 0 mean far below the rest, and the interval ends from b = 10 on
        later = q_all[q_all.b > 0]
        floor_ = min(later["mean"].min(), later["lo"].min()) - 0.1
        off_scale = q_all[(q_all.b == 0) & (q_all["mean"] < floor_)]
        keep = q_all.drop(off_scale.index)
        lo_ = min(keep["mean"].min(), later["lo"].min(), ceil["lo"].min() if len(ceil) else 1.0)
        hi_ = max(keep["mean"].max(), later["hi"].max(), ceil["hi"].max() if len(ceil) else 0.0)
        step = 0.05 if hi_ - lo_ > 0.15 else 0.01
        y0 = np.floor((lo_ - step / 4) / step) * step
        y1 = min(1.0, np.ceil((hi_ + 0.003) / 0.01) * 0.01) + (0.004 if hi_ >= 0.995 else 0.0)
        for disp in FIG_SYSTEMS:
            q = q_all[(q_all.system == disp) & ~q_all.index.isin(off_scale.index)].sort_values("b")
            if q.empty:
                continue
            x = np.array([BUDGETS.index(b) for b in q.b]) + off[disp]
            c, ls, lw, m, filled = STYLE[disp]
            ref = disp == NEWCOMER
            ax.errorbar(x, q["mean"].values, yerr=[q["mean"].values - q.lo.values, q.hi.values - q["mean"].values],
                        color=c, ls=ls, lw=lw, marker=m, ms=3.8, mfc=c if filled else "white", mec=c, mew=0.8,
                        elinewidth=0.6, capsize=1.6, capthick=0.6, label=disp, zorder=3 if ref else 2)
        for r in off_scale.itertuples():
            xo = BUDGETS.index(r.b) + off[r.system]
            ax.annotate("", xy=(xo, y0), xytext=(xo, y0 + 0.14 * (y1 - y0)),
                        arrowprops=dict(arrowstyle="-|>", color=STYLE[r.system][0], lw=0.8, mutation_scale=7,
                                        shrinkA=0, shrinkB=0), zorder=4)
            ax.text(xo + 0.15, y0 + 0.02 * (y1 - y0), f"{r.mean:.2f}", ha="left", va="bottom", fontsize=7, zorder=4)
        if len(ceil):
            r = ceil.iloc[0]
            ax.errorbar([xpool], [r["mean"]], yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt=CEILING_STYLE[1],
                        color=CEILING_STYLE[0], ms=6.5, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3,
                        label="coalition ceiling (whole probe pool)")
        ax.axvline(len(BUDGETS) - 0.25, color=pal.LIGHTGREY, lw=0.6, zorder=0)
        ax.axhline(0.5, color=pal.GREY, lw=0.7, ls=":", zorder=0)
        ax.set_xticks(list(range(len(BUDGETS))) + [xpool])
        ax.set_xticklabels([str(b) for b in BUDGETS] + ["pool"])
        ax.set_xlim(-0.5, xpool + 0.5)
        ax.set_ylim(y0, y1)
        major = step if step == 0.01 else 0.1 if y1 - y0 > 0.45 else 0.05
        ax.yaxis.set_major_locator(MultipleLocator(major))
        ax.yaxis.set_minor_locator(MultipleLocator(major / 2 if step == 0.05 else step))
        ax.grid(axis="y", which="major", color=pal.GRID, lw=0.6)
        ax.grid(axis="y", which="minor", color=pal.GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("labeled newcomer flows $b$")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("AUC on evaluation flows")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handlelength=3.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.9)
    fig.savefig(path_pdf)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_store()
    rs = df[(df.tier == "Rs") & df.split.isin(SPL)].copy()
    if rs.empty:
        print("no tier-Rs rows in the store (run sh experiments/build_rs.sh and python3 src/store.py)")
        return
    inv = {v: k for k, v in SYSTEMS.items()}
    rs.insert(rs.columns.get_loc("system") + 1, "display", rs["system"].map(inv).fillna(rs["system"]))
    rs.insert(rs.columns.get_loc("T") + 1, "capture", rs["T"].map(st.part_capture))
    keep = [c for c in ["tier", "split", "T", "capture", "S", "k", "system", "display", "b", "n1", "auc", "ap", "f1",
                        "ece", "brier", "phi", "certified", "status"] if c in rs.columns]
    A, D = summaries(df)
    z = pd.DataFrame(zero_shot("Rs", SPL) + zero_shot("R", SPL))
    Z = zero_shot_summary(z)
    pp = probe_positives()
    # every output is complete before any file is replaced (atomic writes)
    write_csv(rs[keep].sort_values(["split", "T", "S", "system", "b"]), os.path.join(OUT, "rows.csv"), index=False)
    write_csv(A, os.path.join(OUT, "summary_auc.csv"), index=False)
    write_csv(D, os.path.join(OUT, "summary_diff.csv"), index=False)
    write_csv(z, os.path.join(OUT, "zero_shot.csv"), index=False)
    write_csv(Z, os.path.join(OUT, "summary_zero_shot.csv"), index=False)
    write_csv(design(), os.path.join(OUT, "design.csv"), index=False)
    if pp is not None:
        write_csv(pp, os.path.join(OUT, "probe_positives.csv"), index=False)
    # coverage of the grid: every configuration of every newcomer part at every budget
    n_cfg = sum(2 ** len(peers("Rs", T)) - 1 for T in CORPORA["Rs"])
    cov = rs.groupby(["system", "split"]).apply(lambda g: g[["T", "S"]].drop_duplicates().shape[0], include_groups=False)
    print(f"tier Rs: {len(rs)} rows, {n_cfg} configurations per split; configurations per (system, split): "
          f"{sorted(set(cov.values.tolist()))}; capture groups {capture_groups('Rs')}")
    if "--no-figure" not in sys.argv:
        figure(A, os.path.join(FIG, "fig_positive_control.pdf"))
    show = A[(A.capture.isin(["both", "four captures"])) & A.system.isin(FIG_SYSTEMS) & A.b.isin([0, 10, 20, 50, 200])]
    print(show.pivot_table(index=["tier", "system"], columns="b", values="mean").round(3).to_string())
    d = D[(D.capture.isin(["both", "four captures"])) & D.b.isin([0, 10, 20, 50, 200])]
    print(d.pivot_table(index=["tier", "system"], columns="b", values="mean").round(3).to_string())
    print(Z.round(3).to_string())


if __name__ == "__main__":
    main()
