"""Figures for the realism, threat and sign-cost experiments (results/figures/).

PDF in colour (src/palette.py); markers and line styles also carry the distinctions in grey print; 3.4 in or 7 in
wide, 8 pt.
Main-text versions draw the systems that the text compares; fig_heldout_family_full.pdf, fig_temporal_full.pdf,
fig_prevalence_probe_full.pdf and fig_threats_full.pdf (extended versions) draw every system of the earlier figures.
Each figure is skipped when its CSV does not exist yet.  Means are over reporting splits 1-4 and the
configurations named in each caption; the statistics agent computes the intervals.
usage: python3 experiments/exp_q4_figures.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "results", "figures")
sys.path.insert(0, os.path.join(ROOT, "src"))
import palette as pal  # noqa: E402

os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                     "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "Helvetica"], "mathtext.fontset": "dejavusans",
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.0, "lines.markersize": 4,
                     "pdf.fonttype": 42})

# Encoding shared with experiments/exp_stats.py and experiments/exp_positive_control.py: (colour, line style, line
# width, marker, filled marker).  The newcomer-only head is the black solid reference.
STYLE = {
    "Newcomer-only head": (pal.SYSTEM["Newcomer-only head"], "-", 1.5, "o", True),
    "Certified joint head": (pal.SYSTEM["Certified joint head"], (0, (4, 1.6)), 1.2, "s", False),
    "Matched control": (pal.SYSTEM["Matched control"], (0, (1, 1.2)), 1.3, "D", False),
    "SNI-CIDS + local channels": (pal.SYSTEM["SNI-CIDS + local channels"], (0, (5, 1.5, 1, 1.5)), 1.1, "v", True),
    "SNI-CIDS as published": (pal.SYSTEM["SNI-CIDS as published"], "-", 0.9, "^", False),
    "Native fusion": (pal.SYSTEM["Native fusion"], (0, (5, 1, 1, 1, 1, 1)), 0.9, "x", True),
    "Sign-constrained joint head": (pal.SYSTEM["Sign-constrained joint head"], (0, (2, 1)), 1.0, "P", True),
    "Local tree only": (pal.SYSTEM["Local tree only"], (0, (7, 2)), 1.0, "*", True),
    "Isolation Forest": (pal.SYSTEM["Isolation Forest"], (0, (1, 2)), 1.0, "+", True),
}
# main-text versions draw the systems the text compares; the _full versions (extended) every system of the
# earlier figures
MAIN_SYSTEMS = {
    "heldout": ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS as published",
                "Native fusion"],
    "temporal": ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS as published"],
    "prevalence": ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS as published"],
    "threats": ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS as published",
                "Native fusion"],
}
FULL_SYSTEMS = {
    "heldout": MAIN_SYSTEMS["heldout"] + ["Sign-constrained joint head"],
    "temporal": MAIN_SYSTEMS["temporal"] + ["Isolation Forest"],
    "prevalence": MAIN_SYSTEMS["prevalence"] + ["Isolation Forest"],
    "threats": MAIN_SYSTEMS["threats"] + ["Sign-constrained joint head"],
}


def _cm(df, by, met):
    """Capture-cluster mean: mean over coalitions within newcomer-split, then over splits, then newcomers."""
    u = df.groupby([*by, "tier", "newcomer", "split"])[met].mean()
    c = u.groupby(level=[*by, "tier", "newcomer"]).mean()
    return c.groupby(level=by).mean()


def _logx(ax, ticks):
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _line(ax, x, y, name, ms=3.8, zorder=None, **kw):
    c, ls, lw, m, filled = STYLE.get(name, (pal.GREY, "-", 1.0, "o", True))
    if zorder is None:
        zorder = 3 if name == "Newcomer-only head" else 2
    ax.plot(x, y, color=c, marker=m, linestyle=ls, lw=lw, ms=ms, mfc=c if filled else "white", mec=c, mew=0.8,
            label=name, zorder=zorder, **kw)


def _logoff(names, step=0.035):
    """Multiplicative x offsets on a log axis so that coinciding markers stay separate."""
    return {n: float(np.exp((i - (len(names) - 1) / 2) * step)) for i, n in enumerate(names)}


def _ygrid(ax, minor=None):
    """Light horizontal gridlines at the major ticks and, if given, fainter ones every `minor` units."""
    ax.grid(axis="y", color=pal.GRID, lw=0.6)
    if minor:
        from matplotlib.ticker import MultipleLocator
        ax.yaxis.set_minor_locator(MultipleLocator(minor))
        ax.grid(axis="y", which="minor", color=pal.GRID, lw=0.5)
    ax.set_axisbelow(True)


def _legend_top(fig, h, l, ncol, top):
    fig.legend(h, l, ncol=ncol, frameon=False, loc="upper center", bbox_to_anchor=(0.5, top), handlelength=3.2,
               columnspacing=1.4)


def _read(*parts):
    p = os.path.join(ROOT, "results", *parts)
    return pd.read_csv(p) if os.path.exists(p) else None


# ------------------------------------------------------------------ sign cost
class _CensoredHandle:
    """Legend proxy for a censored point: open square with an upward arrow."""


class _CensoredHandler:
    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        from matplotlib.lines import Line2D
        from matplotlib.patches import FancyArrowPatch
        x0, y0, w, h = handlebox.xdescent, handlebox.ydescent, handlebox.width, handlebox.height
        cx, base = x0 + w / 2, y0 - 0.15 * h
        sq = Line2D([cx], [base], marker="s", ms=4, mfc="white", mec=pal.BLUE, mew=0.7, ls="")
        ar = FancyArrowPatch((cx, base), (cx, y0 + 2.1 * h), arrowstyle="-|>", color=pal.BLUE, lw=0.7,
                             mutation_scale=6, shrinkA=2.5, shrinkB=0)
        for a in (ar, sq):
            a.set_transform(handlebox.get_transform())
            handlebox.add_artist(a)
        return sq


def fig_sign_cost():
    df = _read("q3_signcost", "sign_cost.csv")
    if df is None:
        return
    d = df[df.kind == "inverted detector"].copy()
    d["p"] = np.minimum(d.pi, 1 - d.pi)
    d["x"] = 1 / (d.p * d.u ** 2)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for rate, mk, fc, ec, lab in (("natural", "o", pal.BLUE, pal.BLUE, "measured, natural prevalence"),
                                  ("0.01", "o", "none", pal.VERMILLION, "measured, prevalence 1%")):
        e = d[d.rate == rate]
        # censored: 0.95 not reached before the full probe pool (b95 missing or equal to the pool size), so the
        # true count is at least the pool size; drawn at the pool size with an upward arrow
        cens = e.b95.isna() | (e.b95 >= e.n_pool)
        ax.scatter(e.x[~cens], e.b95[~cens], s=10, marker=mk, facecolors=fc, edgecolors=ec, linewidths=0.6,
                   label=lab)
        if cens.any():
            yc = e.n_pool[cens].to_numpy(float)
            for xx, yy in zip(e.x[cens], yc):
                ax.annotate("", xy=(xx, yy * 7.0), xytext=(xx, yy), zorder=3,
                            arrowprops=dict(arrowstyle="-|>", color=ec, lw=0.7, mutation_scale=6,
                                            shrinkA=2.5, shrinkB=0))
            ax.scatter(e.x[cens], yc, s=18, marker="s", facecolors=fc, edgecolors=ec, linewidths=0.7, zorder=4)
    cens_handle = _CensoredHandle()
    xs = np.geomspace(d.x.min() * 0.8, d.x.max() * 1.2, 50)
    ax.plot(xs, 2 * np.log(4 / 0.05) * xs, color=pal.GREEN, ls="-", lw=1.2, label="upper bound $2\\log(4/\\epsilon)/(p\\,u²)$")
    # Proposition 4: b >= 3 log(1/(4 eps)) / (128 p (1-p) u^2) >= 3 log(1/(4 eps)) / (128 p u^2), drawn against 1/(p u^2)
    ax.plot(xs, 3 * np.log(1 / (4 * 0.05)) / 128 * xs, color=pal.PURPLE, ls="--", lw=1.2,
            label="lower bound $3\\log 5/(128\\,p\\,u²)$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    # decade labels without superscripts (mathtext exponents would fall below 7 pt)
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    names = {0: "1", 1: "10", 2: "100", 3: "1k", 4: "10k", 5: "100k", 6: "1M", 7: "10M", 8: "100M", 9: "1G"}
    dec = FuncFormatter(lambda v, _: names.get(int(round(np.log10(v))), f"{v:g}") if v > 0 else "")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=12))
        axis.set_major_formatter(dec)
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("$1/(p\\,u²)$,  $p=\\min(\\pi,1-\\pi)$,  $u=|\\mathrm{AUC}-1/2|$")
    ax.set_ylabel("labels for correct orientation\nwith probability 0.95")
    h, l = ax.get_legend_handles_labels()
    h.insert(2, cens_handle)
    l.insert(2, "censored at the pool size (count ≥ pool;\nfilled blue: natural, open vermilion: 1%)")
    leg = ax.legend(h, l, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, handletextpad=0.6,
                    handler_map={_CensoredHandle: _CensoredHandler()})
    leg.set_in_layout(False)
    fig.tight_layout(rect=(0, 0.33, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_sign_cost.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ held-out families
def fig_heldout_family(full=False):
    """fig_heldout_family.pdf (main: five systems) or fig_heldout_family_full.pdf (every system)."""
    parts = [_read("q4", f"heldout_family_{t}.csv") for t in ("R", "Rnf", "H")]
    parts = [p for p in parts if p is not None]
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    systems = (FULL_SYSTEMS if full else MAIN_SYSTEMS)["heldout"]
    off = _logoff(systems)
    tiers = [t for t in ("R", "Rnf", "H") if t in set(df.tier)]
    fig, axes = plt.subplots(2, len(tiers), figsize=(7.0, 4.4), sharex=True)
    axes = np.atleast_2d(axes).reshape(2, len(tiers))
    for j, t in enumerate(tiers):
        e = df[(df.tier == t) & (df.k == df[df.tier == t].k.max())]
        for i, met in enumerate(("auc", "tpr_fpr1")):
            ax = axes[i, j]
            for s in systems:
                g = _cm(e[e.system == s], ["budget"], met)
                if len(g):
                    _line(ax, np.asarray(g.index, float) * off[s], g.values, s)
            _logx(ax, [20, 50, 200])
            ax.set_xlim(15, 265)
            _ygrid(ax, 0.05 if met == "auc" else None)
            if i == 0:
                ax.set_title({"R": "NetFlow-v3 (R)", "Rnf": "R without fingerprint fields", "H": "coarse (H)"}[t])
            if j == 0:
                ax.set_ylabel({"auc": "AUC, held-out family", "tpr_fpr1": "recall at FPR 1%"}[met])
            if i == 1:
                ax.set_xlabel("probe labels b")
    h, l = axes[0, 0].get_legend_handles_labels()
    _legend_top(fig, h, l, 3, 1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig_heldout_family_full.pdf" if full else "fig_heldout_family.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ temporal
def fig_temporal(full=False):
    """fig_temporal.pdf (main: four systems) or fig_temporal_full.pdf (every system).  Panels: AUC and TPR at
    FPR 1%, each for the random roles of tier R and the temporal roles of tier Rt (shared y axis per metric)."""
    rt, r = _read("q4", "temporal_Rt.csv"), _read("q4", "temporal_R.csv")
    if rt is None:
        return
    df = pd.concat([x for x in (rt, r) if x is not None], ignore_index=True)
    systems = (FULL_SYSTEMS if full else MAIN_SYSTEMS)["temporal"]
    off = _logoff(systems)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
    panels = [("auc", "R", "(a) AUC,\nrandom roles (tier R)"), ("auc", "Rt", "(b) AUC,\ntemporal roles (tier Rt)"),
              ("tpr_fpr1", "R", "(c) TPR at FPR 1%,\nrandom roles (tier R)"),
              ("tpr_fpr1", "Rt", "(d) TPR at FPR 1%,\ntemporal roles (tier Rt)")]
    for ax, (met, t, title) in zip(axes, panels):
        for s in systems:
            g = _cm(df[(df.tier == t) & (df.system == s)], ["budget"], met)
            g = g[g.index > 0]
            if len(g):
                _line(ax, np.asarray(g.index, float) * off[s], g.values, s)
        _logx(ax, [20, 50, 200])
        ax.set_xlim(15, 265)
        ax.set_xlabel("probe labels b")
        ax.set_title(title, loc="left")
        _ygrid(ax, 0.05 if met == "auc" else None)
    for a, b_ in ((axes[0], axes[1]), (axes[2], axes[3])):
        lo = min(a.get_ylim()[0], b_.get_ylim()[0])
        hi = max(a.get_ylim()[1], b_.get_ylim()[1])
        for ax in (a, b_):
            ax.set_ylim(lo, hi)
        b_.set_yticklabels([])
    axes[0].set_ylabel("AUC")
    axes[2].set_ylabel("TPR at FPR 1%")
    h, l = axes[0].get_legend_handles_labels()
    _legend_top(fig, h, l, len(l), 1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.885), w_pad=0.6)
    fig.savefig(os.path.join(FIG, "fig_temporal_full.pdf" if full else "fig_temporal.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ prevalence x probe design
def fig_prevalence_probe(full=False):
    """fig_prevalence_probe.pdf (main: AUC of four systems; rows attack rate, columns probe design) or
    fig_prevalence_probe_full.pdf (every system, AUC and TPR at FPR 1% in separate rows)."""
    parts = [_read("q4", f"prevalence_probe_{t}.csv") for t in ("R", "H")]
    parts = [p for p in parts if p is not None]
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    df = df[df.budget > 0]
    systems = (FULL_SYSTEMS if full else MAIN_SYSTEMS)["prevalence"]
    off = _logoff(systems)
    rates, designs = ["natural", "0.05", "0.01"], ["random", "enriched", "alert"]
    rows = [(rt, met) for rt in rates for met in (("auc", "tpr_fpr1") if full else ("auc",))]
    fig, axes = plt.subplots(len(rows), len(designs), figsize=(7.0, 1.45 * len(rows) + 0.95 if full else 5.5),
                             sharex=True, squeeze=False)
    lims = {}
    for i, (rt, met) in enumerate(rows):
        for j, dz in enumerate(designs):
            ax = axes[i, j]
            e = df[(df.rate.astype(str) == rt) & (df.design == dz)]
            for s in systems:
                g = _cm(e[e.system == s], ["budget"], met)
                if len(g):
                    _line(ax, np.asarray(g.index, float) * off[s], g.values, s)
                    lo_, hi_ = lims.get(met, (np.inf, -np.inf))
                    lims[met] = (min(lo_, np.nanmin(g.values)), max(hi_, np.nanmax(g.values)))
            _logx(ax, [20, 50, 200, 500])
            ax.set_xlim(15, 650)
            _ygrid(ax)
            if i == 0:
                ax.set_title({"random": "random probe", "enriched": "attack-enriched probe",
                              "alert": "alert-driven probe (coalition alerts)"}[dz])
            if j == 0:
                ax.set_ylabel(f"attack rate {'natural' if rt == 'natural' else rt}\n"
                              + ("AUC" if met == "auc" else "TPR at FPR 1%"))
            if i == len(rows) - 1:
                ax.set_xlabel("probe labels b")
    # one y range per metric for every panel, tight around the plotted means (0.05 steps)
    for i, (rt, met) in enumerate(rows):
        lo_, hi_ = lims[met]
        y0, y1 = np.floor((lo_ - 0.01) / 0.05) * 0.05, np.ceil((hi_ + 0.01) / 0.05) * 0.05
        for j in range(len(designs)):
            axes[i, j].set_ylim(max(0.0, y0), min(1.0, y1))
            axes[i, j].yaxis.set_major_locator(plt.MultipleLocator(0.1))
            axes[i, j].yaxis.set_minor_locator(plt.MultipleLocator(0.05))
            axes[i, j].grid(axis="y", which="minor", color=pal.GRID, lw=0.5)
            if j > 0:
                axes[i, j].set_yticklabels([])
    h, l = axes[0, 0].get_legend_handles_labels()
    _legend_top(fig, h, l, len(l) if len(l) <= 5 else 3, 1.0)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()), h_pad=0.6, w_pad=0.6)
    fig.savefig(os.path.join(FIG, "fig_prevalence_probe_full.pdf" if full else "fig_prevalence_probe.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ label flips
def fig_label_flips():
    df = _read("q5", "label_flips.csv")
    if df is None:
        return
    systems = ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS as published",
               "Local tree only"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, b in zip(axes, (20, 50)):
        e = df[df.budget == b]
        for s in systems:
            g = _cm(e[e.system == s], ["flips"], "auc")
            if len(g):
                _line(ax, g.index, g.values, s)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("attack labels flipped to benign")
        ax.set_title(f"attack-enriched probe, b = {b}")
    axes[0].set_ylabel("AUC")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(FIG, "fig_label_flips.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ threats
def fig_threats(full=False):
    """Paired changes against the clean coalition: AUC under the three inversion threats (shared y axis) and
    the recall of the backdoored family at FPR 1% under T2; means of capture-cluster means, tiers R and H.
    fig_threats.pdf (main: five systems) or fig_threats_full.pdf (every system).  The newcomer-only head uses no
    member output and lies on zero, the line of no change."""
    df = _read("q5", "threats.csv")
    if df is None:
        return
    df = df[df.tier.isin(["R", "H"])]   # the positive-control tier Rs is reported in summary_threats.csv
    systems = (FULL_SYSTEMS if full else MAIN_SYSTEMS)["threats"]
    off = _logoff(systems, 0.045)
    key = ["tier", "split", "newcomer", "system", "budget"]
    clean = df[df.condition == "clean"].set_index(key)
    panels = [("T1 inverted member", "auc", "(a) T1: one member inverts every output,\nhold-outs included",
               "AUC change"),
              ("T1s selective inversion", "auc", "(b) T1s: one member inverts on the\nnewcomer's flows only",
               "AUC change"),
              ("T1c two colluding members", "auc", "(c) T1c: two of three members invert\non the newcomer's flows only",
               "AUC change"),
              ("T2 backdoored member", "recall_backdoor_family_fpr1", "(d) T2: one member scores one family\nas benign",
               "change in recall of the backdoored\nfamily at FPR 1%")]
    panels = [p for p in panels if (df.condition == p[0]).any()]
    nc = 2 if len(panels) > 2 else len(panels)
    nr = int(np.ceil(len(panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(7.0, 2.45 * nr + 0.5), squeeze=False)
    curves = {}
    for cond, met, title, lab in panels:
        e = df[df.condition == cond].set_index(key)
        dd = (e[met] - clean.loc[e.index, met]).reset_index()
        curves[cond] = {s: _cm(dd[dd.system == s], ["budget"], met) for s in systems}
    t1 = [c for c, m, _, _ in panels if m == "auc"]
    vals = [v for c in t1 for g in curves[c].values() for v in g.values if np.isfinite(v)]
    lim = (min(vals + [0]) - 0.012, max(vals + [0]) + 0.012) if vals else None
    for ax, (cond, met, title, lab) in zip(axes.ravel(), panels):
        for s in systems:
            g = curves[cond][s]
            if len(g):
                _line(ax, (np.asarray(g.index, float) + 1) * off[s], g.values, s,
                      zorder=1.5 if s == "Newcomer-only head" else 2.5)
        _logx(ax, [1, 21, 51, 201])
        ax.set_xticklabels(["0", "20", "50", "200"])
        ax.set_xlim(0.8, 260)
        ax.set_xlabel("probe labels b")
        ax.set_ylabel(lab)
        ax.set_title(title, loc="left")
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.025))
        ax.grid(axis="y", which="major", color=pal.GRID, lw=0.6)
        ax.grid(axis="y", which="minor", color=pal.GRID, lw=0.5)
        ax.set_axisbelow(True)
        if met == "auc" and lim is not None:
            ax.set_ylim(*lim)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    _legend_top(fig, h, l, 3, 1.0)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.45 * nr + 0.5)))
    fig.savefig(os.path.join(FIG, "fig_threats_full.pdf" if full else "fig_threats.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_sign_cost, fig_heldout_family, fig_temporal, fig_prevalence_probe, fig_label_flips, fig_threats):
        f()
        print("ok", f.__name__)
    # extended versions with every system (fig_heldout_family_full, fig_temporal_full,
    # fig_prevalence_probe_full, fig_threats_full)
    for f in (fig_heldout_family, fig_temporal, fig_prevalence_probe, fig_threats):
        f(full=True)
        print("ok", f.__name__, "(full)")
