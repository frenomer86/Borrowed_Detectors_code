"""Build the two compact tables of the article from the full tables written by the pipeline.

tab_allsystems.tex: AUC of every system on tiers R, Rnf and H at b = 0, 20, 50, 200, with
average precision and expected calibration error at b = 20 (read from tab_main_{R,Rnf,H}.tex,
tab_supp_ap.tex and tab_supp_ece.tex).
tab_ablation.tex: AUC of the certified joint head and its variants at b = 20 and 200
(read from tab_supp_ablation.tex).
tab_further.tex: summary of further experiments; its numbers are macros of paper/numbers.tex, except the
synthetic-coalition and sensitivity values, which are read from tab_synthetic.tex and tab_sensitivity.tex.

Usage: python3 scripts/make_compact_tables.py   (run from the package root, after the stats step)
"""
import os
import re

ROOT = os.environ.get("VANE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "paper", "tables")
BUDGETS = [0, 10, 20, 50, 200, 500]
SOURCE = "% source: script scripts/make_compact_tables.py\n"


def parse(name):
    rows, tier = {}, None
    with open(os.path.join(TAB, name)) as fh:
        for line in fh:
            m = re.match(r"\\multicolumn\{\d+\}\{l\}\{\\textbf\{Tier (\w+)", line)
            if m:
                tier = m.group(1)
                continue
            s = line.strip()
            if "&" in s and "\\\\" in s and not s.startswith(("System", "$", "&")):
                parts = [p.strip() for p in s.split("\\\\")[0].split("&")]
                vals = []
                for p in parts[1:]:
                    mm = re.match(r"(-?[\d.]+|--|n\.e\.)", p)
                    vals.append(mm.group(1) if mm else p)
                rows[(tier, parts[0])] = vals
    return rows


def main_tables():
    auc = {}
    for t in ("R", "Rnf", "H"):
        for (_, n), v in parse(f"tab_main_{t}.tex").items():
            auc[(t, n)] = v
    return auc


GROUPS = [
    ("Coalition only, orientation preserving",
     ["Native fusion", "Pooled", "Importance weighting", "CORAL", "DANN", "MDAN",
      "Multi-source SHOT-IM", "SML", "SUMMA"]),
    ("Coalition only, label oriented", ["Probe flip", "Probe-AUC weights", "SUMMA + probe sign"]),
    ("Newcomer only", ["Newcomer-only head", "Isolation Forest", "Local tree only"]),
    ("Joint heads and published integration methods",
     ["Matched control", "Certified joint head", "Sign-constrained joint head", "HTL, all channels",
      "SNI-CIDS as published", "SNI-CIDS + local channels", "Pooled fine-tuning", "DANN fine-tuned",
      "FedAvg + personal head"]),
]

ABLATION = [
    ("Certified joint head", "Certified joint head"),
    ("without unlabeled synchronization", "Certified head -sync"),
    ("without certification gate", "Certified head -gate"),
    ("without coalition prior", "Certified head -prior"),
    ("without pooled detector", "Certified head -pooled"),
    ("without linear channel", "Certified head -lin"),
    ("without tree channel", "Certified head -local"),
    ("without both newcomer channels", "Certified head -local -lin"),
    ("sign-pattern posterior", "Certified head sign-pattern posterior"),
    ("explicit Mann--Whitney sign test", "Certified head explicit sign test"),
    ("z-scored logits", "Certified head z-score"),
]


def write_allsystems():
    auc = main_tables()
    ap, ece = parse("tab_supp_ap.tex"), parse("tab_supp_ece.tex")
    idx = [BUDGETS.index(b) for b in (0, 20, 50, 200)]
    i20 = BUDGETS.index(20)
    out = [r"""\begin{table*}[t]
\centering
\caption{Every system on the three tiers, splits 1--4: AUC at four budgets, average precision (AP) and expected calibration error (ECE, lower is better) at $b=20$. Each entry is the mean of the four newcomer cluster means; the 95\% $t$ intervals of the comparisons that the article tests are in Table~\ref{tab:primary-main} and Figure~\ref{fig:value-of-borrowing}. A dash marks a system that has no output without labels.}
\label{tab:allsystems}
\scriptsize
\setlength{\tabcolsep}{2.1pt}
\begin{tabular}{@{}l cccc cccc cccc ccc ccc@{}}
\toprule
 & \multicolumn{4}{c}{AUC, tier R} & \multicolumn{4}{c}{AUC, tier Rnf} & \multicolumn{4}{c}{AUC, tier H} & \multicolumn{3}{c}{AP, $b=20$} & \multicolumn{3}{c}{ECE, $b=20$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-16}\cmidrule(l){17-19}
System & 0 & 20 & 50 & 200 & 0 & 20 & 50 & 200 & 0 & 20 & 50 & 200 & R & Rnf & H & R & Rnf & H \\
\midrule"""]
    for group, names in GROUPS:
        out.append(r"\multicolumn{19}{@{}l}{\textit{%s}} \\" % group)
        for n in names:
            cells = []
            for t in ("R", "Rnf", "H"):
                v = auc.get((t, n))
                cells += [v[i] if v else "--" for i in idx]
            for d in (ap, ece):
                for t in ("R", "Rnf", "H"):
                    v = d.get((t, n))
                    cells.append(v[i20] if v else "--")
            out.append(n + " & " + " & ".join(cells) + r" \\")
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table*}")
    with open(os.path.join(TAB, "tab_allsystems.tex"), "w") as fh:
        fh.write(SOURCE + "\n".join(out) + "\n")


def write_ablation():
    ab = parse("tab_supp_ablation.tex")
    i20, i200 = BUDGETS.index(20), BUDGETS.index(200)
    out = [r"""\begin{table}[t]
\centering
\caption{Ablation of the certified joint head: AUC at $b=20$ and $b=200$, means of the four newcomer cluster means, splits 1--4. Each variant removes or replaces one or two components.}
\label{tab:ablation}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{Tier R} & \multicolumn{2}{c}{Tier Rnf} & \multicolumn{2}{c}{Tier H} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Variant & 20 & 200 & 20 & 200 & 20 & 200 \\
\midrule"""]
    for label, key in ABLATION:
        cells = []
        for t in ("R", "Rnf", "H"):
            v = ab.get((t, key))
            cells += [v[i20], v[i200]] if v else ["--", "--"]
        out.append(label + " & " + " & ".join(cells) + r" \\")
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    with open(os.path.join(TAB, "tab_ablation.tex"), "w") as fh:
        fh.write(SOURCE + "\n".join(out) + "\n")


FURTHER = r"""\begin{{table*}}[t]
\centering
\caption{{Further experiments, splits 1--4 unless stated. Differences are system minus newcomer-only head with the 95\% $t$ interval on the four newcomer cluster means.}}
\label{{tab:further}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabular}}{{@{{}}p{{0.15\textwidth}}p{{0.27\textwidth}}p{{0.545\textwidth}}@{{}}}}
\toprule
Experiment & Design & Outcome \\
\midrule
Stability of inversion (Q1) & Orientation across the four reporting splits; tier-R members retrained on splits 1--2 with a second seed and on two 5{{,}}000-flow subsamples & \OrientChangePctR\% of the tier-R pairs change orientation across splits; a new seed alone reverses \RetrainFullSzeroVsFullSoneChanges{{}} of \RetrainFullSzeroVsFullSonePairs{{}} pair--split cases, yet every retrained variant leaves \RetrainInvEveryVariantMin{{}} to \RetrainInvEveryVariantMax{{}} of them inverted. \\
Fingerprints and single features (Q1) & Tier Rnf removes the TTL and window fields and retrains every member; univariate AUC of each feature on each capture & \RnfVanishPairSplit{{}} of the \RnfInvRPairSplit{{}} inverted pair--split cases of tier R recover in Rnf while \RnfNewInRnfPairSplit{{}} new ones appear, \RnfInvRnfPairSplit{{}} in all; \FeatOppositeR{{}} of the \FeatOppositeTotalR{{}} tier-R features and all \FeatOppositeH{{}} tier-H features are above one half on one capture and below it on another, \FeatStrongFlipR{{}} and \FeatStrongFlipH{{}} of them beyond 0.6 and 0.4. \\
Certification (Q2) & Rule of Section~\ref{{th:ident}} on every multi-member coalition of tiers R, Rnf and H & \CertCountAll{{}} of \CertCountAllTotal{{}} coalitions certified, all with two members; median relative tetrad size \TetradRelMedianTwo{{}} with two members and \TetradRelMedianThree{{}} with three against a threshold of 0.25; under a permutation null the two-member fit index has a median of \PhiNullMedianTwo{{}} against an observed mean of \PhiObsMeanTwo, so it carries no evidence. \\
Factorial decomposition (Q2) & Direction over the member detectors crossed with the source of the global sign; AUC in tiers R/Rnf/H & Synchronized direction: \FactAucSyncAnchorR/\FactAucSyncAnchorRnf/\FactAucSyncAnchorH{{}} with the unlabeled majority anchor, \FactAucSyncProbetenR/\FactAucSyncProbetenRnf/\FactAucSyncProbetenH{{}} with the sign of a 10-flow probe and \FactAucSyncOracleR/\FactAucSyncOracleRnf/\FactAucSyncOracleH{{}} with an oracle sign; equal weights with every detector oriented by an oracle reach \FactAucOrientedEqualOracleR/\FactAucOrientedEqualOracleRnf/\FactAucOrientedEqualOracleH. \\
Secondary family (Q3) & Every joint head against the newcomer-only head at every budget, two-sided, Holm over all cells & None of the \SecondaryCellsSpec{{}} cells is significant, the smallest adjusted $p$ being \SecondaryMinPholmSpec; without adjustment \SecondaryRawSigNegSpec{{}} cells favor the newcomer-only head and \SecondaryRawSigPosSpec{{}} a joint head. Choosing the published method after the fact would allow \PosthocMaxHiHtwenty{{}} (\PosthocMaxHiSystemHtwenty, tier H, 20 labels). \\
Synthetic coalitions & Four members with two learners, six regions, inversion per member or per member and region with probability $q$, shared nuisance factor $\gamma$, ten seeds per cell & Per-member inversion, $q=0.5$, $\gamma=0$: certified joint head {syn_mc} against {syn_mn} for the newcomer-only head at 20 labels; per-region inversion, $q=0.5$: {syn_rc} against {syn_rn}; the unlabeled estimate was certified in {cert_lo}\% to {cert_hi}\% of the runs of each cell. \\
Coverage of the interval & Simulated layout of one tier, four newcomers and four splits, Gaussian and heavy-tailed effects & Nominal 95\% interval covers \CoverageCrossedMin{{}} to \CoverageCrossedMax{{}} with crossed member effects and \CoverageNoMemberMin{{}} to \CoverageNoMemberMax{{}} with nested effects; treating the sixteen newcomer--split units as independent covers only \CoverageNaiveMin{{}} to \CoverageNaiveMax. \\
Sensitivity of the certified head & Eight settings varied one at a time around the tuned configuration, tiers R and H & AUC between {s20lo} and {s20hi} at 20 labels, {s50lo} and {s50hi} at 50, and {s200lo} and {s200hi} at 200, against {d20}, {d50} and {d200} for the tuned head. \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""


def parse_rows(name, ncols):
    out = []
    with open(os.path.join(TAB, name)) as fh:
        for line in fh:
            parts = [p.strip() for p in line.split("\\\\")[0].split("&")]
            if len(parts) == ncols:
                out.append(parts)
    return out


def write_further():
    syn = {(r[0], r[1], r[2]): r for r in parse_rows("tab_synthetic.tex", 16) if r[0] in ("member", "region")}
    # columns: inversion, q, gamma, cert, certified 0/20/50, newcomer-only 0/20/50, matched 0/20/50, tree 0/20/50
    certs = [int(r[3]) for r in syn.values()]
    sens = [r for r in parse_rows("tab_sensitivity.tex", 6) if re.match(r"^[\d.]+$", r[2])]
    default = [r for r in sens if r[0] == "Default"][0]
    col = lambda i: [float(r[i]) for r in sens]
    f = "{:.3f}".format
    text = FURTHER.format(
        syn_mc=syn[("member", "0.5", "0")][5], syn_mn=syn[("member", "0.5", "0")][8],
        syn_rc=syn[("region", "0.5", "0")][5], syn_rn=syn[("region", "0.5", "0")][8],
        cert_lo=min(certs), cert_hi=max(certs),
        s20lo=f(min(col(3))), s20hi=f(max(col(3))), s50lo=f(min(col(4))), s50hi=f(max(col(4))),
        s200lo=f(min(col(5))), s200hi=f(max(col(5))), d20=default[3], d50=default[4], d200=default[5])
    with open(os.path.join(TAB, "tab_further.tex"), "w") as fh:
        fh.write(SOURCE + text)


if __name__ == "__main__":
    write_allsystems()
    write_ablation()
    write_further()
    print("wrote paper/tables/tab_allsystems.tex, tab_ablation.tex and tab_further.tex")
