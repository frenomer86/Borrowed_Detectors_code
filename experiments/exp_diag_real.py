"""(a) Diagnostics against direction quality on real coalitions, and the decomposition of the
off-diagonal rank covariance into the class part pi(1-pi) u_i u_j and the within-class remainder.

usage: python3 experiments/exp_diag_real.py      -> results/diagnostics/real_configs.csv,
                                                    real_pairs.csv, real_predictive.csv
Oracle quantities use the labels of the unlabelled sample (analysis only).
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from context import Ctx, configs  # noqa: E402
from core import SQ12, RankTransform, auc_fast, edges_from_groups  # noqa: E402
from diagnostics import diagnose  # noqa: E402

OUT = os.path.join(ROOT, "results", "diagnostics")


def direction_quality(uh, uo, E, bip):
    """Cosine after optimal global sign, relative-sign accuracy (edges, all pairs), magnitude error."""
    s = 1.0 if uh @ uo >= 0 else -1.0
    uh = s * uh
    cos = float(uh @ uo / (np.linalg.norm(uh) * np.linalg.norm(uo) + 1e-15))
    se = np.mean([np.sign(uh[i] * uh[j]) == np.sign(uo[i] * uo[j]) for i, j in E]) if E else np.nan
    pairs = list(itertools.combinations(range(len(uo)), 2))
    sa = np.mean([np.sign(uh[i] * uh[j]) == np.sign(uo[i] * uo[j]) for i, j in pairs])
    return s, cos, float(se), float(sa)


def analyse_config(ctx, n_boot=200):
    names = list(ctx.members)
    allnames = names + [ctx.pooled]
    zu = ctx.z("unl", allnames)
    ze = ctx.z("eval", names)
    yu, ye = ctx.y("unl"), ctx.y("eval")
    R = np.column_stack([RankTransform(zu[k])(zu[k]) for k in allnames])   # r in [0,1]
    Rm = R[:, :len(names)]
    Re = np.column_stack([SQ12 * (RankTransform(zu[k])(ze[k]) - 0.5) for k in names])
    pi = float(yu.mean())
    kap = pi * (1 - pi)
    uo_all = np.array([auc_fast(R[:, j], yu) - 0.5 for j in range(R.shape[1])])
    uo = uo_all[:len(names)]
    d = diagnose(Rm, names, ctx.groups, n_boot=n_boot, seed=ctx.seed)
    E = edges_from_groups(names, ctx.groups)
    uh = d["u"]
    bip = len(ctx.S) == 2
    s, cos, sign_edges, sign_all = direction_quality(uh, uo, E, bip)
    mag_err = float(np.linalg.norm(s * uh / np.sqrt(kap) - uo) / (np.linalg.norm(uo) + 1e-15))
    row = dict(tier=ctx.tier, split=ctx.split, T=ctx.T, S="+".join(ctx.S), k=len(ctx.S), pi_U=pi, n_U=len(yu),
               cos=cos, sign_acc_edges=sign_edges, sign_acc_all=sign_all, mag_err=mag_err,
               bipartite=bip, auc_sync_oracle_sign=auc_fast(Re @ (s * uh), ye),
               auc_oracle_dir=auc_fast(Re @ uo, ye), auc_native=auc_fast(Re.sum(1), ye),
               anchor_majority_correct=bool(np.sign(np.sum(uh)) == s),
               **{k: d[k] for k in ("phi", "frustration", "tetrad_W", "tetrad_df", "tetrad_p", "tetrad_rel",
                                     "n_triangles", "n_tetrads", "n_edges", "signal_z", "status")})
    # ---- covariance decomposition over every pair of scorers (members and pooled)
    Rc = R - R.mean(0)
    C = Rc.T @ Rc / len(R)
    prs = []
    for i, j in itertools.combinations(range(len(allnames)), 2):
        a, b = allnames[i], allnames[j]
        if "pool:" in a or "pool:" in b:
            cat = "pooled-member"
        elif a.split(":")[0] == b.split(":")[0]:
            cat = "within-member"
        else:
            cat = "cross-member"
        cls = kap * uo_all[i] * uo_all[j]
        rem = C[i, j] - cls
        # within-class correlation implied by the remainder
        wv = [pi * np.var(R[yu == 1, t]) + (1 - pi) * np.var(R[yu == 0, t]) for t in (i, j)]
        prs.append(dict(tier=ctx.tier, split=ctx.split, T=ctx.T, S="+".join(ctx.S), k=len(ctx.S), cat=cat,
                        a=a, b=b, C=C[i, j], cls=cls, rem=rem, wcorr=rem / np.sqrt(wv[0] * wv[1] + 1e-15),
                        sign_agree=bool(np.sign(C[i, j]) == np.sign(cls))))
    return row, prs


def auc_detect(score, target):
    target = np.asarray(target, dtype=int)
    if target.min() == target.max():
        return np.nan
    return auc_fast(np.asarray(score, dtype=float), target)


def predictive_table(df):
    rows = []
    strata = [("all", df), ("2 members", df[df.k == 2]), ("3 members", df[df.k == 3]),
              ("pi_U < 0.1", df[df.pi_U < 0.1]), ("pi_U >= 0.1", df[df.pi_U >= 0.1]),
              ("tier R", df[df.tier == "R"]), ("tier H", df[df.tier == "H"])]
    for name, d in strata:
        good = (d.cos >= 0.9).astype(int)
        r = dict(stratum=name, n=len(d), mean_cos=d.cos.mean(), share_cos_ge_0_9=good.mean(),
                 share_certified=(d.status == "certified").mean())
        for dg, sgn in (("phi", 1), ("frustration", -1), ("tetrad_rel", -1)):
            m = d[dg].notna()
            r[f"spearman_{dg}"] = spearmanr(sgn * d.loc[m, dg], d.loc[m, "cos"])[0] if m.sum() > 3 else np.nan
            r[f"auc_{dg}"] = auc_detect(sgn * d.loc[m, dg], good[m]) if m.sum() > 3 else np.nan
            r[f"n_{dg}"] = int(m.sum())
        cert = d.status == "certified"
        r["mean_cos_certified"] = d.loc[cert, "cos"].mean()
        r["mean_cos_not_certified"] = d.loc[~cert, "cos"].mean()
        r["sign_acc_edges"] = d.sign_acc_edges.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, prs = [], []
    for tier in ("R", "H"):
        for split in range(5):
            if not os.path.exists(os.path.join(ROOT, "cache", tier, f"split{split}", "scores.npz")):
                print("missing", tier, split)
                continue
            for T, S in configs(tier):
                if len(S) < 2:
                    continue
                r, p = analyse_config(Ctx(tier, split, T, S))
                rows.append(r)
                prs.extend(p)
            print(tier, split, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "real_configs.csv"), index=False)
    pr = pd.DataFrame(prs)
    pr.to_csv(os.path.join(OUT, "real_pairs.csv"), index=False)
    pt = predictive_table(df)
    pt.to_csv(os.path.join(OUT, "real_predictive.csv"), index=False)
    # covariance decomposition summary
    g = pr.groupby(["tier", "cat"])
    dec = pd.DataFrame({
        "n_pairs": g.size(),
        "rem_share": g.apply(lambda d: np.sum(np.abs(d.rem)) / np.sum(np.abs(d.rem) + np.abs(d.cls))),
        "median_abs_wcorr": g.wcorr.apply(lambda x: np.median(np.abs(x))),
        "mean_wcorr": g.wcorr.mean(),
        "sign_agree": g.sign_agree.mean(),
    }).reset_index()
    dec.to_csv(os.path.join(OUT, "real_decomposition.csv"), index=False)
    pd.set_option("display.width", 220)
    print(pt.round(3).to_string())
    print(dec.round(3).to_string())
    print(df.groupby(["tier", "k"])[["cos", "sign_acc_edges", "mag_err", "phi", "frustration", "tetrad_rel"]].mean().round(3))
    print(df.groupby(["tier", "status"]).size())


if __name__ == "__main__":
    main()
