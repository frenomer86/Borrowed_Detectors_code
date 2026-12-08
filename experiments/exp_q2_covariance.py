"""Q2: what the unlabelled rank covariance contains, with the single certification rule.

For tiers R, Rnf and H, every split, every coalition with at least two members:
  - covariance decomposition of every scorer pair into the class part pi(1-pi) u_i u_j and the
    within-class remainder (labels of U used for analysis only), by pair category
  - synchronised direction against the oracle utilities (cosine, edge sign accuracy)
  - diagnostics with the single rule (diagnose(use_tetrad=True): phi defined and >= 0.5,
    frustration <= 0.1 when defined, relative tetrad size <= 0.25 when defined)
  - K2,2 fact: for two-member coalitions phi = s1^2/(s1^2+s2^2) of the 2x2 cross block, >= 1/2
  - permutation null of phi: rows of each member's block (its two learners together) permuted
    independently across members, which removes every cross-member covariance and keeps the
    within-member one; 100 permutations per coalition
Outputs (results/q2/): cov_configs.csv, cov_pairs.csv, cov_decomposition.csv, phi_null.csv,
cov_predictive.csv, k22_check.csv
usage: python3 experiments/exp_q2_covariance.py
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from context import Ctx, _data, _scores, configs  # noqa: E402
from core import SQ12, RankTransform, auc_fast, edges_from_groups, rank_cov  # noqa: E402
from diagnostics import diagnose, phi_raw  # noqa: E402
from exp_diag_real import direction_quality  # noqa: E402

OUT = os.path.join(ROOT, "results", "q2")
TIERS = ["R", "Rnf", "H"]
REPORT = [1, 2, 3, 4]
N_PERM = 100


def one(ctx):
    names = list(ctx.members)
    alln = names + [ctx.pooled]
    zu, ze = ctx.z("unl", alln), ctx.z("eval", names)
    yu, ye = ctx.y("unl"), ctx.y("eval")
    R = np.column_stack([RankTransform(zu[k])(zu[k]) for k in alln])
    Rm = R[:, :len(names)]
    Re = np.column_stack([SQ12 * (RankTransform(zu[k])(ze[k]) - 0.5) for k in names])
    pi = float(yu.mean())
    kap = pi * (1 - pi)
    uo_all = np.array([auc_fast(R[:, j], yu) - 0.5 for j in range(R.shape[1])])
    uo = uo_all[:len(names)]
    d = diagnose(Rm, names, ctx.groups, n_boot=200, seed=ctx.seed)
    E = edges_from_groups(names, ctx.groups)
    s, cos, sign_e, _ = direction_quality(d["u"], uo, E, len(ctx.S) == 2)
    key = dict(tier=ctx.tier, split=ctx.split, newcomer=ctx.T, coalition="+".join(ctx.S), k=len(ctx.S))
    C = rank_cov(Rm)
    # ---- K2,2 fact
    k22 = None
    if len(ctx.S) == 2:
        a = [i for i, n in enumerate(names) if n.startswith(ctx.S[0] + ":")]
        b = [i for i, n in enumerate(names) if n.startswith(ctx.S[1] + ":")]
        sv = np.linalg.svd(C[np.ix_(a, b)], compute_uv=False)
        k22 = dict(key, s1=sv[0], s2=sv[1], phi_svd=sv[0] ** 2 / (sv[0] ** 2 + sv[1] ** 2),
                   phi_raw=phi_raw(C, E), phi_diag=d["phi"])
    # ---- permutation null of phi (member blocks permuted independently)
    rng = np.random.default_rng(ctx.seed)
    blocks = {M: [i for i, n in enumerate(names) if n.startswith(M + ":")] for M in ctx.S}
    obs = phi_raw(C, E)
    null = []
    for _ in range(N_PERM):
        Rp = Rm.copy()
        for M, cols in blocks.items():
            Rp[:, cols] = Rm[rng.permutation(len(Rm))][:, cols]
        null.append(phi_raw(rank_cov(Rp), E))
    null = np.array([v for v in null if v is not None])
    nl = dict(key, phi_obs=obs, null_median=float(np.median(null)), null_q95=float(np.quantile(null, 0.95)),
              null_min=float(null.min()), null_share_ge_0_5=float((null >= 0.5).mean()),
              p_perm=float((1 + np.sum(null >= obs)) / (1 + len(null))) if obs is not None else np.nan)
    row = dict(key, pi_U=pi, n_U=len(yu), cos=cos, sign_acc_edges=sign_e,
               auc_sync_oracle_sign=auc_fast(Re @ (s * d["u"]), ye), auc_native=auc_fast(Re.sum(1), ye),
               auc_oracle_dir=auc_fast(Re @ uo, ye), certified=d["status"] == "certified",
               p_perm=nl["p_perm"],
               **{q: d[q] for q in ("phi", "frustration", "tetrad_rel", "tetrad_p", "status", "n_triangles", "n_tetrads")})
    # ---- covariance decomposition, all pairs including the pooled scorer
    Rc = R - R.mean(0)
    Ca = Rc.T @ Rc / len(R)
    prs = []
    for i, j in itertools.combinations(range(len(alln)), 2):
        a_, b_ = alln[i], alln[j]
        cat = "pooled-member" if ("pool:" in a_ or "pool:" in b_) else \
            ("within-member" if a_.split(":")[0] == b_.split(":")[0] else "cross-member")
        cls = kap * uo_all[i] * uo_all[j]
        prs.append(dict(key, cat=cat, a=a_, b=b_, C=Ca[i, j], cls=cls, rem=Ca[i, j] - cls,
                        sign_agree=bool(np.sign(Ca[i, j]) == np.sign(cls))))
    return row, prs, nl, k22


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, prs, nulls, k22s = [], [], [], []
    for tier in TIERS:
        for split in range(5):
            if not os.path.exists(os.path.join(ROOT, "cache", tier, f"split{split}", "scores.npz")):
                continue
            for T, S in configs(tier):
                if len(S) < 2:
                    continue
                r, p, n, k = one(Ctx(tier, split, T, S))
                rows.append(r)
                prs += p
                nulls.append(n)
                if k:
                    k22s.append(k)
            _scores.cache_clear()
            _data.cache_clear()
            print(tier, split, flush=True)
    df, pr, nl, kk = pd.DataFrame(rows), pd.DataFrame(prs), pd.DataFrame(nulls), pd.DataFrame(k22s)
    df.to_csv(os.path.join(OUT, "cov_configs.csv"), index=False)
    pr.to_csv(os.path.join(OUT, "cov_pairs.csv"), index=False)
    nl.to_csv(os.path.join(OUT, "phi_null.csv"), index=False)
    kk.to_csv(os.path.join(OUT, "k22_check.csv"), index=False)
    d = df[df.split.isin(REPORT)]
    p = pr[pr.split.isin(REPORT)]
    g = p.groupby(["tier", "cat"])
    dec = pd.DataFrame({"n_pairs": g.size(),
                        "within_class_share": g.apply(lambda x: np.sum(np.abs(x.rem)) / np.sum(np.abs(x.rem) + np.abs(x.cls))),
                        "sign_agree": g.sign_agree.mean()}).reset_index()
    # split range of the within-class share (per split values)
    per = p.groupby(["tier", "cat", "split"]).apply(lambda x: np.sum(np.abs(x.rem)) / np.sum(np.abs(x.rem) + np.abs(x.cls)))
    dec = dec.merge(per.groupby(["tier", "cat"]).agg(["min", "max"]).rename(columns={"min": "share_split_min", "max": "share_split_max"}).reset_index())
    dec.to_csv(os.path.join(OUT, "cov_decomposition.csv"), index=False)
    pt = []
    for (tier, k), x in list(d.groupby(["tier", "k"])) + [(("all", "all"), d)]:
        good = (x.cos >= 0.9).astype(int)
        m = x.phi.notna()
        pt.append(dict(tier=tier, k=k, n=len(x), mean_cos=x.cos.mean(), share_cos_ge_0_9=good.mean(),
                       sign_acc_edges=x.sign_acc_edges.mean(), certified=x.certified.mean(),
                       cos_certified=x.loc[x.certified, "cos"].mean(), cos_not=x.loc[~x.certified, "cos"].mean(),
                       auc_sync_certified=x.loc[x.certified, "auc_sync_oracle_sign"].mean(),
                       auc_sync_not=x.loc[~x.certified, "auc_sync_oracle_sign"].mean(),
                       spearman_phi_cos=spearmanr(x.phi[m], x.cos[m])[0] if m.sum() > 3 else np.nan,
                       auc_phi_cos90=auc_fast(x.phi[m].to_numpy(), good[m].to_numpy()) if m.sum() > 3 and good[m].nunique() == 2 else np.nan,
                       phi_lt_0_5=int((x.phi < 0.5).sum()), perm_p_lt_0_05=float((x.p_perm < 0.05).mean())))
    pt = pd.DataFrame(pt)
    pt.to_csv(os.path.join(OUT, "cov_predictive.csv"), index=False)
    pd.set_option("display.width", 250)
    print(dec.round(3).to_string())
    print(pt.round(3).to_string())
    k = kk[kk.split.isin(REPORT)]
    print("K22: n", len(k), "min phi_svd", k.phi_svd.min().round(4), "max |phi_raw - phi_svd|",
          np.nanmax(np.abs(k.phi_raw - k.phi_svd)), "phi_raw < 0.5:", int((k.phi_raw < 0.5).sum()))
    n = nl[nl.split.isin(REPORT)]
    print(n.groupby(["tier", "k"])[["phi_obs", "null_median", "null_q95", "null_min", "null_share_ge_0_5", "p_perm"]].mean().round(3))


if __name__ == "__main__":
    main()
