"""VANE: verified alignment of newcomer ensembles.

run_vane(ctx, budgets, **opts) -> {b: (p_eval, info)}

Ablation switches (defaults give the method of the paper):
  sync      use the unlabelled dependence-graph synchronisation (False: coalition prior only)
  prior     use the coalition prior nu (False: uniform weights over member scorers)
  gate      certify with phi >= phi0 and frustration <= fr_max (False: blend with phi whenever defined)
  pooled    include the pooled scorer in the head and prior
  local     include the cross-fitted local channel
  sign      resolve the global sign with the probe Mann-Whitney test (False: keep the unlabelled anchor)
  transform 'rank' (default) or 'z' (z-scored logits, an earlier design choice)
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from core import (SQ12, RankTransform, auc_fast, edges_from_groups, gmm_threshold, logistic_map,
                  nonneg_logistic, prep_features, rank_cov, synchronize)

DEFAULTS = dict(sync=True, prior=True, gate=True, pooled=True, local=True, sign=False, transform="rank",
                lam_int=0.01, lam_scale=0.5, lam_dir=20.0, lam_loc=1.0, phi0=0.5, fr_max=0.1, sign_alpha=0.1, extra_mask=(),
                head="gated", kappa_cert=1.0, kappa_unc=0.0, kappa_anchor=0.5, full_head_from=0, top=8, sp_mag="eq", free_slope=False, kappa_flip=1.0, lin=True, lam_x=5.0,
                n_boot=100, tetrad_rel=0.25, coalition=True, nonneg_scorers=False)


_DIAG_CACHE = {}
_IF_CACHE = {}


def _role_digest(ctx, role):
    import hashlib
    X = np.ascontiguousarray(ctx.X(role))
    return hashlib.sha1(X.view(np.uint8).ravel()).hexdigest()[:16] + f":{X.shape}"


def newcomer_zero_label(ctx, max_samples=256):
    """Zero-label output that uses only the newcomer's own traffic: an Isolation Forest fitted on U,
    with the 'anomalous = attack' convention (Corollary th:cor-anomaly says nothing better is
    identifiable without labels).  Cached by the content of the unlabelled and evaluation roles, so that
    views which subsample these roles (e.g. prevalence views with different seeds but equal sizes) never
    share an entry."""
    from sklearn.ensemble import IsolationForest
    key = (ctx.tier, ctx.seed, _role_digest(ctx, "unl"), _role_digest(ctx, "eval"), max_samples)
    if key not in _IF_CACHE:
        Xu = prep_features(ctx.X("unl"), ctx.X("unl"), ctx.tier)
        Xe = prep_features(ctx.X("eval"), ctx.X("unl"), ctx.tier)
        m = IsolationForest(n_estimators=200, max_samples=min(max_samples, len(Xu)), random_state=ctx.seed).fit(Xu)
        su, se = -m.score_samples(Xu), -m.score_samples(Xe)
        _IF_CACHE[key] = expit((se - np.median(su)) / (np.std(su) + 1e-12))
    return _IF_CACHE[key]


def _transform(ref, x, kind):
    if kind == "rank":
        return SQ12 * (RankTransform(ref)(x) - 0.5)
    mu, sd = float(np.mean(ref)), float(np.std(ref) + 1e-12)
    return (np.asarray(x, dtype=np.float64) - mu) / sd


def coalition_prior(ctx, names, kind="rank"):
    """Non-negative logistic stack on the members' hold-out outputs, each member's hold-out
    transformed with its own reference distribution so that the weights act on rank units."""
    Z, y, g, _ = ctx.hold(names)
    F = np.zeros_like(Z)
    w = np.zeros(len(y))
    for M in np.unique(g):
        m = g == M
        for j in range(Z.shape[1]):
            F[m, j] = _transform(Z[m, j], Z[m, j], kind)
        w[m] = 1.0 / m.sum()
    beta = nonneg_logistic(F, y, lam=1e-3, w=w)
    return beta[1:]


def run_vane(ctx, budgets, return_info=False, **opts):
    o = dict(DEFAULTS)
    o.update(opts)
    members = list(ctx.members)
    names = members + ([ctx.pooled] if o["pooled"] else [])
    K = len(names)
    zu = ctx.z("unl", names)
    zp = ctx.z("probe", names)
    ze = ctx.z("eval", names)
    Ru = np.column_stack([_transform(zu[k], zu[k], o["transform"]) for k in names])
    Rp = np.column_stack([_transform(zu[k], zp[k], o["transform"]) for k in names])
    Re = np.column_stack([_transform(zu[k], ze[k], o["transform"]) for k in names])

    # ---- coalition prior
    if o["prior"]:
        nu = coalition_prior(ctx, names, o["transform"])
        if not np.any(nu > 0):
            nu = np.array([1.0 if k in members else 0.0 for k in names])
    else:
        nu = np.array([1.0 if k in members else 0.0 for k in names])
    nu_bar = nu / np.linalg.norm(nu)

    # ---- unlabelled synchronisation over member scorers (pooled has no edges)
    im = [names.index(k) for k in members]
    C = rank_cov(Ru[:, im] / SQ12 + 0.5) if o["transform"] == "rank" else np.cov(Ru[:, im], rowvar=False, bias=True)
    E = edges_from_groups(members, ctx.groups, extra_mask=o["extra_mask"])
    sync = synchronize(C, E)
    # diagnostics (src/diagnostics.py): fit index on cyclic edge sets with signal, frustration, and the
    # relative tetrad size (the tetrad p-value rejects almost always at |U| in the thousands)
    from diagnostics import diagnose
    dkey = (ctx.key, o["transform"], o["n_boot"], o["phi0"], o["fr_max"], o["tetrad_rel"], tuple(o["extra_mask"]))
    dg = _DIAG_CACHE.get(dkey)
    if dg is None:
        dg = _DIAG_CACHE.setdefault(dkey, diagnose(Ru[:, im] / SQ12 + 0.5 if o["transform"] == "rank" else Ru[:, im], members, ctx.groups,
                  n_boot=o["n_boot"], seed=ctx.seed, phi0=o["phi0"], fr_max=o["fr_max"],
                  extra_mask=o["extra_mask"], use_tetrad=True, rel_tol=o["tetrad_rel"]))
    u = np.zeros(K)
    u[im] = sync.u
    # anchor each component on the coalition prior (majority over prior weight); Proposition th:marginal
    for c in set(sync.comp.tolist()) - {-1}:
        idx = [im[i] for i in range(len(im)) if sync.comp[i] == c]
        a = float(u[idx] @ nu_bar[idx])
        if a < 0 or (a == 0 and u[idx].sum() < 0):
            u[idx] = -u[idx]
    phi, fr = dg["phi"], dg["frustration"]
    certified = dg["status"] == "certified"
    if not o["sync"] or np.linalg.norm(u) == 0:
        phi_eff = 0.0
    elif o["gate"]:
        phi_eff = phi if certified else 0.0
    else:
        phi_eff = phi if phi is not None else 0.0
    v0 = phi_eff * (u / (np.linalg.norm(u) + 1e-15)) + (1 - phi_eff) * nu_bar
    v0 = v0 / (np.linalg.norm(v0) + 1e-15)

    fu, fp, fe = Ru @ v0, Rp @ v0, Re @ v0
    sd = float(np.std(fu)) + 1e-12
    fu, fp, fe = fu / sd, fp / sd, fe / sd
    thr = gmm_threshold(fu, seed=ctx.seed)
    from sklearn.mixture import GaussianMixture
    try:
        gm = GaussianMixture(2, random_state=ctx.seed).fit(fu[:20000].reshape(-1, 1))
        hi = int(np.argmax(gm.means_.ravel()))
        p0 = gm.predict_proba(fe.reshape(-1, 1))[:, hi]
    except Exception:
        p0 = expit(fe - thr)

    info = dict(phi=phi, frustration=fr, certified=bool(certified), phi_eff=float(phi_eff), status=dg["status"],
                tetrad_rel=dg["tetrad_rel"],
                bipartite=[bool(v) for v in sync.bipartite.values()], n_tri=sync.n_triangles,
                u=u.tolist(), nu=nu_bar.tolist(), v0=v0.tolist(), names=names)
    out = {}
    yp_all = ctx.y("probe")
    if o["lin"]:
        Xu_ = ctx.X("unl")
        Xp_lin, Xe_lin = prep_features(ctx.X("probe"), Xu_, ctx.tier), prep_features(ctx.X("eval"), Xu_, ctx.tier)
    else:
        Xp_lin = Xe_lin = None
    for b_req in budgets:
        b = min(b_req, len(yp_all))
        if b == 0 or yp_all[:b].min() == yp_all[:b].max():
            # without both classes in the probe the head is not fitted; a newcomer-only system must
            # then fall back on the newcomer's own traffic, never on the coalition's output
            p_fb = newcomer_zero_label(ctx) if not o["coalition"] else p0
            out[b_req] = (p_fb, dict(info, sign=1, case="zero" if b == 0 else "one-class"))
            continue
        yp = yp_all[:b]
        loc = ctx.local(b) if o["local"] else None
        if o["head"] == "signpost":
            from signpost import log_prior, patterns, signpost_predict
            a = np.abs(v0) if o["sp_mag"] == "v0" else np.ones(K)
            a = np.maximum(a, 0.5 * a.mean())
            a = a / np.linalg.norm(a)
            H = patterns(K, base=v0)
            trusted = certified if o["gate"] else (phi is not None)
            kappa = (o["kappa_cert"] if trusted else o["kappa_unc"]) if o["sync"] else 0.0
            lp = log_prior(H, C, E, im, v0, kappa, v0 * 1.0, o["kappa_anchor"], o["kappa_flip"])
            fd = o["lam_dir"] if b >= o["full_head_from"] else None
            pred, post = signpost_predict(Rp[:b], yp, Re, a, lp, H,
                                          loc_p=None if loc is None else loc[0],
                                          loc_e=None if loc is None else loc[1],
                                          lam_int=o["lam_int"], lam_scale=o["lam_scale"], lam_loc=o["lam_loc"],
                                          top=o["top"], full_head=fd,
                                          Xp=None if Xp_lin is None else Xp_lin[:b], Xe=Xe_lin, lam_x=o["lam_x"])
            pmap = H[int(np.argmax(post))]
            out[b_req] = (pred, dict(info, sign=float(np.sign(pmap @ (np.sign(v0) + 1e-12))), case="signpost",
                                 local=loc is not None, flips=int(np.sum(pmap != np.sign(v0 + 1e-15)))))
            continue
        s = 1.0
        if o["sign"]:
            # keep the unlabelled anchor unless the probe rejects it: one-sided Mann-Whitney test of
            # H0: AUC(f0) >= 1/2 at level sign_alpha (sign_alpha = 0.5 gives the plain sign rule)
            if o["sign_alpha"] >= 0.5:
                s = 1.0 if auc_fast(fp[:b], yp) >= 0.5 else -1.0
            else:
                from scipy.stats import mannwhitneyu
                pv = mannwhitneyu(fp[:b][yp == 1], fp[:b][yp == 0], alternative="less").pvalue
                s = -1.0 if pv < o["sign_alpha"] else 1.0
        cols_p = [np.ones(b), s * fp[:b]] + [Rp[:b, j] for j in range(K)]
        cols_e = [np.ones(len(fe)), s * fe] + [Re[:, j] for j in range(K)]
        if loc is not None:
            cols_p.append(loc[0])
            cols_e.append(loc[1])
        dx = 0
        if Xp_lin is not None:
            cols_p.append(Xp_lin[:b])
            cols_e.append(Xe_lin)
            dx = Xp_lin.shape[1]
        if not o["coalition"]:  # newcomer-only head: intercept, tree channel and linear channel
            keep = [0] + list(range(2 + K, len(cols_p)))
            cols_p = [cols_p[i] for i in keep]
            cols_e = [cols_e[i] for i in keep]
            Fp, Fe = np.column_stack(cols_p), np.column_stack(cols_e)
            m = np.zeros(Fp.shape[1])
            m[0] = np.log((yp.mean() + 1e-3) / (1 - yp.mean() + 1e-3))
            lam = np.array([o["lam_int"]] + ([o["lam_loc"]] if loc is not None else []) + [o["lam_x"]] * dx)
            bnd = [(None, None)] + ([(0.0, None)] if loc is not None else []) + [(None, None)] * dx
            beta, _ = logistic_map(Fp, yp, m, lam, bounds=bnd)
            out[b_req] = (expit(Fe @ beta), dict(info, sign=s, case="newcomer-only", local=loc is not None))
            continue
        Fp, Fe = np.column_stack(cols_p), np.column_stack(cols_e)
        m = np.zeros(Fp.shape[1])
        m[0], m[1] = -thr, 1.0
        lam = np.array([o["lam_int"], o["lam_scale"]] + [o["lam_dir"]] * K + ([o["lam_loc"]] if loc is not None else []) + [o["lam_x"]] * dx)
        # the fused coalition score is oriented by the sign step and the local model is trained on the
        # newcomer's own labels, so both slopes are constrained to be non-negative; only the individual
        # coalition scorers keep free signs
        sc_b = (0.0, None) if o["nonneg_scorers"] else (None, None)
        bounds = ([(None, None), ((None, None) if o["free_slope"] else (0.0, None))] + [sc_b] * K
                  + ([(0.0, None)] if loc is not None else []) + [(None, None)] * dx)
        beta, _ = logistic_map(Fp, yp, m, lam, bounds=bounds)
        out[b_req] = (expit(Fe @ beta), dict(info, sign=s, case="head", local=loc is not None))
    return out
