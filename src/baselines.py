"""Competing systems that need no deep network (group 'base' of experiments/run_grid.py).

Every system is fn(ctx, budgets) -> {b: probabilities on ctx.X('eval')}.  Probes are prefixes of the
newcomer's probe pool.  Score-only systems produce a zero-label score and, for b > 0 with both
classes in the probe, receive unconstrained Platt scaling on that probe (the slope may be negative,
so every such system is granted the global sign a probe can supply).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from core import (SQ12, RankTransform, auc_fast, gmm_threshold, logistic_map, platt)
from scorers import gbt_model, slog

EPS = 1e-6


# --------------------------------------------------------------------------- helpers
def _ranks(ctx, names):
    zu, zp, ze = ctx.z("unl", names), ctx.z("probe", names), ctx.z("eval", names)
    f = lambda z: np.column_stack([SQ12 * (RankTransform(zu[k])(z[k]) - 0.5) for k in names])
    return f(zu), f(zp), f(ze)


def gmm_posterior(fu, fe, seed):
    """Posterior of the high-score component of a two-component Gaussian mixture fitted on U."""
    from sklearn.mixture import GaussianMixture
    fu = np.asarray(fu, dtype=np.float64)
    try:
        sub = fu if len(fu) <= 20000 else fu[np.random.default_rng(seed).choice(len(fu), 20000, replace=False)]
        g = GaussianMixture(2, random_state=seed).fit(sub.reshape(-1, 1))
        hi = int(np.argmax(g.means_.ravel()))
        return g.predict_proba(np.asarray(fe, dtype=np.float64).reshape(-1, 1))[:, hi]
    except Exception:
        return expit(np.asarray(fe) - np.median(fu))


def score_system(ctx, budgets, fu, fp, fe, p0=None):
    """Zero-label output (mixture posterior unless p0 is given) and Platt scaling on the probe."""
    p0 = gmm_posterior(fu, fe, ctx.seed) if p0 is None else p0
    yp_all = ctx.y("probe")
    out = {}
    for b in budgets:
        if b == 0:
            out[b] = p0
            continue
        p = platt(fp[:b], yp_all[:b], fe)
        out[b] = p0 if p is None else p
    return out


def _both(y):
    return len(y) > 0 and y.min() != y.max()


def _tf(ctx):
    """Signed log for NetFlow counts (every tier-R variant), identity otherwise."""
    return (lambda A: slog(A)) if str(ctx.tier).startswith("R") else (lambda A: np.asarray(A, dtype=np.float64))


def _impute(A, ref):
    """NaN -> column median of the reference array (only the clinical tables carry NaN)."""
    A = np.asarray(A, dtype=np.float64)
    if not np.isnan(A).any():
        return A
    med = np.nan_to_num(np.nanmedian(np.asarray(ref, dtype=np.float64), axis=0))
    return np.where(np.isnan(A), med, A)


def _prep_features(ctx, X, ref):
    """Linear-channel features shared with the joint heads (core.prep_features): signed log for NetFlow
    counts, NaN -> reference median, standardisation with the reference sample, clipping at +/-10."""
    from core import prep_features
    return prep_features(X, ref, ctx.tier)


def _member_train(ctx, cap=None, seed=0):
    Xs, ys, gs = [], [], []
    rng = np.random.default_rng(seed)
    for i, M in enumerate(ctx.S):
        d = ctx.data(M)
        X, y = d["X_train"], d["y_train"]
        if cap is not None and len(y) > cap:
            idx = rng.choice(len(y), cap, replace=False)
            X, y = X[idx], y[idx]
        Xs.append(X)
        ys.append(y)
        gs.append(np.full(len(y), i))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


def _balanced(y):
    y = np.asarray(y)
    n1, n0 = y.sum(), len(y) - y.sum()
    return np.where(y == 1, 0.5 / max(n1, 1), 0.5 / max(n0, 1)) * len(y)


def _rank_one_completion(Q, iters=200, tol=1e-10):
    """Iterative diagonal completion of a rank-one matrix from its off-diagonal entries
    (Algorithm 1 of Ahsen et al. 2019; the same device is used by Parisi et al. 2014)."""
    K = Q.shape[0]
    if K == 1:
        return np.ones(1), 0.0
    A = Q.copy().astype(np.float64)
    np.fill_diagonal(A, 0.0)
    lam_old = 0.0
    v = np.ones(K) / np.sqrt(K)
    for _ in range(iters):
        w, V = np.linalg.eigh(A)
        lam, v = w[-1], V[:, -1]
        np.fill_diagonal(A, lam * v ** 2)
        if abs(lam - lam_old) < tol * max(1.0, abs(lam)):
            break
        lam_old = lam
    return v, float(lam)


def _majority_sign(v):
    """Sign convention of SML and SUMMA: most classifiers are assumed better than chance."""
    npos, nneg = int((v > 0).sum()), int((v < 0).sum())
    if npos > nneg or (npos == nneg and v.sum() >= 0):
        return v
    return -v


# --------------------------------------------------------------------------- score-only systems
def native_fusion(ctx, budgets):
    Ru, Rp, Re = _ranks(ctx, ctx.members)
    return score_system(ctx, budgets, Ru.mean(1), Rp.mean(1), Re.mean(1))


def pooled(ctx, budgets):
    n = ctx.pooled
    zu, zp, ze = ctx.z("unl", [n])[n], ctx.z("probe", [n])[n], ctx.z("eval", [n])[n]
    return score_system(ctx, budgets, zu, zp, ze, p0=expit(ze))


def saerens_em(p_unl, p_apply, prior_src=0.5, iters=200, tol=1e-8):
    """EM re-estimation of the target prior (Saerens et al., 2002) and the adjusted posteriors."""
    p_unl = np.clip(p_unl, EPS, 1 - EPS)
    pt = prior_src
    for _ in range(iters):
        a = pt / prior_src * p_unl
        bb = (1 - pt) / (1 - prior_src) * (1 - p_unl)
        new = float(np.mean(a / (a + bb)))
        if abs(new - pt) < tol:
            pt = new
            break
        pt = new
    pa = np.clip(p_apply, EPS, 1 - EPS)
    a = pt / prior_src * pa
    bb = (1 - pt) / (1 - prior_src) * (1 - pa)
    return a / (a + bb), pt


def pooled_label_shift(ctx, budgets):
    """The pooled scorer was trained with class-balanced weights, so its source prior is 1/2."""
    n = ctx.pooled
    zu, zp, ze = ctx.z("unl", [n])[n], ctx.z("probe", [n])[n], ctx.z("eval", [n])[n]
    _, pt = saerens_em(expit(zu), expit(zu))
    pt = float(np.clip(pt, EPS, 1 - EPS))
    # the prior correction is a constant shift of the log-odds, applied in logit space to avoid saturation
    shift = np.log(pt / (1 - pt))
    return score_system(ctx, budgets, zu + shift, zp + shift, ze + shift, p0=expit(ze + shift))


def _fit_gbt_logits(ctx, Xs, ys, w, X_apply):
    mdl = gbt_model(ctx.seed, n_estimators=150).fit(Xs, ys, sample_weight=w)
    return {k: mdl.predict(v, raw_score=True) for k, v in X_apply.items()}


def importance_weighting(ctx, budgets):
    from sklearn.linear_model import LogisticRegression
    Xs, ys, _ = _member_train(ctx, cap=10000, seed=ctx.seed)
    Xu = ctx.X("unl")
    ref = np.concatenate([Xs, Xu])
    Fs, Fu = _prep_features(ctx, Xs, ref), _prep_features(ctx, Xu, ref)
    Fs, Fu = np.nan_to_num(Fs), np.nan_to_num(Fu)
    dom = LogisticRegression(C=1.0, max_iter=500).fit(np.concatenate([Fs, Fu]),
                                                      np.r_[np.zeros(len(Fs)), np.ones(len(Fu))])
    p = np.clip(dom.predict_proba(Fs)[:, 1], 1e-4, 1 - 1e-4)
    w = p / (1 - p) * len(Fs) / len(Fu)
    w = np.clip(w / w.mean(), 0.01, 100.0)
    w = w * _balanced(ys)
    out = _fit_gbt_logits(ctx, Xs, ys, w, {"unl": Xu, "probe": ctx.X("probe"), "eval": ctx.X("eval")})
    return score_system(ctx, budgets, out["unl"], out["probe"], out["eval"], p0=expit(out["eval"]))


def _sqrtm_psd(C, inv=False):
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-8, None)
    d = 1.0 / np.sqrt(w) if inv else np.sqrt(w)
    return (V * d) @ V.T


def coral(ctx, budgets):
    """CORAL (Sun et al., 2016): z-score each domain, whiten source, recolour with target covariance."""
    Xs, ys, _ = _member_train(ctx, cap=10000, seed=ctx.seed)
    f0 = _tf(ctx)
    Xu = ctx.X("unl")
    f = lambda A: _impute(f0(A), f0(Xu))  # noqa: E731
    S, U = f(Xs), f(Xu)
    zs = lambda A, R: (A - R.mean(0)) / (R.std(0) + 1e-9)
    Ss, Uu = zs(S, S), zs(U, U)
    Cs = np.cov(Ss, rowvar=False) + np.eye(S.shape[1])
    Ct = np.cov(Uu, rowvar=False) + np.eye(S.shape[1])
    Sa = Ss @ _sqrtm_psd(Cs, inv=True) @ _sqrtm_psd(Ct)
    tgt = {r: zs(f(ctx.X(r)), U) for r in ("unl", "probe", "eval")}
    out = _fit_gbt_logits(ctx, Sa, ys, _balanced(ys), tgt)
    return score_system(ctx, budgets, out["unl"], out["probe"], out["eval"], p0=expit(out["eval"]))


def sml_direction(ctx, names=None):
    names = names or ctx.members
    zu = ctx.z("unl", names)
    B = np.column_stack([np.where(zu[k] > 0, 1.0, -1.0) for k in names])
    Q = np.cov(B, rowvar=False, bias=True)
    v, _ = _rank_one_completion(Q)
    return _majority_sign(v)


def summa_direction(ctx, names=None):
    names = names or ctx.members
    zu = ctx.z("unl", names)
    R = np.column_stack([RankTransform(zu[k])(zu[k]) for k in names])
    Q = np.cov(R, rowvar=False, bias=True)
    v, _ = _rank_one_completion(Q)
    return _majority_sign(v)


def sml(ctx, budgets):
    """Spectral meta-learner (Parisi et al., 2014): eigenvector of the off-diagonal covariance of the
    binarised member predictions on U; its weights are applied to member ranks for a continuous score."""
    v = sml_direction(ctx)
    Ru, Rp, Re = _ranks(ctx, ctx.members)
    return score_system(ctx, budgets, Ru @ v, Rp @ v, Re @ v)


def summa(ctx, budgets):
    """SUMMA (Ahsen et al., 2019): eigenvector of the rank covariance with the diagonal completed
    iteratively; signed weights proportional to the estimated AUC - 1/2; majority sign."""
    v = summa_direction(ctx)
    Ru, Rp, Re = _ranks(ctx, ctx.members)
    return score_system(ctx, budgets, Ru @ v, Rp @ v, Re @ v)


def summa_probe_sign(ctx, budgets):
    """SUMMA direction, global sign from the probe Mann-Whitney statistic, then Platt with a
    non-negative slope so the sign decision is the Mann-Whitney one."""
    v = summa_direction(ctx)
    Ru, Rp, Re = _ranks(ctx, ctx.members)
    fu, fp, fe = Ru @ v, Rp @ v, Re @ v
    p0 = gmm_posterior(fu, fe, ctx.seed)
    yp_all = ctx.y("probe")
    out = {}
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        s = 1.0 if auc_fast(fp[:b], yp) >= 0.5 else -1.0
        mu, sd = fp[:b].mean(), fp[:b].std() + 1e-12
        F = np.column_stack([np.ones(b), s * (fp[:b] - mu) / sd])
        # slope bounded away from zero so the Mann-Whitney orientation always survives in the ranking
        beta, _ = logistic_map(F, yp, np.zeros(2), 1e-2, bounds=[(None, None), (1e-3, None)])
        out[b] = expit(beta[0] + beta[1] * s * (fe - mu) / sd)
    return out


def _probe_auc_vec(Rp, yp):
    return np.array([auc_fast(Rp[:, j], yp) for j in range(Rp.shape[1])])


def probe_flip(ctx, budgets):
    """Simple sign correction: flip every scorer (members and pooled) whose probe AUC is below 1/2,
    then fuse with equal weights and Platt-scale on the same probe."""
    names = ctx.members + [ctx.pooled]
    Ru, Rp, Re = _ranks(ctx, names)
    p0 = gmm_posterior(Ru.mean(1), Re.mean(1), ctx.seed)
    yp_all = ctx.y("probe")
    out = {}
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        s = np.where(_probe_auc_vec(Rp[:b], yp) < 0.5, -1.0, 1.0)
        p = platt(Rp[:b] @ s, yp, Re @ s)
        out[b] = p0 if p is None else p
    return out


def probe_auc_weights(ctx, budgets):
    """Signed weights AUC_probe,i - 1/2 on every scorer, then Platt on the probe."""
    names = ctx.members + [ctx.pooled]
    Ru, Rp, Re = _ranks(ctx, names)
    p0 = gmm_posterior(Ru.mean(1), Re.mean(1), ctx.seed)
    yp_all = ctx.y("probe")
    out = {}
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        w = _probe_auc_vec(Rp[:b], yp) - 0.5
        if not np.any(w != 0):
            w = np.ones(len(names))
        p = platt(Rp[:b] @ w, yp, Re @ w)
        out[b] = p0 if p is None else p
    return out


# --------------------------------------------------------------------------- stacking systems
def sni_cids_stack(ctx, budgets):
    """Logistic meta-learner on the members' hold-out logits (Wardana et al., 2026, stacking stage),
    meta-fine-tuned on the probe with the probe weighted to the same total influence as the hold-out."""
    names = ctx.members
    Zh, yh, _, _ = ctx.hold(names)
    mu, sd = Zh.mean(0), Zh.std(0) + 1e-9
    Fh = np.column_stack([np.ones(len(yh)), (Zh - mu) / sd])
    zp, ze = ctx.z("probe", names), ctx.z("eval", names)
    Fp = np.column_stack([np.ones(len(ctx.y("probe")))] + [(zp[k] - mu[j]) / sd[j] for j, k in enumerate(names)])
    Fe = np.column_stack([np.ones(len(ctx.y("eval")))] + [(ze[k] - mu[j]) / sd[j] for j, k in enumerate(names)])
    lam = 1.0
    wh = np.ones(len(yh)) / len(yh)
    beta0, _ = logistic_map(Fh, yh, np.zeros(Fh.shape[1]), lam * wh.sum() * 1e-2, w=wh)
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = expit(Fe @ beta0)
            continue
        F = np.vstack([Fh, Fp[:b]])
        y = np.r_[yh, yp]
        w = np.r_[np.full(len(yh), 0.5 / len(yh)), np.full(b, 0.5 / b)]
        beta, _ = logistic_map(F, y, beta0, 1e-2, w=w)
        out[b] = expit(Fe @ beta)
    return out


def htl_biased(ctx, budgets, lam_x=1.0, lam_s=1.0):
    """Hypothesis transfer with biased regularisation (in the spirit of Kuzborskij and Orabona):
    logistic model on [standardised newcomer features, member ranks]; feature weights are shrunk to
    zero and scorer weights to the coalition prior, the hypothesis combination the sources supply."""
    from vane import coalition_prior
    names = ctx.members
    nu = coalition_prior(ctx, names)
    if not np.any(nu > 0):
        nu = np.ones(len(names))
    Ru, Rp, Re = _ranks(ctx, names)
    Xu = ctx.X("unl")
    Fx_p, Fx_e = _prep_features(ctx, ctx.X("probe"), Xu), _prep_features(ctx, ctx.X("eval"), Xu)
    fu, fe = Ru @ nu, Re @ nu
    thr = gmm_threshold(fu, seed=ctx.seed)
    p0 = gmm_posterior(fu, fe, ctx.seed)
    d = Fx_p.shape[1]
    m = np.r_[-thr, np.zeros(d), nu]
    lam = np.r_[0.01, np.full(d, lam_x), np.full(len(names), lam_s)]
    Fp = np.column_stack([np.ones(len(Rp)), Fx_p, Rp])
    Fe = np.column_stack([np.ones(len(Re)), Fx_e, Re])
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        beta, _ = logistic_map(Fp[:b], yp, m, lam)
        out[b] = expit(Fe @ beta)
    return out


def crossfit_stack(ctx, budgets, lam=1.0):
    """Ridge logistic head with one common penalty on [member ranks, pooled rank, local channel]:
    no prior, no synchronisation, no sign step and no bounds; the control for VANE's polarity steps."""
    names = ctx.members + [ctx.pooled]
    Ru, Rp, Re = _ranks(ctx, names)
    p0 = gmm_posterior(Ru.mean(1), Re.mean(1), ctx.seed)
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        cols_p, cols_e = [np.ones(b), *Rp[:b].T], [np.ones(len(Re)), *Re.T]
        loc = ctx.local(b)
        if loc is not None:
            cols_p.append(loc[0])
            cols_e.append(loc[1])
        Fp, Fe = np.column_stack(cols_p), np.column_stack(cols_e)
        pen = np.r_[0.01, np.full(Fp.shape[1] - 1, lam)]
        beta, _ = logistic_map(Fp, yp, np.zeros(Fp.shape[1]), pen)
        out[b] = expit(Fe @ beta)
    return out


def crossfit_stack_lin(ctx, budgets, lam=1.0, mult=1.0):
    """Matched control for VANE: the same channels (member and pooled ranks, linear newcomer features,
    cross-fitted tree local channel) in one ridge logistic head with a common penalty, and none of the
    polarity steps (no unlabelled prior, no synchronisation, no sign posterior, no bounds)."""
    from core import prep_features
    names = ctx.members + [ctx.pooled]
    Ru, Rp, Re = _ranks(ctx, names)
    Xu = ctx.X("unl")
    Xp, Xe = prep_features(ctx.X("probe"), Xu, ctx.tier), prep_features(ctx.X("eval"), Xu, ctx.tier)
    p0 = gmm_posterior(Ru.mean(1), Re.mean(1), ctx.seed)
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        cols_p, cols_e = [np.ones(b), *Rp[:b].T], [np.ones(len(Re)), *Re.T]
        loc = ctx.local(b)
        if loc is not None:
            cols_p.append(loc[0])
            cols_e.append(loc[1])
        Fp, Fe = np.column_stack(cols_p + [Xp[:b]]), np.column_stack(cols_e + [Xe])
        dx = Xp.shape[1]
        pen = np.r_[0.01, np.full(Fp.shape[1] - 1 - dx, lam), np.full(dx, lam * mult)]
        beta, _ = logistic_map(Fp, yp, np.zeros(Fp.shape[1]), pen)
        out[b] = expit(Fe @ beta)
    return out


# --------------------------------------------------------------------------- further systems
# Settings chosen by experiments/tune_split0.py (nine settings per head-learning system, mean AUC over
# b in {10, 20, 50, 100, 200} on split 0 of tiers R and H pooled); see results/tuning/split0_choices.json.
SETTINGS = {
    "HTL, all channels": dict(lam_x=1.0, lam_s=0.25),
    "SNI-CIDS as published": dict(ridge=0.1, hold_w=0.0),
    "SNI-CIDS + local channels": dict(ridge=1.0, hold_w=0.0),
    # selected on the extended grid (two steps beyond the nine-setting corner n_add=100, lr=0.1: n_add 200, 400
    # and lr 0.2, 0.4 added; results/tuning/split0_extended.json)
    "Pooled fine-tuning": dict(n_add=400, lr=0.2),
    "Matched control (all channels, no polarity)": dict(lam=16.0, mult=1.0),   # extended grid (lam 16, mult 16 added)
    "Local tree only": dict(depth=4, trees=600),   # extended grid (600 trees added)
    "Isolation Forest": dict(max_samples=64),   # extended grid (64 added below 256)
}


def htl_all(ctx, budgets, lam_x=1.0, lam_s=1.0):
    """Hypothesis transfer with biased regularisation over every channel VANE uses: standardised
    newcomer features (ridge to zero, lam_x), member and pooled ranks (shrunk to the coalition prior,
    lam_s), and the cross-fitted tree channel (shrunk to zero with lam_s, slope >= 0 as in the joint heads)."""
    from vane import coalition_prior
    names = ctx.members + [ctx.pooled]
    nu = coalition_prior(ctx, names)
    if not np.any(nu > 0):
        nu = np.array([1.0 if k in ctx.members else 0.0 for k in names])
    Ru, Rp, Re = _ranks(ctx, names)
    Xu = ctx.X("unl")
    Fx_p, Fx_e = _prep_features(ctx, ctx.X("probe"), Xu), _prep_features(ctx, ctx.X("eval"), Xu)
    fu, fe = Ru @ nu, Re @ nu
    thr = gmm_threshold(fu, seed=ctx.seed)
    p0 = gmm_posterior(fu, fe, ctx.seed)
    d, K = Fx_p.shape[1], len(names)
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        loc = ctx.local(b)
        cp = [np.ones(b), Fx_p[:b], Rp[:b]]
        ce = [np.ones(len(Re)), Fx_e, Re]
        m = [-thr] + [0.0] * d + list(nu)
        lam = [0.01] + [lam_x] * d + [lam_s] * K
        bnd = [(None, None)] * (1 + d + K)
        if loc is not None:
            cp.append(loc[0])
            ce.append(loc[1])
            m.append(0.0)
            lam.append(lam_s)
            bnd.append((0.0, None))
        beta, _ = logistic_map(np.column_stack(cp), yp, np.array(m), np.array(lam), bounds=bnd)
        out[b] = expit(np.column_stack(ce) @ beta)
    return out


def sni_published(ctx, budgets, ridge=1.0, hold_w=0.25, local=False, lam_x=None):
    """SNI-CIDS new-network integration as published (Wardana et al., 2026), with a logistic
    meta-learner: initialised on the members' hold-out outputs (standardised member logits), then
    fine-tuned on the newcomer's probe with a ridge of strength `ridge` toward the initial weights.
    `hold_w` is the total weight of the hold-out loss during fine-tuning relative to the probe loss
    (0 = probe only).  local=True adds the cross-fitted tree channel (slope >= 0) and the linear
    channel on standardised newcomer features, both shrunk to zero with the same ridge (lam_x if given)."""
    names = ctx.members
    Zh, yh, _, _ = ctx.hold(names)
    mu, sd = Zh.mean(0), Zh.std(0) + 1e-9
    Fh = np.column_stack([np.ones(len(yh)), (Zh - mu) / sd])
    zp, ze = ctx.z("probe", names), ctx.z("eval", names)
    Fp = np.column_stack([np.ones(len(ctx.y("probe")))] + [(zp[k] - mu[j]) / sd[j] for j, k in enumerate(names)])
    Fe = np.column_stack([np.ones(len(ctx.y("eval")))] + [(ze[k] - mu[j]) / sd[j] for j, k in enumerate(names)])
    wh0 = np.ones(len(yh)) / len(yh)
    beta0, _ = logistic_map(Fh, yh, np.zeros(Fh.shape[1]), 1e-2, w=wh0)
    if local:
        Xu = ctx.X("unl")
        Xp_l, Xe_l = _prep_features(ctx, ctx.X("probe"), Xu), _prep_features(ctx, ctx.X("eval"), Xu)
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = expit(Fe @ beta0)
            continue
        Fpb, Feb = Fp[:b], Fe
        m, lam, bnd = list(beta0), [ridge] * len(beta0), [(None, None)] * len(beta0)
        extra_h = 0
        if local:
            loc = ctx.local(b)
            cp, ce = [Fpb], [Feb]
            if loc is not None:
                cp.append(loc[0][:, None])
                ce.append(loc[1][:, None])
                m.append(0.0)
                lam.append(ridge)
                bnd.append((0.0, None))
            cp.append(Xp_l[:b])
            ce.append(Xe_l)
            dx = Xp_l.shape[1]
            m += [0.0] * dx
            lam += [ridge if lam_x is None else lam_x] * dx
            bnd += [(None, None)] * dx
            Fpb, Feb = np.column_stack(cp), np.column_stack(ce)
            extra_h = Fpb.shape[1] - Fp.shape[1]
        if hold_w > 0:
            # hold-out rows carry no newcomer channels: those columns are zero for them
            Fh_x = np.column_stack([Fh, np.zeros((len(yh), extra_h))]) if extra_h else Fh
            F = np.vstack([Fh_x, Fpb])
            y = np.r_[yh, yp]
            w = np.r_[np.full(len(yh), hold_w * b / len(yh)), np.ones(b)]
        else:
            F, y, w = Fpb, yp, None
        beta, _ = logistic_map(F, y, np.array(m), np.array(lam), w=w, bounds=bnd)
        out[b] = expit(Feb @ beta)
    return out


_POOL_MODELS = {}


def _pooled_booster(ctx):
    """The pooled LightGBM of the coalition, retrained exactly as in src/scorers.py and stored on disk."""
    import lightgbm as lgb
    import os
    from scorers import ROOT, balanced_weights
    key = (ctx.tier, ctx.split, ctx.pooled)
    if key in _POOL_MODELS:
        return _POOL_MODELS[key]
    path = os.path.join(ROOT, "cache", ctx.tier, f"split{ctx.split}", "models",
                        ctx.pooled.replace(":", "_").replace("+", "-") + ".txt")
    if os.path.exists(path):
        bst = lgb.Booster(model_file=path)
    else:
        Xs = np.concatenate([ctx.data(M)["X_train"] for M in ctx.corpora if M in ctx.S])
        ys = np.concatenate([ctx.data(M)["y_train"] for M in ctx.corpora if M in ctx.S])
        bst = gbt_model(ctx.seed).fit(Xs, ys, sample_weight=balanced_weights(ys)).booster_
        tmp = path + f".tmp{os.getpid()}"
        bst.save_model(tmp)
        os.replace(tmp, path)
    _POOL_MODELS[key] = bst
    return bst


def pooled_finetune(ctx, budgets, n_add=50, lr=0.05):
    """Continued boosting of the coalition's pooled LightGBM on the newcomer's probe (init_model):
    n_add trees of at most 15 leaves with learning rate lr, class-balanced probe weights."""
    import lightgbm as lgb
    from scorers import balanced_weights
    bst = _pooled_booster(ctx)
    Xp_all, Xe = ctx.X("probe"), ctx.X("eval")
    ze = bst.predict(Xe, raw_score=True)
    p0 = expit(ze)
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        params = dict(objective="binary", learning_rate=lr, num_leaves=15, max_depth=4,
                      min_data_in_leaf=max(1, min(20, b // 10)), min_sum_hessian_in_leaf=1e-3,
                      lambda_l2=1.0, verbose=-1, num_threads=1, seed=ctx.seed,
                      feature_pre_filter=False)
        ds = lgb.Dataset(Xp_all[:b], label=yp, weight=balanced_weights(yp),
                         init_score=bst.predict(Xp_all[:b], raw_score=True), free_raw_data=False)
        add = lgb.train(params, ds, num_boost_round=n_add)
        out[b] = expit(ze + add.predict(Xe, raw_score=True))
    return out


_NEWCOMER_CACHE = {}


def _plain(ctx):
    """Newcomer-level caches are used only for the unmodified context (views change the roles)."""
    return type(ctx).__name__ == "Ctx"


def local_tree_only(ctx, budgets, depth=4, trees=150):
    """Tree ensemble on the probe alone (no coalition); below three flows of a class it returns the
    probe prevalence as a constant (AUC 0.5), which captions must state."""
    from core import _lgb
    out = {}
    yp_all, Xp_all, Xe = ctx.y("probe"), ctx.X("probe"), ctx.X("eval")
    for b in budgets:
        if b == 0:
            continue
        yp = yp_all[:b]
        key = (ctx.tier, ctx.split, ctx.T, b, depth, trees)
        if _plain(ctx) and key in _NEWCOMER_CACHE:
            out[b] = _NEWCOMER_CACHE[key]
            continue
        if min(int(yp.sum()), int(b - yp.sum())) < 3:
            p = np.full(len(Xe), yp.mean() if b else 0.5)
        else:
            mdl = _lgb(b, ctx.seed)
            mdl.set_params(max_depth=depth, n_estimators=trees, num_leaves=min(2 ** depth - 1, 63))
            p = expit(mdl.fit(Xp_all[:b], yp).predict(Xe, raw_score=True))
        if _plain(ctx):
            _NEWCOMER_CACHE[key] = p
        out[b] = p
    return out


def isolation_forest(ctx, budgets, max_samples=256):
    """Newcomer-only anomaly detector fitted on U (higher = more anomalous).  Oriented by the probe
    Mann-Whitney sign when the probe holds both classes, otherwise by the convention anomalous = attack;
    probabilities from Platt scaling with a non-negative slope on the oriented score (mixture posterior
    at zero labels)."""
    from sklearn.ensemble import IsolationForest
    key = ("if", ctx.tier, ctx.split, ctx.T, max_samples)
    if not _plain(ctx) or key not in _NEWCOMER_CACHE:
        Xu = ctx.X("unl")
        f = lambda A: _impute(_tf(ctx)(A), _tf(ctx)(Xu))  # noqa: E731
        U = f(Xu)
        ms = min(max_samples, len(U))
        forest = IsolationForest(n_estimators=100, max_samples=ms, random_state=ctx.seed, n_jobs=1).fit(U)
        _NEWCOMER_CACHE[key] = {r: -forest.score_samples(f(ctx.X(r))) for r in ("unl", "probe", "eval")}
    sc = _NEWCOMER_CACHE[key]
    fu, fp, fe = sc["unl"], sc["probe"], sc["eval"]
    p0 = gmm_posterior(fu, fe, ctx.seed)
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        s = 1.0 if auc_fast(fp[:b], yp) >= 0.5 else -1.0
        mu, sd = fp[:b].mean(), fp[:b].std() + 1e-12
        F = np.column_stack([np.ones(b), s * (fp[:b] - mu) / sd])
        # slope bounded away from zero so the Mann-Whitney orientation always survives in the ranking
        beta, _ = logistic_map(F, yp, np.zeros(2), 1e-2, bounds=[(None, None), (1e-3, None)])
        out[b] = expit(beta[0] + beta[1] * s * (fe - mu) / sd)
    return out


def _with(fn, **kw):
    def g(ctx, budgets):
        return fn(ctx, budgets, **kw)
    g.__name__ = fn.__name__
    return g


def build_systems(settings=None):
    st = dict(SETTINGS)
    st.update(settings or {})
    return {
        "Native fusion": native_fusion,
        "Pooled": pooled,
        "Pooled + label-shift EM": pooled_label_shift,
        "Importance weighting": importance_weighting,
        "CORAL": coral,
        "SML": sml,
        "SUMMA": summa,
        "SUMMA + probe sign": summa_probe_sign,
        "Probe flip": probe_flip,
        "Probe-AUC weights": probe_auc_weights,
        "SNI-CIDS stack (r1 protocol)": sni_cids_stack,
        "HTL (r1: features + member ranks)": htl_biased,
        "Cross-fitted stack, no polarity": crossfit_stack,
        "Matched control (all channels, no polarity)": _with(crossfit_stack_lin, **st["Matched control (all channels, no polarity)"]),
        "HTL, all channels": _with(htl_all, **st["HTL, all channels"]),
        "SNI-CIDS as published": _with(sni_published, local=False, **st["SNI-CIDS as published"]),
        "SNI-CIDS + local channels": _with(sni_published, local=True, **st["SNI-CIDS + local channels"]),
        "Pooled fine-tuning": _with(pooled_finetune, **st["Pooled fine-tuning"]),
        "Local tree only": _with(local_tree_only, **st["Local tree only"]),
        "Isolation Forest": _with(isolation_forest, **st["Isolation Forest"]),
    }


SYSTEMS = build_systems()
