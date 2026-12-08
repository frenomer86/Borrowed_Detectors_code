"""Posterior over scorer sign patterns.

Unlabelled data give an Ising-type prior over the orientation pattern h in {-1,+1}^K of the
coalition scorers: every certified cross-member edge favours h_i h_j = sgn(C_ij), with a strength
that grows with |C_ij| and with the certification of the rank-one structure; the prior is
symmetric under h -> -h apart from a weak anchor toward the coalition prior.  The probe supplies
a likelihood for each pattern through a small logistic head on the fused score
f_h = sum_i h_i a_i r_i (plus the local channel), and predictions average over the posterior.
With a certified structure the posterior concentrates on {sigma, -sigma} and the probe only has to
buy the global bit; without it the probe buys one bit per scorer, which is cheap for strong scorers.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.special import expit, logsumexp

from core import logistic_map


def patterns(K, max_enum=12, base=None, radius=1):
    """All 2^K patterns for K <= max_enum; otherwise the patterns within Hamming distance `radius`
    of the synchronised pattern `base` and of its negation (2 * sum_{r<=radius} C(K,r) patterns)."""
    if K <= max_enum:
        return np.array(list(itertools.product([-1.0, 1.0], repeat=K)))
    base = np.ones(K) if base is None else np.where(np.asarray(base) >= 0, 1.0, -1.0)
    out = []
    for r in range(radius + 1):
        for idx in itertools.combinations(range(K), r):
            h = base.copy()
            h[list(idx)] *= -1
            out.append(h)
    out = np.array(out)
    return np.vstack([out, -out])


def log_prior(H, C, E, idx_members, sigma, kappa, anchor_dir, kappa_anchor, kappa_flip=0.0):
    """H: (P,K) patterns over all scorers; C, E over members (indices into idx_members).
    kappa_flip charges every scorer whose sign departs from the anchored pattern sigma (or from its
    negation, whichever is closer), so that a global reversal costs one bit (kappa_anchor) while each
    individual reversal costs kappa_flip nats."""
    lp = np.zeros(len(H))
    if kappa_flip > 0 and sigma is not None:
        sg = np.where(np.asarray(sigma) >= 0, 1.0, -1.0)
        d_pos = np.sum(H != sg[None, :], axis=1)
        d_neg = np.sum(H != -sg[None, :], axis=1)
        lp -= kappa_flip * np.minimum(d_pos, d_neg)
    if E and kappa > 0:
        cmax = max(abs(C[i, j]) for i, j in E) + 1e-15
        for i, j in E:
            w = abs(C[i, j]) / cmax
            s = np.sign(C[i, j]) or 1.0
            lp += kappa * w * (H[:, idx_members[i]] * H[:, idx_members[j]] * s)
    if kappa_anchor > 0:
        lp += kappa_anchor * np.sign(H @ anchor_dir + 1e-12)
    return lp


def signpost_predict(Rp, yp, Re, a, prior_lp, H, loc_p=None, loc_e=None, lam_int=0.01, lam_scale=0.5,
                     lam_loc=5.0, top=8, full_head=None, Xp=None, Xe=None, lam_x=1.0):
    """Posterior-averaged prediction on Re.  a: magnitudes (K,), H: (P,K) sign patterns.
    full_head: None or (lam_dir) to add free individual scorer columns in the refit of top patterns."""
    P, K = H.shape
    b = len(yp)
    ll = np.empty(P)
    fits = []
    for p in range(P):
        w = H[p] * a
        f = Rp @ w
        cols = [np.ones(b), f] + ([loc_p] if loc_p is not None else [])
        F = np.column_stack(cols)
        m = np.zeros(F.shape[1])
        m[1] = 1.0
        lam = np.array([lam_int, lam_scale] + ([lam_loc] if loc_p is not None else []))
        bounds = [(None, None), (0.0, None)] + ([(0.0, None)] if loc_p is not None else [])
        beta, J = logistic_map(F, yp, m, lam, bounds=bounds)
        ll[p] = -J
        fits.append(beta)
    lpost = prior_lp + ll
    order = np.argsort(-lpost)[:top]
    lw = lpost[order] - logsumexp(lpost[order])
    pred = np.zeros(Re.shape[0])
    for wgt, p in zip(np.exp(lw), order):
        w = H[p] * a
        if full_head is None:
            beta = fits[p]
            cols = [np.ones(Re.shape[0]), Re @ w] + ([loc_e] if loc_e is not None else [])
            pred += wgt * expit(np.column_stack(cols) @ beta)
        else:
            lam_dir = full_head
            dx = 0 if Xp is None else Xp.shape[1]
            Fp = np.column_stack([np.ones(b), Rp @ w] + [Rp[:, j] for j in range(K)] + ([loc_p] if loc_p is not None else [])
                                 + ([Xp] if dx else []))
            Fe = np.column_stack([np.ones(Re.shape[0]), Re @ w] + [Re[:, j] for j in range(K)] + ([loc_e] if loc_e is not None else [])
                                 + ([Xe] if dx else []))
            m = np.zeros(Fp.shape[1])
            m[:2] = fits[p][:2]
            lam = np.array([lam_int, lam_scale] + [lam_dir] * K + ([lam_loc] if loc_p is not None else []) + [lam_x] * dx)
            bounds = ([(None, None), (0.0, None)] + [(None, None)] * K + ([(0.0, None)] if loc_p is not None else [])
                      + [(None, None)] * dx)
            beta, _ = logistic_map(Fp, yp, m, lam, bounds=bounds)
            pred += wgt * expit(Fe @ beta)
    post = np.zeros(P)
    post[order] = np.exp(lw)
    return pred, post
