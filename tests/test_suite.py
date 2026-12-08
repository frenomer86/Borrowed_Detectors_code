"""Unit tests with assertions for the core estimators and the head (run: python3 -m pytest -q tests/)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from core import (RankTransform, auc_fast, edges_from_groups, fit_index, logistic_map, platt,  # noqa: E402
                  rank_cov, synchronize)


def _sample(n=20000, pi=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return rng, (rng.random(n) < pi).astype(int)


def test_mid_rank_identity_is_exact():
    """E[r | y=1] - E[r | y=0] = AUC - 1/2 for the mid-distribution transform fitted on the same sample."""
    rng, y = _sample()
    z = np.round(0.8 * y + rng.normal(size=len(y)), 1)  # rounding creates ties
    r = RankTransform(z)(z)
    lhs = r[y == 1].mean() - r[y == 0].mean()
    assert abs(lhs - (auc_fast(z, y) - 0.5)) < 1e-12


def test_synchronize_recovers_relative_signs_and_magnitudes():
    """Conditionally independent detectors on four members: signs and magnitudes up to one global sign."""
    rng, y = _sample(n=60000, seed=1)
    d = {"A": 1.0, "B": -0.8, "C": 0.6, "D": -1.2}
    Z = {k: v * y + rng.normal(size=len(y)) for k, v in d.items()}
    names = list(Z)
    R = np.column_stack([RankTransform(Z[k])(Z[k]) for k in names])
    C = rank_cov(R)
    res = synchronize(C, edges_from_groups(names, {k: k for k in names}))
    pi = y.mean()
    u_true = np.array([auc_fast(Z[k], y) - 0.5 for k in names])
    est = res.u / np.sqrt(pi * (1 - pi))
    est = est * np.sign(est @ u_true)
    assert np.array_equal(np.sign(est), np.sign(u_true))
    assert np.max(np.abs(est - u_true)) < 0.02
    assert res.phi is not None and res.phi > 0.95
    assert res.frustration == 0.0


def test_two_member_coalition_fit_index_at_least_half():
    """K_{2,2} (two members, two learners each): the leading-singular-pair fit explains at least half."""
    rng = np.random.default_rng(2)
    names = ["A:g", "A:m", "B:g", "B:m"]
    groups = {k: k.split(":")[0] for k in names}
    E = edges_from_groups(names, groups)
    for _ in range(200):
        C = rng.normal(size=(4, 4))
        C = (C + C.T) / 2
        res = synchronize(C, E)
        phi = fit_index(C, res.u, E)
        assert phi is None or phi >= 0.5 - 1e-9


def test_bounded_logistic_respects_bounds():
    rng, y = _sample(n=400, seed=3)
    x = -(y - 0.5) + 0.3 * rng.normal(size=len(y))  # the data push the slope negative
    F = np.column_stack([np.ones(len(y)), x])
    beta_free, _ = logistic_map(F, y, np.zeros(2), 1e-3)
    beta_b, _ = logistic_map(F, y, np.zeros(2), 1e-3, bounds=[(None, None), (0.0, None)])
    assert beta_free[1] < 0
    assert beta_b[1] >= 0.0


def test_platt_orients_an_inverted_score():
    rng, y = _sample(n=5000, seed=4)
    s = -(1.0 * y + rng.normal(size=len(y)))  # inverted detector
    p = platt(s[:200], y[:200], s)
    assert auc_fast(s, y) < 0.5 and auc_fast(p, y) > 0.5


def test_platt_returns_none_on_one_class_probe():
    assert platt(np.arange(5.0), np.zeros(5, int), np.arange(5.0)) is None


@pytest.fixture(scope="module")
def synth_ctx():
    from synth import SynthCtx
    return SynthCtx(seed=1)


def test_head_outputs_are_probabilities(synth_ctx):
    from vane import run_vane
    out = run_vane(synth_ctx, [0, 20, 50])
    for b, (p, info) in out.items():
        assert np.all(np.isfinite(p)) and p.min() >= 0.0 and p.max() <= 1.0
    assert out[0][1]["case"] == "zero"


def test_newcomer_only_head_never_uses_the_coalition_at_zero_labels(synth_ctx):
    """With coalition=False the zero-label output is the newcomer's own Isolation Forest score."""
    from vane import newcomer_zero_label, run_vane
    p = run_vane(synth_ctx, [0], coalition=False)[0][0]
    assert np.allclose(p, newcomer_zero_label(synth_ctx))
