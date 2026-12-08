"""Competing systems with neural networks (group 'deep' of experiments/run_grid.py), PyTorch on CPU.

DANN (Ganin et al., 2016), MDAN (Zhao et al., 2018), multi-source SHOT-IM (Liang et al., 2020, with the
uniform source weighting of a DECISION-style combination, Ahmed et al., 2021) and FedAvg with a
personal head (McMahan et al., 2017; Arivazhagan et al., 2019).  Members' training data are
subsampled to at most 8,000 flows each and U to at most 10,000 flows; inputs are signed-log (tier R)
and standardised.  Zero-label outputs receive unconstrained Platt scaling on the probe for b > 0.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit

from baselines import _balanced, _both, score_system
from core import logistic_map
from scorers import ROOT, slog

torch.set_num_threads(1)
CAP_SRC, CAP_U = 8000, 10000
_CACHE = {}


def _f(ctx):
    """Signed log for every tier-R variant; NaN (clinical tables only) -> median of the newcomer's U."""
    g = (lambda A: slog(A)) if str(ctx.tier).startswith("R") else (lambda A: np.asarray(A, dtype=np.float64))
    U = g(ctx.X("unl"))
    if not np.isnan(U).any():
        return g
    med = np.nan_to_num(np.nanmedian(U, axis=0))
    return lambda A: np.where(np.isnan(g(A)), med, g(A))


def _sources(ctx, seed):
    rng = np.random.default_rng(seed)
    out = []
    for M in ctx.S:
        d = ctx.data(M)
        X, y = d["X_train"], d["y_train"]
        if len(y) > CAP_SRC:
            idx = rng.choice(len(y), CAP_SRC, replace=False)
            X, y = X[idx], y[idx]
        out.append((X, y))
    return out


def _unl(ctx, seed):
    Xu = ctx.X("unl")
    if len(Xu) > CAP_U:
        Xu = Xu[np.random.default_rng(seed + 7).choice(len(Xu), CAP_U, replace=False)]
    return Xu


def _std(arrs):
    A = np.concatenate(arrs)
    return A.mean(0), A.std(0) + 1e-9


def _t(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Net(nn.Module):
    def __init__(self, d, n_disc=1):
        super().__init__()
        self.feat = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.head = nn.Linear(32, 1)
        self.disc = nn.ModuleList([nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)) for _ in range(n_disc)])

    def forward(self, x):
        return self.head(self.feat(x)).squeeze(-1)


def _logits(net, X):
    net.eval()
    with torch.no_grad():
        return net(_t(X)).numpy().astype(np.float64)


def _prep(ctx, seed):
    f = _f(ctx)
    src = _sources(ctx, seed)
    Xu = _unl(ctx, seed)
    mu, sd = _std([f(X) for X, _ in src] + [f(Xu)])
    g = lambda A: (f(A) - mu) / sd
    return src, Xu, g


def _plain(ctx):
    return type(ctx).__name__ == "Ctx"


def _adv_train(ctx, multi):
    """Train (or fetch) the adversarially adapted network of a configuration."""
    key = ("adv", multi, ctx.key)
    if _plain(ctx) and key in _CACHE:
        return _CACHE[key]
    seed = ctx.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    src, Xu, g = _prep(ctx, seed)
    S = [(_t(g(X)), _t(y), _t(_balanced(y))) for X, y in src]
    U = _t(g(Xu))
    d = U.shape[1]
    net = Net(d, n_disc=len(S) if multi else 1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    steps, bs, gamma, mu = 300, 128, 10.0, 1e-2
    for step in range(steps):
        p = step / steps
        lam = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0
        net.train()
        iu = torch.as_tensor(rng.integers(len(U), size=bs))
        fu = net.feat(U[iu])
        cls_l, dom_l = [], []
        for i, (Xs, ys, ws) in enumerate(S):
            ix = torch.as_tensor(rng.integers(len(ys), size=bs))
            fs = net.feat(Xs[ix])
            cls_l.append((F.binary_cross_entropy_with_logits(net.head(fs).squeeze(-1), ys[ix], reduction="none") * ws[ix]).mean())
            disc = net.disc[i if multi else 0]
            ds = disc(GRL.apply(fs, lam)).squeeze(-1)
            dt = disc(GRL.apply(fu, lam)).squeeze(-1)
            dom_l.append(F.binary_cross_entropy_with_logits(ds, torch.zeros_like(ds)) +
                         F.binary_cross_entropy_with_logits(dt, torch.ones_like(dt)))
        cls_l, dom_l = torch.stack(cls_l), torch.stack(dom_l)
        if multi:
            # soft-max aggregation of the per-source objectives (Zhao et al., 2018, MDAN "soft" version);
            # the gradient reversal layer turns the domain term into the adversarial term for the extractor
            loss = torch.logsumexp(gamma * (cls_l + mu * dom_l), dim=0) / gamma
        else:
            loss = cls_l.mean() + dom_l.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    res = (net, g, S, U)
    if _plain(ctx):
        _CACHE[key] = res
    return res


def _adversarial(ctx, budgets, multi):
    net, g, _, _ = _adv_train(ctx, multi)
    zu, zp, ze = (_logits(net, g(ctx.X(r))) for r in ("unl", "probe", "eval"))
    return score_system(ctx, budgets, zu, zp, ze, p0=expit(ze))


def dann_finetuned(ctx, budgets, w_probe=1.0, epochs=20):
    """Label-using adaptation: the DANN of the configuration is fine-tuned for `epochs` passes over the
    probe, the label loss now including the probe (weight w_probe relative to the source loss) while the
    source label loss and the gradient-reversed domain loss are kept.  lr 1e-3, probe batch <= 64."""
    import copy
    net0, g, S, U = _adv_train(ctx, False)
    ze0 = _logits(net0, g(ctx.X("eval")))
    p0 = expit(ze0)
    Xp_all, Xe = _t(g(ctx.X("probe"))), _t(g(ctx.X("eval")))
    yp_all = ctx.y("probe")
    out = {}
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        torch.manual_seed(ctx.seed + b)
        rng = np.random.default_rng(ctx.seed + b)
        net = copy.deepcopy(net0)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        Xp, ypt, wp = Xp_all[:b], _t(yp), _t(_balanced(yp))
        bs = min(b, 64)
        for _ in range(epochs):
            perm = torch.as_tensor(rng.permutation(b))
            for i in range(0, b, bs):
                ip = perm[i:i + bs]
                net.train()
                lp = (F.binary_cross_entropy_with_logits(net(Xp[ip]), ypt[ip], reduction="none") * wp[ip]).mean()
                ls, ld = [], []
                fu = net.feat(U[torch.as_tensor(rng.integers(len(U), size=128))])
                for Xs, ys, ws in S:
                    ix = torch.as_tensor(rng.integers(len(ys), size=128))
                    fs = net.feat(Xs[ix])
                    ls.append((F.binary_cross_entropy_with_logits(net.head(fs).squeeze(-1), ys[ix], reduction="none") * ws[ix]).mean())
                    ds = net.disc[0](GRL.apply(fs, 1.0)).squeeze(-1)
                    dt = net.disc[0](GRL.apply(fu, 1.0)).squeeze(-1)
                    ld.append(F.binary_cross_entropy_with_logits(ds, torch.zeros_like(ds)) +
                              F.binary_cross_entropy_with_logits(dt, torch.ones_like(dt)))
                loss = torch.stack(ls).mean() + torch.stack(ld).mean() + w_probe * lp
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            out[b] = expit(net(Xe).numpy().astype(np.float64))
    return out


def dann(ctx, budgets):
    return _adversarial(ctx, budgets, multi=False)


def mdan(ctx, budgets):
    return _adversarial(ctx, budgets, multi=True)


# --------------------------------------------------------------------------- SHOT-IM
class MemberMLP(nn.Module):
    """A member's frozen sklearn MLP (64-32 ReLU) rebuilt in torch with the member's own preprocessing."""

    def __init__(self, st):
        super().__init__()
        self.mu, self.sd = st["mu"], st["sd"]
        self.l0, self.l1, self.l2 = (nn.Linear(*st[f"W{i}"].shape) for i in range(3))
        for i, l in enumerate((self.l0, self.l1, self.l2)):
            l.weight.data = _t(st[f"W{i}"].T)
            l.bias.data = _t(st[f"B{i}"])

    def forward(self, x):
        return self.l2(F.relu(self.l1(F.relu(self.l0(x))))).squeeze(-1)


def _member_state(ctx, M):
    d = np.load(os.path.join(ROOT, "cache", ctx.tier, f"split{ctx.split}", "models", f"{M}_mlp.npz"))
    return {k: d[k] for k in d.files}


def _shot_member(ctx, M, seed):
    key = (ctx.tier, ctx.split, M, ctx.T)
    if _plain(ctx) and key in _CACHE:
        return _CACHE[key]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    st = _member_state(ctx, M)
    net = MemberMLP(st)
    f = _f(ctx)
    g = lambda A: (f(A) - st["mu"]) / st["sd"]
    for p in net.l2.parameters():
        p.requires_grad_(False)
    U = _t(g(_unl(ctx, seed)))
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-4)
    for _ in range(150):
        net.train()
        z = net(U[torch.as_tensor(rng.integers(len(U), size=256))])
        logp = torch.stack([F.logsigmoid(-z), F.logsigmoid(z)], dim=1)
        pr = logp.exp()
        ent = -(pr * logp).sum(1).mean()
        pm = pr.mean(0)
        div = (pm * torch.log(pm + 1e-8)).sum()          # negative entropy of the mean prediction
        loss = ent + div                                   # information maximisation (SHOT-IM)
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = {r: _logits(net, g(ctx.X(r))) for r in ("unl", "probe", "eval")}
    if _plain(ctx):
        _CACHE[key] = out
    return out


def shot_im(ctx, budgets):
    probs = {r: [] for r in ("unl", "probe", "eval")}
    for M in ctx.S:
        o = _shot_member(ctx, M, ctx.seed)
        for r in probs:
            probs[r].append(expit(o[r]))
    avg = {r: np.clip(np.mean(v, axis=0), 1e-7, 1 - 1e-7) for r, v in probs.items()}
    lg = {r: np.log(v / (1 - v)) for r, v in avg.items()}
    return score_system(ctx, budgets, lg["unl"], lg["probe"], lg["eval"], p0=avg["eval"])


# --------------------------------------------------------------------------- FedAvg + personal head
def _fedavg(ctx, seed):
    key = ("fed", ctx.tier, ctx.split, ctx.S, ctx.T if ctx.tier == "heart" else "")
    if key not in _CACHE or not _plain(ctx):
        _CACHE[key] = _fedavg_train(ctx, seed)
    glob, g = _CACHE[key]
    glob.eval()
    with torch.no_grad():
        feats = {r: glob.feat(_t(g(ctx.X(r)))).numpy().astype(np.float64) for r in ("unl", "probe", "eval")}
        z = {r: glob.head(_t(feats[r])).squeeze(-1).numpy().astype(np.float64) for r in feats}
    head = np.r_[glob.head.bias.detach().numpy(), glob.head.weight.detach().numpy().ravel()].astype(np.float64)
    return feats, z, head


def _fedavg_train(ctx, seed):
    """Global model of the coalition; depends on the members only, so it is shared across newcomers."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f = _f(ctx)
    src = _sources(ctx, seed)
    mu, sd = _std([f(X) for X, _ in src])     # federated mean/variance of the members (no newcomer data)
    g = lambda A: (f(A) - mu) / sd
    S = [(_t(g(X)), _t(y), _t(_balanced(y))) for X, y in src]
    glob = Net(S[0][0].shape[1])
    n_tot = sum(len(y) for _, y, _ in S)
    for _ in range(6):
        states = []
        for Xs, ys, ws in S:
            loc = Net(Xs.shape[1])
            loc.load_state_dict(glob.state_dict())
            opt = torch.optim.SGD(loc.parameters(), lr=0.05, momentum=0.9)
            perm = torch.as_tensor(rng.permutation(len(ys)))
            for i in range(0, len(ys), 128):
                ix = perm[i:i + 128]
                loss = (F.binary_cross_entropy_with_logits(loc(Xs[ix]), ys[ix], reduction="none") * ws[ix]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            states.append((len(ys) / n_tot, loc.state_dict()))
        glob.load_state_dict({k: sum(w * st[k] for w, st in states) for k in states[0][1]})
    return glob, g


def fedavg_personal(ctx, budgets, lam=1.0, shrink=1.0):
    feats, z, head = _fedavg(ctx, ctx.seed)
    p0 = expit(z["eval"])
    Fp = np.column_stack([np.ones(len(feats["probe"])), feats["probe"]])
    Fe = np.column_stack([np.ones(len(feats["eval"])), feats["eval"]])
    out = {}
    yp_all = ctx.y("probe")
    for b in budgets:
        yp = yp_all[:b]
        if b == 0 or not _both(yp):
            out[b] = p0
            continue
        # personal head: ridge lam toward shrink x (global head); shrink = 0 shrinks to zero
        beta, _ = logistic_map(Fp[:b], yp, shrink * head, lam)
        out[b] = expit(Fe @ beta)
    return out


# settings chosen by experiments/tune_split0.py (results/tuning/split0_choices.json)
SETTINGS = {
    # selected on the extended grid (two steps beyond the nine-setting corner w_probe=4, epochs=40: probe weights
    # 16, 64 and 80, 160 epochs added; results/tuning/split0_extended.json)
    "DANN fine-tuned": dict(w_probe=16.0, epochs=160),
    "FedAvg + personal head": dict(lam=0.1, shrink=0.5),
}


def _with(fn, **kw):
    def g(ctx, budgets):
        return fn(ctx, budgets, **kw)
    g.__name__ = fn.__name__
    return g


def build_systems(settings=None):
    st = dict(SETTINGS)
    st.update(settings or {})
    return {
        "DANN": dann,
        "MDAN": mdan,
        "Multi-source SHOT-IM": shot_im,
        "FedAvg + personal head": _with(fedavg_personal, **st["FedAvg + personal head"]),
        "DANN fine-tuned": _with(dann_finetuned, **st["DANN fine-tuned"]),
    }


SYSTEMS = build_systems()
