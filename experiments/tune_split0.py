"""Equal tuning protocol.

Every head-learning system receives nine settings (Isolation Forest three); selection by mean AUC over
b in {10, 20, 50, 100, 200} on split 0 of tiers R and H pooled (all configurations of both tiers,
each budget weighted equally).  The selected setting is frozen for every data variant and split.
Systems whose output does not depend on the coalition (newcomer-only head, local tree only, Isolation
Forest) are run once per newcomer, which gives the same mean because every newcomer has seven coalitions.
The script also fixes the "best published integration method": the highest mean AUC at b = 20 on split 0
(tiers R and H pooled) among SNI-CIDS as published, SNI-CIDS + local channels, FedAvg + personal head,
HTL all channels and pooled fine-tuning, each at its selected setting.

Grid extension: for SNI-CIDS as published, SNI-CIDS + local channels and pooled fine-tuning
(and DANN fine-tuned when its rows exist), every parameter whose selected value is the smallest or largest value of
its grid receives one further value beyond that edge, in the grid's own progression (the ratio of the two
outermost values); a parameter at the bound of its domain (hold-out weight 0) cannot be extended.  The added
settings are run on split 0 exactly as the original nine and the selection rule is applied to the union.  When a
selection changes, the frozen setting becomes the extended-grid choice (split0_choices.json records both).

usage: python3 experiments/tune_split0.py run PART     (PART in vane, base, deep; writes rows)
       python3 experiments/tune_split0.py rerun_original SYSTEM   (nine original settings, current software)
       python3 experiments/tune_split0.py check_original [SYSTEM ...]   (spot check of stored original rows)
       python3 experiments/tune_split0.py extend [SYSTEM ...]   (rows of the added settings; resumable)
       python3 experiments/tune_split0.py select       (writes split0_choices.json, split0_extended.json,
                                                        tab_tuning.tex and tab_tuning_extended.tex)
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
from context import Ctx, configs  # noqa: E402
from core import auc_fast  # noqa: E402

OUT = os.path.join(HERE, "results", "tuning")
BUD = [10, 20, 50, 100, 200]
TIERS = ["R", "H"]
SPLIT = 0
G3 = lambda a, b: [dict(zip(("_a", "_b"), v)) for v in itertools.product(a, b)]  # noqa: E731


def grid(names, a, b):
    return [{names[0]: x, names[1]: y} for x, y in itertools.product(a, b)]


def specs():
    """name -> (part, newcomer_only, list of settings, factory(settings) -> fn(ctx, budgets))."""
    import baselines as B
    import deep_baselines as D
    from vane import run_vane
    V = lambda extra: (lambda st: (lambda ctx, bud: run_vane(ctx, bud, **extra, **st)))  # noqa: E731
    W = lambda fn, **extra: (lambda st: (lambda ctx, bud: fn(ctx, bud, **extra, **st)))  # noqa: E731
    return {
        "Newcomer-only head": ("vane", True, grid(("lam_x", "lam_loc"), [1.0, 5.0, 20.0], [0.25, 1.0, 5.0]), V({"coalition": False})),
        "Certified joint head": ("vane", False, grid(("lam_x", "lam_dir"), [1.0, 5.0, 20.0], [1.0, 5.0, 20.0]), V({})),
        "Sign-constrained joint head": ("vane", False, grid(("lam_x", "lam_dir"), [1.0, 5.0, 20.0], [1.0, 5.0, 20.0]), V({"nonneg_scorers": True})),
        "Matched control (all channels, no polarity)": ("base", False, grid(("lam", "mult"), [0.25, 1.0, 4.0], [0.5, 1.0, 4.0]), W(B.crossfit_stack_lin)),
        "HTL, all channels": ("base", False, grid(("lam_x", "lam_s"), [0.25, 1.0, 4.0], [0.25, 1.0, 4.0]), W(B.htl_all)),
        "SNI-CIDS as published": ("base", False, grid(("ridge", "hold_w"), [0.1, 1.0, 10.0], [0.0, 0.25, 1.0]), W(B.sni_published, local=False)),
        "SNI-CIDS + local channels": ("base", False, grid(("ridge", "hold_w"), [0.1, 1.0, 10.0], [0.0, 0.25, 1.0]), W(B.sni_published, local=True)),
        "Pooled fine-tuning": ("base", False, grid(("n_add", "lr"), [25, 50, 100], [0.02, 0.05, 0.1]), W(B.pooled_finetune)),
        "Local tree only": ("base", True, grid(("depth", "trees"), [3, 4, 6], [100, 150, 300]), W(B.local_tree_only)),
        "Isolation Forest": ("base", True, [{"max_samples": m} for m in (256, 1024, 4096)], W(B.isolation_forest)),
        "DANN fine-tuned": ("deep", False, grid(("w_probe", "epochs"), [0.5, 1.0, 4.0], [10, 20, 40]), W(D.dann_finetuned)),
        "FedAvg + personal head": ("deep", False, grid(("lam", "shrink"), [0.1, 1.0, 10.0], [0.0, 0.5, 1.0]), W(D.fedavg_personal)),
    }


def run(part):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"split0_rows_{part}.csv")
    rows = []
    sp = {k: v for k, v in specs().items() if v[0] == part}
    t0 = time.time()
    for tier in TIERS:
        cfgs = configs(tier)
        for T, S in cfgs:
            ctx = Ctx(tier, SPLIT, T, S)
            ye = ctx.y("eval")
            full = len(S) == max(len(s) for t, s in cfgs if t == T)
            for name, (_, newcomer_only, settings, factory) in sp.items():
                if newcomer_only and not full:
                    continue
                for i, st in enumerate(settings):
                    res = factory(st)(ctx, BUD)
                    for b in BUD:
                        p = res.get(b)
                        p = p[0] if isinstance(p, tuple) else p
                        rows.append(dict(system=name, setting=i, params=json.dumps(st), tier=tier, T=T,
                                         S="+".join(S), b=b, auc=auc_fast(p, ye)))
            print(f"{part} {tier} {T}<-{'+'.join(S)} {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)


# every head-learning system gets one step beyond each selected edge; pooled fine-tuning and DANN fine-tuned, whose
# first-step picks were again at the corner of their extended grids, get a second step
EXTEND_ROUNDS = {"Pooled fine-tuning": 2, "DANN fine-tuned": 2,
                 # second extension: the matched control's pick (lambda 16) was at the new edge again
                 "Matched control (all channels, no polarity)": 2}
DOMAIN_MIN = {"hold_w": 0.0}   # a loss weight cannot go below zero
EXT_ROWS = os.path.join(OUT, "split0_rows_extended.csv")


def _cast(v, like):
    return int(round(v)) if isinstance(like, int) else float(f"{v:.12g}")


def extension(settings, chosen):
    """Extended value lists per parameter and a note per parameter (edge, interior or domain bound)."""
    keys = list(settings[0])
    vals_ext, notes = {}, {}
    for k in keys:
        vals = sorted({st[k] for st in settings})
        v = chosen[k]
        if len(vals) < 2:
            vals_ext[k], notes[k] = vals, "single value: not extended"
        elif v == vals[0] and k in DOMAIN_MIN and v <= DOMAIN_MIN[k]:
            vals_ext[k], notes[k] = vals, "lower edge, bound of its domain: not extended"
        elif v == vals[0]:
            new = _cast(vals[0] * vals[0] / vals[1], v)
            vals_ext[k], notes[k] = [new] + vals, f"lower edge: {new:g} added"
        elif v == vals[-1]:
            new = _cast(vals[-1] * vals[-1] / vals[-2], v)
            vals_ext[k], notes[k] = vals + [new], f"upper edge: {new:g} added"
        else:
            vals_ext[k], notes[k] = vals, "interior: not extended"
    grid_ext = [dict(zip(keys, c)) for c in itertools.product(*[vals_ext[k] for k in keys])]
    old = {json.dumps(st) for st in settings}
    return [st for st in grid_ext if json.dumps(st) not in old], vals_ext, notes


def _is_ext(f):
    return f.startswith("split0_rows_extended") and f.endswith(".csv")


def _base_rows():
    return pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
                      if f.startswith("split0_rows_") and f.endswith(".csv") and not _is_ext(f)])


def _ext_rows():
    fs = [os.path.join(OUT, f) for f in sorted(os.listdir(OUT)) if _is_ext(f)]
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None


def nine_setting_choice(df, name, settings):
    m = df[df.system == name].groupby("setting").auc.mean()
    return settings[int(m.idxmax())]


def rerun_original(name):
    """Recompute the nine original settings of `name` on split 0 with the current software and replace that
    system's rows in split0_rows_<part>.csv (used after the newcomer-only head gained its Isolation Forest
    fallback, so that original and added settings are scored by one software version)."""
    part, newcomer_only, settings, factory = specs()[name]
    path = os.path.join(OUT, f"split0_rows_{part}.csv")
    old = pd.read_csv(path)
    rows = []
    t0 = time.time()
    for tier in TIERS:
        cfgs = configs(tier)
        for T, S in cfgs:
            full = len(S) == max(len(s) for t, s in cfgs if t == T)
            if newcomer_only and not full:
                continue
            ctx = Ctx(tier, SPLIT, T, S)
            ye = ctx.y("eval")
            for i, st in enumerate(settings):
                res = factory(st)(ctx, BUD)
                for b in BUD:
                    p = res.get(b)
                    p = p[0] if isinstance(p, tuple) else p
                    rows.append(dict(system=name, setting=i, params=json.dumps(st), tier=tier, T=T,
                                     S="+".join(S), b=b, auc=auc_fast(p, ye)))
        print(f"rerun_original {name} {tier} {time.time() - t0:.0f}s", flush=True)
    new = pd.DataFrame(rows)
    key = ["setting", "tier", "T", "S", "b"]
    cmp = old[old.system == name].merge(new, on=key, suffixes=("_old", "_new"))
    d = (cmp.auc_new - cmp.auc_old).abs()
    print(f"{name}: {len(new)} rows recomputed, {int((d > 1e-12).sum())} differ (max {d.max():.4f})", flush=True)
    out = pd.concat([old[old.system != name], new], ignore_index=True)
    tmp = path + f".tmp{os.getpid()}"
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)
    cmp.assign(diff=cmp.auc_new - cmp.auc_old).to_csv(os.path.join(OUT, f"rerun_original_{part}_{name[:20].replace(' ', '_')}.csv"),
                                                       index=False)


def check_original(names=None, n_cfg=6):
    """Spot check that stored original rows match the current software: for every system, its selected nine-setting
    value and the first setting of its grid are recomputed on `n_cfg` configurations of each tier."""
    sp = specs()
    df = _base_rows()
    out = []
    for name in (names or list(sp)):
        part, newcomer_only, settings, factory = sp[name]
        d = df[df.system == name]
        if d.empty:
            continue
        idx = sorted({0, int(d.groupby("setting").auc.mean().idxmax())})
        for tier in TIERS:
            cfgs = configs(tier)
            sel = [(T, S) for T, S in cfgs
                   if not newcomer_only or len(S) == max(len(s) for t, s in cfgs if t == T)][:n_cfg]
            for T, S in sel:
                ctx = Ctx(tier, SPLIT, T, S)
                ye = ctx.y("eval")
                for i in idx:
                    res = factory(settings[i])(ctx, BUD)
                    for b in BUD:
                        p = res.get(b)
                        p = p[0] if isinstance(p, tuple) else p
                        ref = d[(d.setting == i) & (d.tier == tier) & (d["T"] == T) & (d.S == "+".join(S)) & (d.b == b)].auc
                        out.append(dict(system=name, setting=i, tier=tier, T=T, S="+".join(S), b=b,
                                        auc_now=auc_fast(p, ye), auc_stored=float(ref.iloc[0]) if len(ref) else np.nan))
        r = pd.DataFrame([o for o in out if o["system"] == name])
        print(name, "max |diff|", float((r.auc_now - r.auc_stored).abs().max()), flush=True)
    r = pd.DataFrame(out)
    r["diff"] = r.auc_now - r.auc_stored
    r.to_csv(os.path.join(OUT, "check_original_rows.csv"), index=False)
    return r


def grid_history(name, settings, d):
    """Extension rounds of one system from its rows d (original and added settings): every round adds one value
    beyond each edge at which the current pick sits; the next round starts from the pick on the enlarged grid.
    Stops after EXTEND_ROUNDS[name] rounds (default 1), when nothing can be added, or when added settings do not
    have the rows of a complete setting yet (they are then listed as missing)."""
    m = d.groupby("params").auc.mean()
    n = d.groupby("params").size()
    full = max(int(n.get(json.dumps(st), 0)) for st in settings)   # rows of a complete setting
    grid = list(settings)
    pick = max(settings, key=lambda st: m.get(json.dumps(st), -np.inf))
    rounds = []
    for r in range(EXTEND_ROUNDS.get(name, 1)):
        new, vals, notes = extension(grid, pick)
        missing = [st for st in new if int(n.get(json.dumps(st), 0)) < full]
        rounds.append(dict(round=r + 1, from_choice=pick, notes=notes, values=vals, added=new,
                           n_added=len(new), missing=missing))
        if not new or missing:
            break
        grid = grid + new
        pick = max(grid, key=lambda st: m.get(json.dumps(st), -np.inf))
    return rounds, grid, pick


def run_extend(names, tag=""):
    """Rows of the added settings for `names`, split 0, tiers R and H, b in BUD (every configuration; the full
    coalitions only for systems that do not depend on the coalition).  Rows go to split0_rows_extended[_tag].csv,
    so two processes with disjoint system lists can run at once; settings present in any extended file are
    skipped (resumable)."""
    sp = specs()
    base = _base_rows()
    out_path = os.path.join(OUT, f"split0_rows_extended{'_' + tag if tag else ''}.csv")
    rows = pd.read_csv(out_path).to_dict("records") if os.path.exists(out_path) else []
    t0 = time.time()
    while True:
        ext = _ext_rows()
        allr = pd.concat([base, ext, pd.DataFrame(rows)]) if ext is not None else pd.concat([base, pd.DataFrame(rows)])
        done = set(zip(allr.system, allr.params, allr.tier, allr["T"], allr.S))
        todo = {}
        for name in names:
            _, newcomer_only, settings, factory = sp[name]
            rounds, _, _ = grid_history(name, settings, allr[allr.system == name])
            print(name, [(r["round"], r["notes"], r["n_added"], len(r["missing"])) for r in rounds], flush=True)
            if rounds and rounds[-1]["missing"]:
                todo[name] = (rounds[-1]["missing"], newcomer_only, factory)
        if not todo:
            break
        for tier in TIERS:
            cfgs = configs(tier)
            for T, S in cfgs:
                full = len(S) == max(len(s) for t, s in cfgs if t == T)
                ctx = Ctx(tier, SPLIT, T, S)
                ye = ctx.y("eval")
                n_new = 0
                for name, (new, newcomer_only, factory) in todo.items():
                    if newcomer_only and not full:
                        continue
                    for st in new:
                        if (name, json.dumps(st), tier, T, "+".join(S)) in done:
                            continue
                        res = factory(st)(ctx, BUD)
                        for b in BUD:
                            p = res.get(b)
                            p = p[0] if isinstance(p, tuple) else p
                            rows.append(dict(system=name, setting=-1, params=json.dumps(st), tier=tier, T=T,
                                             S="+".join(S), b=b, auc=auc_fast(p, ye)))
                        n_new += 1
                if n_new:
                    tmp = out_path + f".tmp{os.getpid()}"
                    pd.DataFrame(rows).to_csv(tmp, index=False)
                    os.replace(tmp, out_path)
                    print(f"extend {tier} {T}<-{'+'.join(S)} {n_new} settings {time.time() - t0:.0f}s", flush=True)


def extended_selection(df, ext, sp):
    """Selection over the union of the nine original and the added settings, for every head-learning system."""
    out = {}
    for name, (_, _, settings, _) in sp.items():
        if (df.system == name).sum() == 0:
            continue
        d = pd.concat([df[df.system == name], ext[ext.system == name]]) if ext is not None else df[df.system == name]
        rounds, grid, pick = grid_history(name, settings, d)
        old = nine_setting_choice(df, name, settings)
        m = d.groupby("params").auc.mean()
        n_cfg = d.groupby("params").size()
        missing = [json.dumps(st) for r in rounds for st in r["missing"]]
        out[name] = dict(
            grid={k: sorted({st[k] for st in settings}) for k in settings[0]},
            rounds=rounds, extended_values={k: sorted({st[k] for st in grid}) for k in settings[0]},
            notes=rounds[0]["notes"] if rounds else {}, n_added=len(grid) - len(settings),
            missing_added_settings=missing,
            mean_auc={json.dumps(st): float(m[json.dumps(st)]) for st in grid if json.dumps(st) in m.index},
            rows_per_setting={json.dumps(st): int(n_cfg[json.dumps(st)]) for st in grid if json.dumps(st) in n_cfg.index},
            nine_setting_choice=old, nine_setting_auc=float(m[json.dumps(old)]),
            extended_choice=pick, extended_auc=float(m[json.dumps(pick)]),
            per_tier={t: float(d[(d.params == json.dumps(pick)) & (d.tier == t)].auc.mean()) for t in TIERS},
            changed=bool(pick != old and not missing))
    return out


def select():
    df = _base_rows()
    ext = _ext_rows()
    sp = specs()
    choices = {}
    lines = []
    for name, (_, _, settings, _) in sp.items():
        d = df[df.system == name]
        if d.empty:
            continue
        m = d.groupby("setting").auc.mean()
        best = int(m.idxmax())
        choices[name] = dict(setting=settings[best], mean_auc=float(m[best]),
                             grid={json.dumps(settings[i]): float(m[i]) for i in m.index},
                             per_tier={t: float(d[(d.setting == best) & (d.tier == t)].auc.mean()) for t in TIERS})
        lines.append((name, settings, best, m))
    nine = {k: dict(v["setting"]) for k, v in choices.items()}
    extsel = extended_selection(df, ext, sp) if ext is not None else {}
    allrows = pd.concat([df, ext]) if ext is not None else df
    for name, e in extsel.items():
        if e["changed"]:
            c = choices[name]
            c.update(setting=e["extended_choice"], mean_auc=e["extended_auc"], per_tier=e["per_tier"],
                     nine_setting_choice=e["nine_setting_choice"], nine_setting_auc=e["nine_setting_auc"],
                     selected_on="extended grid (results/tuning/split0_extended.json)")
            c["grid"] = dict(e["mean_auc"])
    # best published integration method at b = 20 (selected settings)
    cands = ["SNI-CIDS as published", "SNI-CIDS + local channels", "FedAvg + personal head",
             "HTL, all channels", "Pooled fine-tuning"]
    def b20(c, st):
        d = allrows[(allrows.system == c) & (allrows.params == json.dumps(st)) & (allrows.b == 20)]
        return dict(pooled=float(d.auc.mean()), **{t: float(d[d.tier == t].auc.mean()) for t in TIERS})
    at20 = {c: b20(c, choices[c]["setting"]) for c in cands if c in choices}
    best_pub = max(at20, key=lambda c: at20[c]["pooled"]) if at20 else None
    at20_nine = {c: b20(c, nine[c]) for c in cands if c in nine}
    best_pub_nine = max(at20_nine, key=lambda c: at20_nine[c]["pooled"]) if at20_nine else None
    # the primary comparisons P5 and P6 keep the method fixed on the nine-setting grids before the reporting splits
    # were analysed; the method that the same rule picks after the grid extension is recorded beside it (under a key
    # that exp_stats.best_published does not read) for the sensitivity analysis
    out = dict(protocol="mean AUC over b in {10,20,50,100,200}, split 0, tiers R and H pooled; nine settings "
                        "per head-learning system (Isolation Forest three); frozen settings of the systems whose "
                        "selection moved on the extended grids (split0_extended.json) are their extended-grid choices",
               choices=choices, best_published_at_b20=best_pub_nine, published_at_b20=at20_nine,
               best_published_per_tier={t: max(at20_nine, key=lambda c: at20_nine[c][t]) for t in TIERS}
               if at20_nine else {})
    if extsel:
        out["top_integration_method_at_b20_after_grid_extension"] = best_pub
        out["integration_methods_at_b20_after_grid_extension"] = at20
    with open(os.path.join(OUT, "split0_choices.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_table(lines, changed={k for k, e in extsel.items() if e["changed"]})
    if extsel:
        xout = dict(protocol="every head-learning system: one further value beyond every selected edge value, in the "
                             "grid's own progression (ratio of the two outermost values); pooled fine-tuning and DANN "
                             "fine-tuned, whose first-step picks were again at the corner, a second step from that "
                             "pick; a parameter at the bound of its domain is not extended; same selection rule "
                             "(mean AUC over b in {10,20,50,100,200}, split 0, tiers R and H pooled; the full "
                             "coalitions only for systems that do not depend on the coalition) on the union of the "
                             "original and the added settings",
                    systems=extsel, best_published_at_b20_nine_setting=best_pub_nine,
                    published_at_b20_nine_setting=at20_nine, best_published_at_b20_final=best_pub,
                    published_at_b20_final=at20)
        with open(os.path.join(OUT, "split0_extended.json"), "w") as f:
            json.dump(xout, f, indent=1)
        write_extended_table(extsel, best_pub_nine, best_pub, at20)
    print(json.dumps({k: v["setting"] for k, v in choices.items()}, indent=1))
    print("best published at b=20 (nine-setting grids, primary family):", best_pub_nine, json.dumps(at20_nine, indent=1))
    print("top integration method at b=20 after the grid extension:", best_pub, json.dumps(at20, indent=1))


def settings_index(sp, name, st):
    return [json.dumps(s) for s in sp[name][2]].index(json.dumps(st))


PRETTY = {"lam_x": r"$\lambda_x$", "lam_loc": r"$\lambda_{\mathrm{loc}}$", "lam_dir": r"$\lambda_{\mathrm{dir}}$",
          "lam": r"$\lambda$", "mult": "feature multiplier", "lam_s": r"$\lambda_s$", "ridge": "ridge",
          "hold_w": "hold-out weight", "n_add": "added trees", "lr": "learning rate", "depth": "depth",
          "trees": "trees", "max_samples": "max. samples", "w_probe": "probe-loss weight", "epochs": "epochs",
          "shrink": "shrinkage"}


def _fmt(v):
    return f"{v:g}"


def _st(st):
    return ", ".join(f"{PRETTY[k]} $= {_fmt(v)}$" for k, v in st.items())


def _added_txt(e):
    parts = []
    for r in e["rounds"]:
        adds = [f"{PRETTY[k]} {n.split(': ')[1].replace(' added', '')}" for k, n in r["notes"].items() if "added" in n]
        if adds:
            parts.append((f"step {r['round']}: " if len(e["rounds"]) > 1 else "") + ", ".join(adds))
    if not parts:
        why = {k: ("domain bound" if "domain" in n else "interior") for k, n in e["notes"].items()}
        return "none (" + "; ".join(f"{PRETTY[k]} {v}" for k, v in why.items()) + ")"
    return "; ".join(parts)


def write_extended_table(extsel, best_nine, best_final, at20):
    rows = []
    ties = [n for n, e in extsel.items() if e["changed"] and e["extended_auc"] - e["nine_setting_auc"] < 0.001]
    ties = ["the " + {"Matched control (all channels, no polarity)": "matched control"}.get(n, n[0].lower() + n[1:])
            for n in ties]
    for name, e in extsel.items():
        grid = r" $\times$ ".join(PRETTY[k] + r" $\{" + ", ".join(_fmt(v) for v in vs) + r"\}$"
                                  for k, vs in e["grid"].items())
        gain = e["extended_auc"] - e["nine_setting_auc"]
        rows.append(f"{name} & {grid} & {_added_txt(e)} & {e['n_added']} & {_st(e['nine_setting_choice'])} "
                    f"({e['nine_setting_auc']:.3f}) & {_st(e['extended_choice'])} ({e['extended_auc']:.3f}) & "
                    f"{gain:+.4f} & {'yes' if e['changed'] else 'no'} \\\\")
    if best_final == best_nine:
        pub = (f"The integration method with the highest mean AUC at $b=20$ on split 0 remains {best_final} "
               f"({at20[best_final]['pooled']:.3f}).")
    else:
        pub = (f"With the extended-grid settings the integration method with the highest mean AUC at $b=20$ on "
               f"split 0 is {best_final} ({at20[best_final]['pooled']:.3f}), whereas on the nine-setting grids it was "
               f"{best_nine}, the method of the primary comparisons P5 and P6.")
    tex = (r"% source: script experiments/tune_split0.py select" "\n" r"\begin{table*}[t]" "\n" r"\centering\scriptsize" "\n"
           r"\setlength{\tabcolsep}{3pt}" "\n"
           r"\caption{Tuning grids extended beyond their selected edge (split 0, tiers R and H pooled, mean AUC over "
           r"$b\in\{10,20,50,100,200\}$, as for the original grids). For every head-learning system, each parameter "
           r"whose selected value was the smallest or largest value of its grid received one further value beyond "
           r"that edge, in the grid's own progression (ratio of its two outermost values); pooled fine-tuning and DANN "
           r"fine-tuned, whose first-step picks were again at the corner of their grids, received a second step. The "
           r"hold-out weight of SNI-CIDS cannot fall below zero, its lower bound; the matched control, whose first-step "
           r"pick was again at the edge of $\lambda$, received a second step as well. The nine original settings of "
           r"the newcomer-only head were rerun after its Isolation Forest fallback for one-class probes was added; for "
           r"every other system a spot check recomputed one or two of its nine original settings on a subset of "
           r"split-0 configurations with the current software (1,220 rows in results/tuning/check\_original\_rows.csv) "
           r"and reproduced the stored rows, so the other original settings were not rerun. The selection rule was "
           r"applied to the union; a changed pick "
           r"is the frozen setting of every reported result. Gain: extended minus original pick, split-0 mean AUC"
           + (("; the changes for " + " and ".join(ties) + " are ties (gain below 0.001). ") if ties else ". ")
           + pub +
           r"}\label{tab:tuning_extended}" "\n"
           r"\begin{tabular}{p{2.2cm}p{3.3cm}p{2.7cm}cp{2.5cm}p{2.5cm}cc}" "\n" r"\toprule" "\n"
           r"System & Original grid & Values added & Settings added & Original pick (AUC) & Extended-grid pick (AUC) & "
           r"Gain & Changed \\" "\n" r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
           r"\end{table*}" "\n")
    with open(os.path.join(HERE, "paper", "tables", "tab_tuning_extended.tex"), "w") as f:
        f.write(tex)


def write_table(lines, changed=()):
    os.makedirs(os.path.join(HERE, "paper", "tables"), exist_ok=True)
    rows = []
    for name, settings, best, m in lines:
        keys = list(settings[0])
        vals = [sorted({s[k] for s in settings}) for k in keys]
        grid_txt = r" $\times$ ".join(PRETTY[k] + r" $\in\{" + ", ".join(_fmt(v) for v in vs) + r"\}$" for k, vs in zip(keys, vals))
        edge = lambda k: len(vals[keys.index(k)]) > 2 and settings[best][k] in (vals[keys.index(k)][0], vals[keys.index(k)][-1])  # noqa: E731
        chosen = ", ".join(f"{PRETTY[k]} $= {_fmt(settings[best][k])}$" + (r"$^\dagger$" if edge(k) else "") for k in keys)
        mark = r"$^\ddagger$" if name in changed else ""
        rows.append(f"{name}{mark} & {grid_txt} & {chosen} & {m[best]:.3f} & {m.min():.3f}--{m.max():.3f} \\\\")
    tex = (r"% source: script experiments/tune_split0.py select" "\n" r"\begin{table*}[t]" "\n" r"\centering\footnotesize" "\n"
           r"\caption{Equal tuning protocol. Each head-learning system received the settings listed (nine; three for "
           r"the Isolation Forest), and the setting with the highest mean AUC over $b\in\{10,20,50,100,200\}$ on split 0 "
           r"of tiers R and H pooled was frozen for every data variant and reporting split. The last two columns give the "
           r"selected mean AUC on split 0 and its range over the grid; $^\dagger$ marks a selected value at the edge of its grid."
           + (r" $^\ddagger$ marks a system whose frozen setting is the choice on its extended grid "
              r"(Table~\ref{tab:tuning_extended})." if changed else "") + r"}\label{tab:tuning}" "\n"
           r"\begin{tabular}{p{3.3cm}p{5.6cm}p{3.6cm}cc}" "\n" r"\toprule" "\n"
           r"System & Settings & Selected & AUC & Range \\" "\n" r"\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table*}" "\n")
    with open(os.path.join(HERE, "paper", "tables", "tab_tuning.tex"), "w") as f:
        f.write(tex)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    elif sys.argv[1] == "rerun_original":
        rerun_original(sys.argv[2])
    elif sys.argv[1] == "check_original":
        check_original(sys.argv[2:] or None)
    elif sys.argv[1] == "extend":
        args = sys.argv[2:]
        tag = ""
        if args and args[0].startswith("--tag="):
            tag, args = args[0].split("=", 1)[1], args[1:]
        run_extend(args or list(specs()), tag)
    else:
        select()
