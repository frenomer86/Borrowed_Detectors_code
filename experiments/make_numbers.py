"""Generate paper/numbers.tex: one LaTeX macro for every number the prose quotes .

Every macro is recomputed from the results store, a results file (results/q1 ... q5, stats, tuning), the
scorer cache or data/MANIFEST.json; paper/numbers.json records how each value was obtained so that
experiments/check_consistency.py can recompute and compare it.  Macro names use letters only.

Store macros (reported splits 1-4; split 0 is the tuning split)
  \\<System><Metric><Tier><Budget>          plain mean over (split, newcomer, coalition) cells
  \\Diff<A>Vs<B><Metric><Tier><Budget>      paired mean difference A - B (signed)
  \\Diff<A>Vs<B><Metric><Tier><Budget>Lo/Hi two-sided 95% t interval over the newcomer cluster means (df = n - 1;
                                          'n/a' below three clusters), src/stats.py; for the joint-head and
                                          published-method contrasts against the newcomer-only head and for the
                                          certified versus sign-constrained joint head
  System: CamelCase of the canonical name ('VANE' -> Certified joint head, 'VANE sign-constrained' ->
  Sign-constrained joint head, 'Local only' -> Local tree only, 'VANE <ablation>' -> 'Certified joint head
  <ablation>'; '-x' -> 'NoX', '+' -> 'Plus'), e.g. CertifiedJointHead, NewcomerOnlyHead, SniCidsAsPublished.
  Metric: Auc, Ap, Fone, Ece, and Tpr... for the low-FPR columns when the grid has them.
  Tier: R, Rnf, H, Rc, Hc, Rt, Heart, Both (= R and H, descriptive).  Budget: zero ... fivehundred, fivethousand.
File macros
  Q1 inversion counts and stability (results/q1/inversion_counts.csv, rnf_vanish.csv, trainsize_summary.csv,
  attribution_summary.csv), primary family (results/stats/primary.csv: \\PrimaryPone... \\PrimaryPsix...),
  value of borrowing (results/stats/borrowing.csv: \\Borrow<System><Tier><Budget>[Lo|Hi]), the best published
  integration method fixed on split 0 (results/tuning/split0_choices.json: \\BestPublished), and any request in
  paper/numbers_requests.json ([{"name", "path", "where", "col", "agg", "digits", "scale", "signed"}]).
  Further text (extra_file_macros): single cells and plain aggregations of the Q1-Q5, deploy, data, stats and coverage
  files, and macros from the summaries in results/derived written by experiments/derive_summaries.py (run it
  first): feature reversals, retraining inversions, K2,2 tree/singular-vector checks, censoring-aware sign costs,
  held-out family counts, threat maxima and grid-edge counts.  Label costs and file sizes print with thousands
  separators (spec 'sep').
Cache and manifest macros: inversion counts from the scorer cache (\\InvCount<Tier> ...), the most inverted
  pair by mean over the reported splits with its split range (\\MinMeanZeroShot<Tier>, ...Lo, ...Hi, ...Pair),
  dataset sizes and role sizes for every tier in the manifest.

usage: python3 experiments/make_numbers.py
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from store import (REPORT_SPLITS, cluster_means, cluster_t, fmt_value, load_store, load_table,  # noqa: E402
                   metric_columns, paired, query, recompute, recompute_file)

try:
    from scorers import CORPORA as _CORP, DATA_DIR as _DD
    from scorers import peers as _peers
except Exception:  # pragma: no cover
    _CORP, _DD = {}, {}
    _peers = None
CORPORA = {t: list(v) for t, v in _CORP.items()}
for _t, _b in (("R", None), ("H", None)):
    CORPORA.setdefault(_t, {"R": ["UNSW", "BOT", "TON", "C18"], "H": ["NSL", "UNSW", "TON", "C17"]}[_t])
for _t, _b in (("Rnf", "R"), ("Rc", "R"), ("Hc", "H"), ("Rt", "R")):
    CORPORA.setdefault(_t, CORPORA[_b])
DATA_DIR = dict(_DD)
TIER_ORDER = ["R", "Rnf", "H", "Rc", "Hc", "Rt", "heart"]
MAIN_TIERS = ["R", "Rnf", "H"]
TIER_WORD = {"R": "R", "Rnf": "Rnf", "H": "H", "Rc": "Rc", "Hc": "Hc", "Rt": "Rt", "heart": "Heart", "Both": "Both"}
BOTH = ["R", "H"]   # descriptive pool of the two intrusion tiers; variants and the heart check are never pooled
BUDGET_WORD = {0: "zero", 10: "ten", 20: "twenty", 50: "fifty", 100: "hundred", 200: "twohundred",
               500: "fivehundred", 5000: "fivethousand"}
METRIC_WORD = {"auc": "Auc", "ap": "Ap", "f1": "Fone", "ece": "Ece"}
NUM_WORD = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
            9: "nine"}
CANON = {"VANE": "Certified joint head", "VANE sign-constrained": "Sign-constrained joint head",
         "Local only": "Local tree only"}
NEWCOMER = "Newcomer-only head"
JOINT = ["Certified joint head", "Sign-constrained joint head", "Matched control", "HTL, all channels",
         "SNI-CIDS as published", "SNI-CIDS + local channels", "Pooled fine-tuning", "DANN fine-tuned",
         "FedAvg + personal head", "HTL (biased reg.)", "Cross-fitted stack, no polarity", "Isolation Forest",
         "Local tree only"]
LEARNER = {"gbt": "tree ensemble", "mlp": "perceptron"}
CNAME = {"UNSW": "Unsw", "BOT": "Bot", "TON": "Ton", "C18": "Cseighteen", "C17": "Cseventeen", "NSL": "Nsl"}


def canonical(system):
    if system in CANON:
        return CANON[system]
    if system.startswith("VANE "):
        return "Certified joint head " + system[len("VANE "):]
    return system


def macro_name(system: str) -> str:
    """'Certified joint head -sync' -> 'CertifiedJointHeadNoSync'; 'HTL, all channels' -> 'HtlAllChannels'."""
    s = system.replace("+", " plus ").replace("-AUC", " auc").replace("F1", "Fone")
    s = re.sub(r"(^|\s)-(\w)", lambda m: m.group(1) + "no " + m.group(2), s)
    s = re.sub(r"\d", lambda m: " " + NUM_WORD[int(m.group(0))] + " ", s)
    words = re.findall(r"[A-Za-z]+", s)
    return "".join(w[0].upper() + w[1:].lower() for w in words)


TPR1 = ("tpr1", "tpr_1", "tpr_fpr1", "tpr_fpr_1", "tpr_at_fpr1", "tpr@1", "tpr_fpr0.01", "tpr_fpr001", "tpr100")
TPR01 = ("tpr01", "tpr_01", "tpr_fpr01", "tpr_fpr_01", "tpr_at_fpr01", "tpr@0.1", "tpr_fpr0.001", "tpr1000")


def metric_word(col):
    """auc -> Auc; TPR at FPR 1% -> TprOnePct; TPR at FPR 0.1% -> TprPointOnePct (column names as in exp_stats)."""
    if col in METRIC_WORD:
        return METRIC_WORD[col]
    if col in TPR1:
        return "TprOnePct"
    if col in TPR01:
        return "TprPointOnePct"
    # tpr columns, e.g. tpr_fpr1 -> TprFprone, tpr_fpr01 -> TprFprzeroone, tpr_at_0.1 -> TprAtzeropointone
    s = col.replace(".", " point ")
    s = re.sub(r"\d", lambda m: " " + NUM_WORD[int(m.group(0))] + " ", s)
    words = re.findall(r"[A-Za-z]+", s)
    return words[0].capitalize() + "".join(w.capitalize() if i < 2 else w for i, w in enumerate(words[1:], 1))


def letters(s):
    s = re.sub(r"\d", lambda m: NUM_WORD[int(m.group(0))], str(s))
    return "".join(w[0].upper() + w[1:].lower() for w in re.findall(r"[A-Za-z]+", s))


def fmt_int(n):
    return f"{int(n):,}"


class Macros:
    def __init__(self):
        self.items = {}

    def add(self, name, text, kind, spec=None):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        if name in self.items and self.items[name]["text"] != str(text):
            raise ValueError(f"macro {name} defined twice with different values ({self.items[name]['text']} vs {text})")
        self.items[name] = dict(text=str(text), kind=kind, spec=spec or {})

    def write(self, tex_path, json_path):
        lines = ["% source: script experiments/make_numbers.py (macros: numbers.json)",
                 f"% reported splits: {list(REPORT_SPLITS)}; split 0 is the tuning split; do not edit by hand"]
        for k in sorted(self.items):
            t = self.items[k]["text"].replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")
            lines.append(f"\\newcommand{{\\{k}}}{{{t}}}")
        from release import write_text
        write_text(tex_path, "\n".join(lines) + "\n")
        write_text(json_path, json.dumps(self.items, indent=1, sort_keys=True, default=str))


# ------------------------------------------------------------------ store-based numbers
def systems_map(df):
    """canonical name -> store name; a canonical name present in the store wins over its alias."""
    out = {}
    for s in sorted(df["system"].unique()):
        c = canonical(s)
        if c in out and out[c] == c:
            continue
        if c == s or c not in out:
            out[c] = s
    return out


def tiers_in(df):
    return [t for t in TIER_ORDER if t in set(df["tier"])]


def store_macros(M: Macros, df):
    rep = df[df["split"].isin(REPORT_SPLITS)]
    smap = systems_map(rep)
    tiers = tiers_in(rep)
    mets = metric_columns(rep)
    for canon, sname in smap.items():
        base = macro_name(canon)
        for tier in tiers + (["Both"] if all(t in tiers for t in BOTH) else []):
            tq = BOTH if tier == "Both" else tier
            tm = mets if tier in MAIN_TIERS else [m for m in mets if m not in ("f1", "ece", "brier")]
            if tier == "Both":
                tm = [m for m in mets if m in ("auc", "ap")]
            for b, bw in BUDGET_WORD.items():
                d = query(rep, tier=tq, system=sname, b=b)
                if not len(d):
                    continue
                for metric in tm:
                    if metric == "brier" or d[metric].isna().all():
                        continue
                    v = float(d[metric].mean())
                    spec = dict(metric=metric, agg="mean", digits=3,
                                query=dict(tier=tq, system=sname, b=b, splits=list(REPORT_SPLITS)), n=int(len(d)))
                    M.add(f"{base}{metric_word(metric)}{TIER_WORD[tier]}{bw}", fmt_value(v, 3), "store", spec)
    contrasts(M, rep, smap, tiers)
    for tier in [t for t in tiers if t != "heart"]:
        cj = smap.get("Certified joint head")
        if not cj:
            continue
        d = query(rep, tier=tier, system=cj, b=0)
        d = d[d["k"] >= 2]
        if len(d) and "certified" in d and d["certified"].notna().any():
            M.add(f"CertRate{TIER_WORD[tier]}", fmt_value(100 * float(d["certified"].mean()), 0), "store",
                  dict(metric="certified", agg="mean_pct", digits=0,
                       query=dict(tier=tier, system=cj, b=0, kmin=2, splits=list(REPORT_SPLITS))))
        if len(d) and "phi" in d and d["phi"].notna().any():
            M.add(f"MeanPhi{TIER_WORD[tier]}", fmt_value(float(d["phi"].mean()), 2), "store",
                  dict(metric="phi", agg="mean", digits=2,
                       query=dict(tier=tier, system=cj, b=0, kmin=2, splits=list(REPORT_SPLITS))))


def _diff_macros(M, rep, smap, a, o, tier, metrics, with_ci):
    sa, so = smap.get(a), smap.get(o)
    if not sa or not so:
        return
    tq = BOTH if tier == "Both" else tier
    for b, bw in BUDGET_WORD.items():
        if b == 5000:
            continue
        for metric in metrics:
            m = paired(rep, sa, so, metric, tier=tq, b=b)
            if not len(m) or m[metric].isna().all():
                continue
            name = f"Diff{macro_name(a)}Vs{macro_name(o)}{metric_word(metric)}{TIER_WORD[tier]}{bw}"
            q = dict(tier=tq, system=sa, other=so, b=b, splits=list(REPORT_SPLITS))
            M.add(name, fmt_value(float(m[metric].mean()), 3, signed=True), "store",
                  dict(metric=metric, agg="paired_diff", digits=3, signed=True, query=q, n=int(len(m))))
            if with_ci and tier != "Both":
                r = cluster_t(cluster_means(m, metric).values)
                for suf, key, agg in (("Lo", "lo", "cluster_t_lo"), ("Hi", "hi", "cluster_t_hi")):
                    M.add(name + suf, fmt_value(r[key], 3, signed=True), "store",
                          dict(metric=metric, agg=agg, digits=3, signed=True, query=q, n_clusters=r["n"]))


def contrasts(M, rep, smap, tiers):
    mets = [m for m in metric_columns(rep) if m == "auc" or m.startswith("tpr")]
    ints = [t for t in tiers if t != "heart"]
    for tier in ints + (["Both"] if all(t in ints for t in BOTH) else []):
        # every joint head (and the published integration methods) against the newcomer-only head, with t intervals
        for a in JOINT:
            if a != NEWCOMER:
                _diff_macros(M, rep, smap, a, NEWCOMER, tier, mets, with_ci=True)
        _diff_macros(M, rep, smap, "Certified joint head", "Sign-constrained joint head", tier, mets, with_ci=True)
        # certified joint head against every other system, AUC means only
        for other in smap:
            if other not in ("Certified joint head", "Sign-constrained joint head", NEWCOMER):
                _diff_macros(M, rep, smap, "Certified joint head", other, tier, ["auc"], with_ci=False)


# ------------------------------------------------------------------ results-file macros
def file_macro(M, name, path, where, col, agg="value", digits=3, scale=1.0, signed=False, sep=False):
    p = os.path.join(ROOT, path)
    if not os.path.exists(p):
        return False
    try:
        v = recompute_file(path, where, col, agg) * scale
    except (KeyError, ValueError):
        return False
    if not np.isfinite(v):
        return False
    spec = dict(path=path, where=where, col=col, agg=agg, digits=digits, scale=scale, signed=signed)
    if sep:
        spec["sep"] = True
    M.add(name, fmt_value(v, digits, signed=signed, sep=sep), "file", spec)
    return True


def _table(path):
    """Results table or None when missing, empty or unreadable (a producer may still be writing it)."""
    p = os.path.join(ROOT, path)
    if not os.path.exists(p):
        return None
    try:
        d = load_table(path)
    except Exception as e:
        print(f"skip {path}: {type(e).__name__}")
        return None
    return d if len(d) else None


def file_macros(M: Macros):
    q1 = "results/q1/inversion_counts.csv"
    if _table(q1) is not None:
        for tier in _table(q1)["tier"].astype(str):
            tw = TIER_WORD.get(tier, letters(tier))
            w = {"tier": tier}
            file_macro(M, f"InvMean{tw}", q1, w, "inverted_mean", digits=1)
            file_macro(M, f"InvMin{tw}", q1, w, "inverted_min", digits=0)
            file_macro(M, f"InvMax{tw}", q1, w, "inverted_max", digits=0)
            file_macro(M, f"InvPairs{tw}", q1, w, "n_pairs", digits=0)
            file_macro(M, f"InvOnMean{tw}", q1, w, "pairs_inverted_on_mean", digits=0)
            file_macro(M, f"InvEverySplit{tw}", q1, w, "pairs_inverted_every_split", digits=0)
            file_macro(M, f"OrientChange{tw}", q1, w, "pairs_changing_orientation", digits=0)
            file_macro(M, f"OrientChangePct{tw}", q1, w, "share_changing", digits=0, scale=100)
            file_macro(M, f"MeanAucInverted{tw}", q1, w, "mean_auc_inverted_on_mean", digits=2)
            file_macro(M, f"MinPairMeanAuc{tw}", q1, w, "min_pair_mean_auc", digits=2)
    rv = "results/q1/rnf_vanish.csv"
    if _table(rv) is not None:
        for lvl in _table(rv)["level"].astype(str):
            lw = letters(lvl)
            for col, nm, dg, sc in (("n_inverted_R", "InvR", 0, 1), ("vanish_in_Rnf", "Vanish", 0, 1),
                                    ("share_vanish", "VanishPct", 0, 100), ("n_inverted_Rnf", "InvRnf", 0, 1),
                                    ("new_in_Rnf", "NewInRnf", 0, 1)):
                file_macro(M, f"Rnf{nm}{lw}", rv, {"level": lvl}, col, digits=dg, scale=sc)
    ts = "results/q1/trainsize_summary.csv"
    d = _table(ts)
    if d is not None:
        for a, b in zip(d["a"].astype(str), d["b"].astype(str)):
            nm = f"Retrain{letters(a)}Vs{letters(b)}"
            w = {"a": a, "b": b}
            file_macro(M, nm + "ChangePct", ts, w, "share_changes", digits=0, scale=100)
            file_macro(M, nm + "Changes", ts, w, "orientation_changes", digits=0)
            file_macro(M, nm + "Pairs", ts, w, "n_pair_splits", digits=0)
            file_macro(M, nm + "MeanAbsDiff", ts, w, "mean_abs_diff", digits=3)
    at = "results/q1/attribution_summary.csv"
    if _table(at) is not None:
        for tier in _table(at)["tier"].astype(str):
            tw = TIER_WORD.get(tier, letters(tier))
            file_macro(M, f"AttrFingerprintTopOnePct{tw}", at, {"tier": tier}, "share_fingerprint_top1", digits=0, scale=100)
            file_macro(M, f"AttrFingerprintTopThreePct{tw}", at, {"tier": tier}, "share_fingerprint_top3", digits=0, scale=100)
            file_macro(M, f"AttrInverted{tw}", at, {"tier": tier}, "n_inverted_detector_splits", digits=0)
    pr = "results/stats/primary.csv"
    d = _table(pr)
    if d is not None and "label" in d:
        for lab in d["label"].astype(str):
            m = re.fullmatch(r"P(\d)", lab)
            if not m:
                continue
            nm = "PrimaryP" + NUM_WORD[int(m.group(1))]
            w = {"label": lab}
            file_macro(M, nm + "Diff", pr, w, "mean", digits=3, signed=True)
            file_macro(M, nm + "Lo", pr, w, "lo95", digits=3, signed=True)
            file_macro(M, nm + "Hi", pr, w, "hi95", digits=3, signed=True)
            file_macro(M, nm + "P", pr, w, "p_one_sided", digits=3)
            file_macro(M, nm + "Pholm", pr, w, "p_holm", digits=3)
            file_macro(M, nm + "Clusters", pr, w, "n_clusters", digits=0)
            row = d[d["label"].astype(str) == lab].iloc[0]
            if isinstance(row.get("system"), str):
                M.add(nm + "System", row["system"], "file_text", dict(path=pr, where=w, col="system"))
    bo = "results/stats/borrowing.csv"
    d = _table(bo)
    if d is not None and {"tier", "system", "b", "mean"} <= set(d.columns):
        lo_c = "lo" if "lo" in d.columns else "lo95"
        hi_c = "hi" if "hi" in d.columns else "hi95"
        for (tier, system, b), g in d.groupby(["tier", "system", "b"]):
            if len(g) != 1 or int(b) not in BUDGET_WORD:
                continue
            nm = f"Borrow{macro_name(canonical(system))}{TIER_WORD.get(tier, letters(tier))}{BUDGET_WORD[int(b)]}"
            w = {"tier": tier, "system": system, "b": int(b)}
            file_macro(M, nm, bo, w, "mean", digits=3, signed=True)
            file_macro(M, nm + "Lo", bo, w, lo_c, digits=3, signed=True)
            file_macro(M, nm + "Hi", bo, w, hi_c, digits=3, signed=True)
    ch = os.path.join(ROOT, "results", "tuning", "split0_choices.json")
    if os.path.exists(ch):
        js = json.load(open(ch))
        if js.get("best_published_at_b20"):
            M.add("BestPublished", js["best_published_at_b20"], "file_text",
                  dict(path="results/tuning/split0_choices.json", keys=["best_published_at_b20"]))
    req = os.path.join(ROOT, "paper", "numbers_requests.json")
    if os.path.exists(req):
        for r in json.load(open(req)):
            ok = file_macro(M, r["name"], r["path"], r.get("where"), r["col"], agg=r.get("agg", "value"),
                            digits=r.get("digits", 3), scale=r.get("scale", 1.0), signed=r.get("signed", False))
            if not ok:
                print(f"request {r['name']} could not be computed from {r['path']}")


# ------------------------------------------------------------------ further text: file macros (results files and results/derived)
DERIVED = "results/derived"          # written by experiments/derive_summaries.py (run it first)
NEW = []                             # (section, name, meaning) of every macro added below
SPLITS = list(REPORT_SPLITS)
RATE_WORD = {"natural": "Nat", "0.01": "One"}
HEAD_LEARNERS = ["Certified joint head", "Sign-constrained joint head", "Matched control", "Newcomer-only head",
                 "SNI-CIDS as published", "Local tree only"]


def xm(M, section, name, meaning, path, where, col, agg="value", digits=3, scale=1.0, signed=False, sep=False):
    """file_macro that also records the section and the one-line meaning of the macro."""
    ok = file_macro(M, name, path, where, col, agg=agg, digits=digits, scale=scale, signed=signed, sep=sep)
    if ok:
        NEW.append((section, name, meaning))
    else:
        print(f"macro {name} could not be computed from {path} {where} {col} {agg}")
    return ok


def _xm_ci(M, section, name, meaning, path, where, cols, digits=3):
    """Estimate with its interval bounds (Lo, Hi), all signed."""
    est, lo, hi = cols
    xm(M, section, name, meaning, path, where, est, digits=digits, signed=True)
    xm(M, section, name + "Lo", "lower bound of the 95% interval of \\" + name, path, where, lo, digits=digits, signed=True)
    xm(M, section, name + "Hi", "upper bound of the 95% interval of \\" + name, path, where, hi, digits=digits, signed=True)


def extra_q1(M):
    S = "Q1"
    sp = "results/q1/feature_auc_spread.csv"
    for t in ("R", "H"):
        xm(M, S, f"FeatOpposite{t}", f"tier-{t} features whose univariate AUC (evaluation role, mean over splits 1-4 per "
           "capture) is above 0.5 on at least one capture and below 0.5 on another (count)", sp,
           {"tier": t, "opposite_orientations": True}, "feature", agg="count", digits=0)
        xm(M, S, f"FeatOppositeTotal{t}", f"number of tier-{t} features in that analysis", sp, {"tier": t}, "feature",
           agg="count", digits=0)
        xm(M, S, f"FeatStrongFlip{t}", f"tier-{t} features with split-mean univariate AUC above 0.6 on one capture and "
           "below 0.4 on another (count, splits 1-4)", f"{DERIVED}/q1_feature_flips.csv",
           {"tier": t, "statistic": "strong_flip"}, "value", agg="sum", digits=0)
    for feat, fw in (("MAX_TTL", "MaxTtl"), ("SERVER_TCP_FLAGS", "ServerFlags")):
        for c in CORPORA["R"]:
            xm(M, S, f"Feat{fw}{CNAME[c]}", f"univariate AUC of tier-R field {feat} on capture {c} (evaluation role, mean "
               "over splits 1-4)", sp, {"tier": "R", "feature": feat}, c, digits=3)
    at = "results/q1/attribution_top3.csv"
    for t in ("R", "Rnf"):
        xm(M, S, f"AttrMeanShiftTopOne{t}", f"mean, over the inverted detector-split cases of tier {t} (splits 1-4), of the "
           "reduction of |AUC - 0.5| when the leading feature is permuted on the evaluation flows", at, {"tier": t}, "d1",
           agg="mean", digits=2)
    ri = f"{DERIVED}/q1_retrain_inversions.csv"
    xm(M, S, "RetrainInvEveryVariantMin", "smallest number of inverted pair-split cases (of 48: 24 tier-R learner-newcomer "
       "pairs x splits 1-2) among the four retraining variants (two seeds at full size, two 5,000-flow subsamples)", ri,
       {"statistic": "n_inverted"}, "value", agg="min", digits=0)
    xm(M, S, "RetrainInvEveryVariantMax", "largest number of inverted pair-split cases among the same four variants", ri,
       {"statistic": "n_inverted"}, "value", agg="max", digits=0)


def extra_q2(M):
    S = "Q2"
    cd = "results/q2/cov_decomposition.csv"
    for t in MAIN_TIERS:
        w = {"tier": t, "cat": "cross-member"}
        xm(M, S, f"WithinShareCross{t}", f"within-class share of the absolute rank covariance, cross-member pairs, tier {t}, "
           "all pairs of splits 1-4 pooled", cd, w, "within_class_share", digits=2)
        xm(M, S, f"WithinShareCross{t}Lo", f"smallest per-split value of \\WithinShareCross{t} (range over splits 1-4, not "
           "an interval)", cd, w, "share_split_min", digits=2)
        xm(M, S, f"WithinShareCross{t}Hi", f"largest per-split value of \\WithinShareCross{t}", cd, w, "share_split_max",
           digits=2)
        for cat, cw in (("within-member", "WithinMember"), ("pooled-member", "PooledMember")):
            xm(M, S, f"WithinShare{cw}{t}", f"within-class share of the absolute rank covariance, {cat} pairs, tier {t}, "
               "splits 1-4 pooled", cd, {"tier": t, "cat": cat}, "within_class_share", digits=2)
        xm(M, S, f"SignAgreeCross{t}", f"share of cross-member pairs whose rank covariance has the sign of its class part, "
           f"tier {t}, splits 1-4", cd, w, "sign_agree", digits=2)
    ps = "results/q2/prevalence_summary.csv"
    for t in ("R", "Rnf"):
        for rate, rw in ((0.01, "Low"), (0.5, "High")):
            xm(M, S, f"PrevClassShare{rw}{t}", f"class share of the absolute cross-member covariance when the unlabeled "
               f"sample is resampled to attack rate {rate:g}, tier {t} (mean over newcomers, coalitions, splits 1-4 and "
               "resamples)", ps, {"tier": t, "rate": rate}, "class_share", digits=2)
            xm(M, S, f"PrevCos{rw}{t}", f"cosine between the synchronized vector and the oracle utilities at attack rate "
               f"{rate:g}, tier {t} (same averaging)", ps, {"tier": t, "rate": rate}, "cos", digits=2)
        xm(M, S, f"PrevCertRateMin{t}", f"smallest certification rate (percent of multi-member coalitions) over the six "
           f"resampled attack rates 0.01-0.5, tier {t}", ps, {"tier": t}, "certified", agg="min", digits=0, scale=100)
        xm(M, S, f"PrevCertRateMax{t}", f"largest certification rate (percent) over the same rates, tier {t}", ps,
           {"tier": t}, "certified", agg="max", digits=0, scale=100)
    cc = "results/q2/cov_configs.csv"
    for t in MAIN_TIERS:
        w = {"tier": t, "k": 2, "split": SPLITS}
        xm(M, S, f"CertCountTwo{t}", f"certified two-member coalitions, tier {t}, splits 1-4 (count over newcomer x "
           "coalition x split)", cc, w, "certified", agg="sum", digits=0)
        xm(M, S, f"CertCountTwoTotal{t}", f"two-member coalitions examined in tier {t}, splits 1-4", cc, w, "certified",
           agg="count", digits=0)
    w3 = {"k": 3, "split": SPLITS}
    xm(M, S, "CertCountThreeAll", "certified three-member coalitions, tiers R, Rnf and H together, splits 1-4", cc, w3,
       "certified", agg="sum", digits=0)
    xm(M, S, "CertCountThreeTotalAll", "three-member coalitions examined, tiers R, Rnf and H together, splits 1-4", cc, w3,
       "certified", agg="count", digits=0)
    for k, kw in ((2, "Two"), (3, "Three")):
        xm(M, S, f"TetradRelMedian{kw}", f"median relative tetrad size over the {kw.lower()}-member coalitions of tiers R, "
           "Rnf and H, splits 1-4 (certification requires <= 0.25)", cc, {"k": k, "split": SPLITS}, "tetrad_rel",
           agg="median", digits=2)
    kk = "results/q2/k22_check.csv"
    xm(M, S, "PhiTwoMedian", "median K2,2 fit index phi = s1^2/(s1^2+s2^2) over the two-member coalitions of tiers R, Rnf "
       "and H, splits 1-4", kk, {"split": SPLITS}, "phi_svd", agg="median", digits=3)
    xm(M, S, "PhiTwoMin", "smallest K2,2 fit index over the same coalitions", kk, {"split": SPLITS}, "phi_svd", agg="min",
       digits=2)
    xm(M, S, "PhiTwoMax", "largest K2,2 fit index over the same coalitions", kk, {"split": SPLITS}, "phi_svd", agg="max",
       digits=3)
    pn = "results/q2/phi_null.csv"
    for k, kw, dg in ((2, "Two", 3), (3, "Three", 2)):
        xm(M, S, f"PhiNullMedian{kw}", f"mean, over the {kw.lower()}-member coalitions of tiers R, Rnf and H (splits 1-4), "
           "of the median fit index under the permutation null (100 permutations of member blocks)", pn,
           {"k": k, "split": SPLITS}, "null_median", agg="mean", digits=dg)
        xm(M, S, f"PhiObsMean{kw}", f"mean observed fit index (spanning-tree signs) over the same {kw.lower()}-member "
           "coalitions, the value the permutation null is compared with", pn, {"k": k, "split": SPLITS}, "phi_obs",
           agg="mean", digits=dg)
    kd = f"{DERIVED}/q2_k22_tree_svd.csv"
    xm(M, S, "KtwoTreeSvdDisagree", "two-member coalitions (tiers R, Rnf, H; splits 1-4) whose spanning-tree signs give a "
       "fit index below the singular-vector value by more than 1e-9 (count)", kd,
       {"statistic": "tree_svd_disagree", "split": SPLITS}, "value", agg="sum", digits=0)
    xm(M, S, "KtwoCoalitions", "two-member coalitions in that comparison (tiers R, Rnf, H; splits 1-4)", kd,
       {"statistic": "tree_svd_disagree", "split": SPLITS}, "value", agg="count", digits=0)
    xm(M, S, "KtwoTreeSvdMaxDrop", "largest difference phi_svd - phi_raw over the same coalitions", kd,
       {"statistic": "phi_drop", "split": SPLITS}, "value", agg="max", digits=2)
    for cert, cw in ((True, "Certified"), (False, "Uncertified")):
        w = {"certified": cert, "split": SPLITS}
        xm(M, S, f"Cos{cw}", f"mean cosine between the synchronized vector and the oracle utilities over {cw.lower()} "
           "multi-member coalitions (tiers R, Rnf, H pooled; unit = coalition-split; splits 1-4)", cc, w, "cos",
           agg="mean", digits=2)
        xm(M, S, f"AucSync{cw}", f"mean evaluation AUC of the synchronized score with the oracle global sign over "
           f"{cw.lower()} multi-member coalitions (same pooling)", cc, w, "auc_sync_oracle_sign", agg="mean", digits=3)
    zo = "results/q2/zero_label_overall.csv"
    for score, sw in (("Native fusion", "Native"), ("SUMMA", "Summa"), ("Pooled", "Pooled"), ("Isolation forest", "If")):
        for t in MAIN_TIERS:
            unit = ("newcomer-split cases (16)" if sw == "If" else
                    "newcomer x coalition x split cases (112; all seven coalitions of each newcomer)")
            xm(M, S, f"ZeroInvShare{sw}{t}", f"share of {unit} in which the zero-label {score} score has AUC < 0.5, tier "
               f"{t}, splits 1-4", zo, {"tier": t, "score": score}, "share_inverted", digits=2)
    zs = "results/q2/zero_label_summary.csv"
    for t in ("R", "H"):
        for c in CORPORA[t]:
            xm(M, S, f"ZeroIfAuc{CNAME[c]}{t}", f"AUC of the newcomer's Isolation Forest (anomalous = attack) on newcomer {c}, "
               f"tier {t}, mean over splits 1-4", zs, {"tier": t, "score": "Isolation forest", "newcomer": c}, "mean_auc",
               digits=2)
    fs = "results/q2/factorial_summary.csv"
    dirs = {"equal": "Equal", "prior": "Prior", "SML": "Sml", "SUMMA": "Summa", "sync": "Sync", "oracle": "Util"}
    dname = {"equal": "equal weights", "prior": "coalition prior", "SML": "SML", "SUMMA": "SUMMA",
             "sync": "synchronized direction", "oracle": "oracle utilities as weights"}
    signs = {"anchor": ("Anchor", "global sign from the unlabeled majority anchor"),
             "oracle": ("Oracle", "oracle global sign"), "probe10": ("Probeten", "global sign from a 10-flow random probe")}
    for t in MAIN_TIERS:
        for d, dw in dirs.items():
            w = {"tier": t, "direction": d, "perscorer": "as_is", "sign": "anchor"}
            xm(M, S, f"FactAnchorCorrect{dw}{t}", f"share of multi-member coalitions (splits 1-4) in which the majority "
               f"anchor picks the correct global sign for direction '{dname[d]}', tier {t}", fs, w, "anchor_correct",
               digits=2)
            for sg, (sw, sdesc) in signs.items():
                xm(M, S, f"FactAuc{dw}{sw}{t}", f"factorial AUC, direction '{dname[d]}' with detectors as shipped and "
                   f"{sdesc}, tier {t} (mean of the four newcomer cluster means, splits 1-4)", fs,
                   {"tier": t, "direction": d, "perscorer": "as_is", "sign": sg}, "auc", digits=3)
        w = {"tier": t, "perscorer": "as_is", "sign": "anchor"}
        xm(M, S, f"FactAnchorCorrectMin{t}", f"smallest \\FactAnchorCorrect... over the six directions, tier {t}", fs, w,
           "anchor_correct", agg="min", digits=2)
        xm(M, S, f"FactAnchorCorrectMax{t}", f"largest \\FactAnchorCorrect... over the six directions, tier {t}", fs, w,
           "anchor_correct", agg="max", digits=2)
        xm(M, S, f"FactAucOrientedEqualOracle{t}", "factorial AUC, equal weights with every detector oriented by an "
           f"oracle and the oracle global sign, tier {t} (cluster-mean convention)", fs,
           {"tier": t, "direction": "equal", "perscorer": "oracle_signs", "sign": "oracle"}, "auc", digits=3)


def extra_q3(M):
    S = "Q3"
    bc = f"{DERIVED}/q3_bound_comparison.csv"
    for stat, nm, mean, dg in (("n_uncensored", "SignBoundUncensored", "inverted member detectors (cases, splits 1-4, both "
                                "rates) oriented within the probe pool", 0),
                               ("n_below_line", "SignBoundBelowLine", "of these, cases whose measured b95 lies below the "
                                "dashed line 3 log(1/(4 eps))/(128 p u^2) of fig_sign_cost", 0),
                               ("n_with_b_lower", "SignBoundWithBlower", "uncensored cases for which the per-detector "
                                "two-point bound b_lower is defined", 0),
                               ("n_b_lower_above_b95", "SignBoundBlowerAbove", "of those, cases whose per-detector "
                                "two-point bound b_lower exceeds the measured b95", 0),
                               ("pct_b_lower_above_b95", "SignBoundBlowerAbovePct", "percentage of those cases whose "
                                "per-detector two-point bound b_lower exceeds the measured b95", 0)):
        xm(M, S, nm, mean, bc, {"statistic": stat}, "value", digits=dg)
    sc = f"{DERIVED}/q3_sign_cost_summary.csv"
    for t in MAIN_TIERS:
        for rate, rw in RATE_WORD.items():
            rd = "natural prevalence" if rate == "natural" else "attack rate 0.01"
            w = {"tier": t, "rate": rate, "kind": "inverted detector"}
            xm(M, S, f"SignCostMedian{t}{rw}", f"median labels (b95) to orient an inverted member detector correctly in "
               f">= 95% of 200 random probe orders, tier {t}, {rd}; unit = detector-newcomer-split case, splits 1-4; "
               "censored detectors count as needing more than the probe pool", sc, dict(w, statistic="median_b95"),
               "value", digits=0, sep=True)
            xm(M, S, f"SignCostIqrLo{t}{rw}", f"25th percentile of the same b95 distribution, tier {t}, {rd}", sc,
               dict(w, statistic="q25_b95"), "value", digits=0, sep=True)
            xm(M, S, f"SignCostIqrHi{t}{rw}", f"75th percentile of the same b95 distribution, tier {t}, {rd}", sc,
               dict(w, statistic="q75_b95"), "value", digits=0, sep=True)
            xm(M, S, f"SignCostCensored{t}{rw}", f"inverted detectors (cases) not reliably oriented before the full probe "
               f"pool (b95 missing or equal to the pool), tier {t}, {rd}", sc, dict(w, statistic="n_censored"), "value",
               digits=0)
            xm(M, S, f"SignCostDetectors{t}{rw}", f"inverted detector cases measured, tier {t}, {rd}", sc,
               dict(w, statistic="n"), "value", digits=0)
            wa = {"tier": t, "rate": rate, "kind": "all signs"}
            xm(M, S, f"SignCostAllMedian{t}{rw}", f"median labels (b95) to orient all member detectors with |u| >= 0.02 of the "
               f"full coalition at once, tier {t}, {rd}; unit = newcomer-split (16 per cell); censored coalitions count as "
               "needing more than the pool", sc, dict(wa, statistic="median_b95"), "value", digits=0, sep=True)
            xm(M, S, f"SignCostAllCensored{t}{rw}", f"full coalitions (of 16) whose joint orientation was not reached "
               f"within the pool, tier {t}, {rd}", sc, dict(wa, statistic="n_censored"), "value", digits=0)
    for rate, rw in RATE_WORD.items():
        rd = "natural prevalence" if rate == "natural" else "attack rate 0.01"
        w = {"tier": "all", "rate": rate, "kind": "inverted detector"}
        xm(M, S, f"SignCostUpperRatio{rw}", f"median ratio of the upper bound 2 log(4/eps)/(p u^2) to the measured b95, "
           f"uncensored inverted detectors of tiers R, Rnf and H pooled, {rd}", sc,
           dict(w, statistic="median_upper_over_b95"), "value", digits=0)
        xm(M, S, f"SignCostLowerRatio{rw}", f"median ratio of the measured b95 to the two-point lower bound, uncensored "
           f"inverted detectors with a defined lower bound, tiers pooled, {rd}", sc,
           dict(w, statistic="median_b95_over_lower"), "value", digits=0)
    w = {"tier": MAIN_TIERS, "kind": "inverted detector", "statistic": "median_b95_over_lower"}
    xm(M, S, "SignCostLowerRatioMin", "smallest per-tier median of b95 / lower bound over the six tier x rate cells (R, Rnf, "
       "H; natural, 0.01)", sc, w, "value", agg="min", digits=0)
    xm(M, S, "SignCostLowerRatioMax", "largest per-tier median of b95 / lower bound over the same six cells", sc, w, "value",
       agg="max", digits=0)
    rr = f"{DERIVED}/q5_retrain_resign_summary.csv"
    for tr, tw, desc in (("reseed, full size", "Seed", "a new training seed at full size"),
                         ("full size -> 5,000 flows", "Size", "a 5,000-flow subsample instead of the full training role"),
                         ("new 5,000-flow sample", "Sample", "a new 5,000-flow subsample")):
        w = {"tier": "R", "transition": tr}
        xm(M, S, f"RetrainResignMedian{tw}", f"median labels (b95) to re-orient a tier-R member detector whose orientation "
           f"changed after retraining with {desc} (splits 1-2; censored cases count as needing more than the pool)", rr,
           dict(w, statistic="median_b95"), "value", digits=0, sep=True)
        xm(M, S, f"RetrainResignCensored{tw}", f"of those changed detectors, cases not re-oriented within the probe pool "
           f"({desc})", rr, dict(w, statistic="n_censored"), "value", digits=0)


def extra_q4(M):
    S = "Q4"
    ha = "results/q4/summary_heldout_auc.csv"
    for sysn in ("Newcomer-only head", "Certified joint head", "SNI-CIDS as published", "Native fusion"):
        for b in (20, 50, 200):
            xm(M, S, f"HeldAuc{macro_name(sysn)}R{BUDGET_WORD[b]}", f"AUC of {sysn} on the benign flows and a held-out "
               f"attack family absent from the probe, full coalitions, tier R, b = {b} (mean over newcomer-split units, "
               "splits 1-4)", ha, {"tier": "R", "system": sysn, "coal": "full"}, str(b), digits=3)
    hc = "results/q4/summary_heldout_contrasts.csv"
    for t in MAIN_TIERS:
        for b in (20, 50, 200):
            _xm_ci(M, S, f"HeldSeenDiff{t}{BUDGET_WORD[b]}", f"held-out-family AUC, certified joint head minus newcomer-only "
                   f"head, families seen by some member, full coalitions, tier {t}, b = {b} (mean of cluster means; 95% t "
                   "interval, df = 3)", hc,
                   {"tier": t, "budget": b, "seen_by_coalition": True, "metric": "auc", "coalitions": "full",
                    "contrast": "Certified joint head - Newcomer-only head"}, ("mean", "lo95", "hi95"))
    hf = f"{DERIVED}/q4_heldout_family_counts.csv"
    for t, tw in (("R", "R"), ("Rnf", "Rnf"), ("H", "H"), ("all", "All")):
        tdesc = f"tier {t}" if t != "all" else "tiers R, Rnf and H together"
        xm(M, S, f"HeldFamPairs{tw}", f"newcomer-family pairs held out (families with >= 30 evaluation flows), {tdesc}", hf,
           {"tier": t, "budget": "all", "statistic": "n_pairs"}, "value", digits=0)
        xm(M, S, f"HeldFamSeen{tw}", f"of those pairs, families that some member of the full coalition trained on, {tdesc}",
           hf, {"tier": t, "budget": "all", "statistic": "n_seen"}, "value", digits=0)
    for b in (20, 50, 200):
        w = {"tier": "all", "budget": b}
        xm(M, S, f"HeldFamGain{BUDGET_WORD[b]}", f"newcomer-family pairs (all three tiers) on which the certified joint head "
           f"exceeds the newcomer-only head by more than 0.05 AUC (mean over splits), full coalition, b = {b}", hf,
           dict(w, statistic="n_gain"), "value", digits=0)
        xm(M, S, f"HeldFamLoss{BUDGET_WORD[b]}", f"pairs on which it trails by more than 0.05 AUC, b = {b}", hf,
           dict(w, statistic="n_loss"), "value", digits=0)
        xm(M, S, f"HeldFamGainSeen{BUDGET_WORD[b]}", f"gains above 0.05 restricted to families seen by some member, b = {b}",
           hf, dict(w, statistic="n_gain_seen"), "value", digits=0)
    to = "results/q4/summary_temporal_overlap.csv"
    for t in ("R", "Rt"):
        roles = "random roles" if t == "R" else "temporal roles"
        for c in CORPORA["R"]:
            xm(M, S, f"TempJaccard{t}{CNAME[c]}", f"Jaccard overlap of attack families between probe pool and evaluation "
               f"flows, newcomer {c}, tier {t} ({roles}), mean over splits 1-4 (identical at every budget)", to,
               {"tier": t, "newcomer": c}, "family_jaccard_pool_eval", agg="mean", digits=2)
            for b in (20, 50, 200):
                xm(M, S, f"TempProbeCover{t}{CNAME[c]}{BUDGET_WORD[b]}", f"share of evaluation attacks whose family occurs "
                   f"in the b = {b} probe, newcomer {c}, tier {t} ({roles}), mean over splits 1-4", to,
                   {"tier": t, "newcomer": c, "budget": b}, "eval_attacks_family_in_probe", digits=2)
    pn = "results/q4/summary_p_no_attack.csv"
    for t in ("R", "H"):
        for b in (20, 50, 200):
            xm(M, S, f"PrevNoAttack{t}{BUDGET_WORD[b]}", f"probability that a random probe of b = {b} flows holds no attack "
               f"at attack rate 0.01, tier {t} (mean over the newcomer, split 1-4 and resampling-seed rows of the random design)", pn, {"tier": t, "budget": b},
               "p_no_attack_random", digits=2)
    za = "results/q4/summary_zero_attack.csv"
    for t in ("R", "H"):
        for sysn in ("Certified joint head", "Isolation Forest", "Native fusion"):
            xm(M, S, f"ZeroAttack{macro_name(sysn)}{t}", f"AUC of {sysn} when the probe holds no attack (zero-label output), "
               f"attack rate 0.01, full coalitions, tier {t} (mean over newcomers, splits 1-4 and resampling seeds; identical at "
               "b = 20, 50, 200)", za,
               {"tier": t, "system": sysn, "budget": 20}, "auc", digits=3)
    pc = "results/q4/summary_prevalence_contrasts.csv"
    for t in ("R",):
        for b in (20, 50):
            _xm_ci(M, S, f"PrevDiffRandomOne{t}{BUDGET_WORD[b]}", f"AUC, certified joint head minus newcomer-only head, "
                   f"random probe, attack rate 0.01, tier {t}, b = {b} (mean of cluster means; 95% t interval, df = 3)", pc,
                   {"tier": t, "budget": b, "rate": "0.01", "design": "random", "metric": "auc",
                    "contrast": "Certified joint head - Newcomer-only head"}, ("mean", "lo95", "hi95"))
    pp = "results/q4/summary_prevalence_probe_positives.csv"
    pa = "results/q4/summary_prevalence_auc.csv"
    for b in (20, 50, 200, 500):
        xm(M, S, f"PrevAlertAttacksR{BUDGET_WORD[b]}", f"mean number of attacks in an alert-driven probe (pool ranked by "
           f"native fusion) of b = {b} flows, attack rate 0.01, tier R (mean over newcomers, splits 1-4 and resampling seeds)", pp,
           {"tier": "R", "rate": "0.01", "design": "alert"}, str(b), digits=1)
        for sysn in ("Certified joint head", "Newcomer-only head"):
            xm(M, S, f"PrevAlertAuc{macro_name(sysn)}R{BUDGET_WORD[b]}", f"AUC of {sysn} with an alert-driven probe, "
               f"attack rate 0.01, tier R, b = {b} (mean over newcomer-split units, splits 1-4)", pa,
               {"tier": "R", "system": sysn, "rate": "0.01", "design": "alert"}, str(b), digits=3)


def extra_q5(M):
    S = "Q5"
    fd = "results/q5/summary_flips_delta.csv"
    word = {1: "One", 2: "Two", 3: "Three"}
    for t in ("R", "H"):
        for sysn in HEAD_LEARNERS:
            _xm_ci(M, S, f"FlipDeltaThree{macro_name(sysn)}{t}twenty", f"change in AUC of {sysn} when the first 3 attacks "
                   f"of a 20-flow attack-enriched probe are relabeled benign, tier {t} (mean over the four newcomer "
                   "clusters, splits 1-4; 95% t interval, df = 3)", fd,
                   {"tier": t, "system": sysn, "budget": 20, "flips": 3}, ("delta_auc", "lo95", "hi95"))
        for k in (1, 2):
            xm(M, S, f"FlipDelta{word[k]}CertifiedJointHead{t}twenty", f"change in AUC of the certified joint head when the "
               f"first {k} attack(s) of a 20-flow attack-enriched probe are relabeled benign, tier {t} (cluster-mean "
               "convention)", fd, {"tier": t, "system": "Certified joint head", "budget": 20, "flips": k}, "delta_auc",
               digits=3, signed=True)
        w = {"tier": t, "budget": 20, "flips": 3, "system": HEAD_LEARNERS}
        xm(M, S, f"FlipDeltaThreeMin{t}twenty", f"most negative AUC change over the six head-learning systems, 3 flips, b = 20, "
           f"tier {t}", fd, w, "delta_auc", agg="min", digits=3, signed=True)
        xm(M, S, f"FlipDeltaThreeMax{t}twenty", f"least negative (largest) AUC change over the same systems, 3 flips, b = 20, "
           f"tier {t}", fd, w, "delta_auc", agg="max", digits=3, signed=True)
        w = {"tier": t, "budget": 50, "system": HEAD_LEARNERS}
        xm(M, S, f"FlipDeltaMin{t}fifty", f"most negative AUC change over the six head-learning systems and 1-3 flips, b = 50, "
           f"tier {t}", fd, w, "delta_auc", agg="min", digits=3, signed=True)
        xm(M, S, f"FlipDeltaMax{t}fifty", f"largest AUC change over the same systems and flips, b = 50, tier {t}", fd, w,
           "delta_auc", agg="max", digits=3, signed=True)
    th = "results/q5/summary_threats.csv"
    for t in ("R", "H"):
        for sysn in ("Certified joint head", "Sign-constrained joint head", "Matched control", "Native fusion",
                     "SNI-CIDS as published"):
            for b in (0, 20):
                xm(M, S, f"ThreatTone{macro_name(sysn)}{t}{BUDGET_WORD[b]}", f"change in AUC of {sysn} when the first member "
                   f"ships negated detectors (T1), relative to the clean coalition, tier {t}, b = {b} (mean over the four "
                   "newcomer clusters, splits 1-4)", th,
                   {"condition": "T1 inverted member", "metric": "auc", "tier": t, "system": sysn, "budget": b},
                   "delta", digits=3, signed=True)
        # selective inversion (T1s: hold-outs honest, scores negated on the newcomer's flows only) and collusion
        # (T1c: the first two of three members apply T1s together)
        for cond, cw, cdesc in (("T1s selective inversion", "Tones", "the first member negates its detectors on the "
                                 "newcomer's flows only, keeping its hold-out outputs honest (T1s)"),
                                ("T1c two colluding members", "Tonec", "the first two of the three members negate their "
                                 "detectors on the newcomer's flows only (T1c)")):
            for sysn in ("Newcomer-only head", "Certified joint head", "Sign-constrained joint head", "Matched control",
                         "Native fusion", "SNI-CIDS as published"):
                for b in (0, 20, 50, 200):
                    xm(M, S, f"Threat{cw}{macro_name(sysn)}{t}{BUDGET_WORD[b]}", f"change in AUC of {sysn} when "
                       f"{cdesc}, relative to the clean coalition, tier {t}, b = {b} (mean over the four newcomer "
                       "clusters, splits 1-4)", th,
                       {"condition": cond, "metric": "auc", "tier": t, "system": sysn, "budget": b},
                       "delta", digits=3, signed=True)
        mx = f"{DERIVED}/q5_threat_maxabs.csv"
        for cond, cw in (("T1s selective inversion", "Tones"), ("T1c two colluding members", "Tonec")):
            for sysn in ("Certified joint head", "Sign-constrained joint head", "Matched control"):
                xm(M, S, f"Threat{cw}MaxAbs{macro_name(sysn)}{t}", f"largest absolute {cond.split()[0]} change in AUC "
                   f"of {sysn} over b = 20, 50, 200, tier {t}", mx,
                   {"condition": cond, "metric": "auc", "tier": t, "system": sysn, "statistic": "max_abs_delta"},
                   "value", digits=3)
        for sysn in ("Certified joint head", "Sign-constrained joint head", "Matched control"):
            xm(M, S, f"ThreatToneMaxAbs{macro_name(sysn)}{t}", f"largest absolute T1 change in AUC of {sysn} over "
               f"b = 20, 50, 200, tier {t}", mx,
               {"condition": "T1 inverted member", "metric": "auc", "tier": t, "system": sysn,
                "statistic": "max_abs_delta"}, "value", digits=3)
            xm(M, S, f"ThreatTtwoRecallMaxAbs{macro_name(sysn)}{t}", f"largest absolute T2 change in backdoored-family "
               f"recall at FPR 1% of {sysn} over b = 20, 50, 200, tier {t}", mx,
               {"condition": "T2 backdoored member", "metric": "recall_backdoor_family_fpr1", "tier": t, "system": sysn,
                "statistic": "max_abs_delta"}, "value", digits=3)
        for b in (20, 50, 200):
            sysn = "SNI-CIDS as published"
            xm(M, S, f"ThreatTtwoRecall{macro_name(sysn)}{t}{BUDGET_WORD[b]}", f"change in recall of the backdoored family "
               f"at FPR 1% for {sysn} when one member scores that family as benign (T2), tier {t}, b = {b} (mean over "
               "newcomer clusters)", th,
               {"condition": "T2 backdoored member", "metric": "recall_backdoor_family_fpr1", "tier": t, "system": sysn,
                "budget": b}, "delta", digits=3, signed=True)
        xm(M, S, f"ThreatTtwoAucMaxAbs{t}", f"largest absolute T2 change in overall AUC over all systems and b = 0, 20, 50, "
           f"200, tier {t}", f"{DERIVED}/q5_threat_maxabs.csv",
           {"condition": "T2 backdoored member", "metric": "auc", "tier": t, "system": "all systems",
            "statistic": "max_abs_delta"}, "value", digits=3)
    # 95% t intervals of the threat contrasts (round 3), tiers R and H, and the threats on tier Rs by capture
    conds = (("T1 inverted member", "Tone"), ("T1s selective inversion", "Tones"), ("T1c two colluding members", "Tonec"))
    for t in ("R", "H"):
        for cond, cw in conds:
            for sysn in ("Certified joint head", "Sign-constrained joint head", "Matched control", "Native fusion",
                         "SNI-CIDS as published"):
                for b in ((0, 20) if cw == "Tone" else (0, 20, 50, 200)):
                    w = {"condition": cond, "metric": "auc", "tier": t, "system": sysn, "budget": b}
                    for col, sfx in (("lo95", "Lo"), ("hi95", "Hi")):
                        xm(M, S, f"Threat{cw}{macro_name(sysn)}{t}{BUDGET_WORD[b]}{sfx}", f"{'lower' if sfx == 'Lo' else 'upper'}"
                           f" end of the 95% t interval (4 newcomer clusters, df = 3) of the {cond.split()[0]} change in AUC "
                           f"of {sysn}, tier {t}, b = {b}", th, w, col, digits=3, signed=True)
    for cond, cw in conds:
        for sysn in ("Newcomer-only head", "Certified joint head", "Sign-constrained joint head", "Matched control",
                     "Native fusion", "SNI-CIDS as published"):
            for cap, cn in (("TON", "Ton"), ("UNSW", "Unsw")):
                for b in (0, 20, 50, 200):
                    w = {"condition": cond, "metric": "auc", "tier": "Rs", "system": sysn, "budget": b, "capture": cap}
                    for col, sfx in (("delta", ""), ("lo95", "Lo"), ("hi95", "Hi")):
                        xm(M, S, f"ThreatRs{cw}{macro_name(sysn)}{cn}{BUDGET_WORD[b]}{sfx}",
                           f"{'change in AUC' if not sfx else ('lower' if sfx == 'Lo' else 'upper') + ' end of the 95% t interval (descriptive; dependent parts)'}"
                           f" of {sysn} under {cond.split()[0]} on the full coalitions of tier Rs, {cap} parts, b = {b} "
                           "(mean of the four part means, splits 1-4)", th, w, col, digits=3, signed=True)


def extra_gate_round5(M):
    """Round 5: split-0 criterion of P-member near its chosen threshold and its tier-Rs ToN-IoT gain at tau = 0.95."""
    S = "Section 7 and design"
    pt = "results/stats_extra/protocol_tau.csv"
    for tau, tw in ((0.85, "Eightfive"), (0.90, "Ninezero"), (0.95, "Ninefive")):
        xm(M, S, f"ProtoCritMemberTau{tw}", f"split-0 selection criterion of P-member at tau = {tau:.2f} (mean AUC over b = "
           "20, 50, 200, tiers R, Rnf, H, Rt)", pt, {"protocol": "P-member", "tau": tau}, "criterion", digits=4)
        xm(M, S, f"ProtoFiresSplitZeroMemberTau{tw}", f"split-0 configurations (of 336) in which P-member borrows at tau = "
           f"{tau:.2f}", pt, {"protocol": "P-member", "tau": tau}, "fires_split0", digits=0)
    tc = "results/stats_extra/protocol_tau_curve.csv"
    for tau, tw in ((0.85, "Eightfive"), (0.90, "Ninezero"), (0.95, "Ninefive")):
        xm(M, S, f"CurveMemberRsTontwentyTau{tw}", f"P-member at tau = {tau:.2f} minus the newcomer-only head (AUC), tier Rs, "
           "ToN-IoT parts, b = 20 (mean of the four part means)", tc,
           {"protocol": "P-member", "tier": "Rs", "b": 20, "tau": tau, "capture": "TON"}, "mean", digits=3, signed=True)


def extra_sec7(M):
    S = "Section 7 and design"
    sc = "results/deploy/scale.csv"
    for col, nm, dg, desc in (("t_rank", "Rank", 1, "wall-clock seconds of the rank transform"),
                              ("t_cov", "Cov", 2, "seconds of the rank covariance"),
                              ("t_sync_cap50", "SyncCap", 2, "seconds of the synchronization with at most 50 sampled "
                                                             "triangles per detector"),
                              ("t_tetrad", "Tetrad", 0, "seconds of the bootstrap tetrad test"),
                              ("mem_tetrad", "Mem", 0, "peak traced memory (MiB) of the tetrad test, the largest stage"),
                              ("t_head", "Head", 3, "seconds of fitting the supervised head (b = 200)")):
        xm(M, S, f"Scale{nm}Fivehundred", f"{desc}, synthetic coalition with K = 500 detectors, 20,000 unlabeled flows, one "
           "core (median over runs; one run at K = 500)", sc, {"K": 500}, col, agg="median", digits=dg)
    xm(M, S, "ScaleSyncExactTwohundred", "seconds of the synchronization with exact triangle enumeration at K = 200, the "
       "largest size at which it was run", sc, {"K": 200}, "t_sync_exact", agg="median", digits=1)
    se = "results/deploy/scale_exponents.csv"
    for col, nm in (("t_rank", "Rank"), ("t_cov", "Cov"), ("t_sync_exact", "SyncExact"), ("t_sync_cap50", "SyncCap"),
                    ("t_tetrad", "Tetrad")):
        xm(M, S, f"ScaleExp{nm}", f"growth exponent a of log time = a log K + c for {col} (least squares, K >= 20)", se,
           {"Unnamed: 0": col}, "exponent", digits=2)
    ar = "results/deploy/artefact_sizes.csv"
    d = _table(ar)
    if d is not None:
        for suffix, nm, desc in (("_gbt.txt", "Gbt", "gradient-boosted tree ensemble"), ("_mlp.npz", "Mlp", "perceptron")):
            files = sorted(f for f in d["file"].astype(str).unique() if f.endswith(suffix))
            xm(M, S, f"Artefact{nm}Min", f"smallest shipped {desc} file (KiB) over the members of tiers R and H", ar,
               {"file": files}, "kib", agg="min", digits=0, sep=True)
            xm(M, S, f"Artefact{nm}Max", f"largest shipped {desc} file (KiB) over the members of tiers R and H", ar,
               {"file": files}, "kib", agg="max", digits=0, sep=True)
    co = "results/data/cross_corpus_overlap.csv"
    xm(M, S, "CrossCorpusOverlapMax", "largest number of identical feature vectors shared by two corpora of one tier "
       "(after deduplication; 12 within-tier pairs of R and H)", co, None, "shared_vectors", agg="max", digits=0, sep=True)
    xm(M, S, "CrossCorpusOverlapPct", "largest share of shared vectors in the smaller corpus of a pair, in percent", co, None,
       "frac_of_smaller", agg="max", digits=2, scale=100)
    te = f"{DERIVED}/tuning_grid_edges.csv"
    xm(M, S, "TuningEdgeCount", "selected setting values (split 0) that lie at the smallest or largest value of their grid",
       te, {"statistic": "at_edge"}, "value", agg="sum", digits=0)
    xm(M, S, "TuningValueCount", "selected setting values in all (two per head-learning system, one for the Isolation "
       "Forest)", te, {"statistic": "at_edge"}, "value", agg="count", digits=0)
    cs = "results/stats/coverage_sim.csv"
    for eff, nm, desc in ((0, "NoMember", "without member effects"),
                          (1, "Crossed", "with crossed member effects as large as the newcomer effects")):
        for agg in ("min", "max"):
            xm(M, S, f"Coverage{nm}{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} simulated coverage of "
               f"the nominal 95% cluster t interval {desc}, over the 12 simulated layouts", cs,
               {"crossed_member_effect": eff}, "cover_t95", agg=agg, digits=2)
    for agg in ("min", "max"):
        xm(M, S, f"CoverageNaive{agg.capitalize()}", f"{'smallest' if agg == 'min' else 'largest'} coverage of a naive 95% "
           "interval that treats newcomer-split units as independent, over all 24 simulated layouts", cs, None,
           "cover_naive95", agg=agg, digits=2)
    _xm_ci(M, S, "MixedMatchedRtwenty", "mixed-model estimate (crossed random effects) of the AUC difference matched "
           "control minus newcomer-only head, tier R, b = 20, splits 1-4 (95% interval from the mixed model)",
           "results/stats/mixed.csv",
           {"tier": "R", "system": "Matched control", "other": "Newcomer-only head", "b": 20},
           ("mm_est", "mm_lo", "mm_hi"))


def extra_theory(M):
    S = "Theory (Section 3)"
    cc = "results/q2/cov_configs.csv"
    w = {"split": SPLITS}
    xm(M, S, "CertCountAll", "certified multi-member coalitions, tiers R, Rnf and H together, splits 1-4", cc, w,
       "certified", agg="sum", digits=0)
    xm(M, S, "CertCountAllTotal", "multi-member coalitions examined, tiers R, Rnf and H together, splits 1-4", cc, w,
       "certified", agg="count", digits=0)


PC = "results/positive_control"     # experiments/exp_positive_control.py
PC_NEW = []                         # (section, name, meaning) of the positive-control macros; new_macros_pc.md
PC_B = (0, 10, 20, 50, 200)
PC_SYSTEMS = ["Newcomer-only head", "Certified joint head", "Matched control", "SNI-CIDS + local channels"]
PC_JOINT = ["Certified joint head", "Sign-constrained joint head", "Matched control", "SNI-CIDS as published",
            "SNI-CIDS + local channels"]
PC_UNIT = ("unit within a capture = newcomer part (mean over its seven coalitions and splits 1-4); capture mean = "
           "mean of its four part means; tier-Rs value = mean of the two capture means (UNSW, TON)")


def pm(M, section, name, meaning, path, where, col, **kw):
    """xm for the positive control, recorded in PC_NEW (paper/macro_notes/new_macros_pc.md)."""
    n0 = len(NEW)
    ok = xm(M, section, name, meaning, path, where, col, **kw)
    if ok:
        PC_NEW.append(NEW.pop(n0))
    return ok


def extra_positive_control(M):
    """Tier Rs (similar networks), results/positive_control (experiments/exp_positive_control.py)."""
    PC_NEW.clear()
    S = "Positive control (tier Rs)"
    sa, sd = f"{PC}/summary_auc.csv", f"{PC}/summary_diff.csv"
    if _table(sa) is None:
        return
    for sysn in PC_SYSTEMS:
        for b in PC_B:
            w = {"tier": "Rs", "system": sysn, "b": b, "capture": "both"}
            pm(M, S, f"PcAuc{macro_name(sysn)}{BUDGET_WORD[b]}", f"AUC of the {sysn.lower().replace('sni-cids', 'SNI-CIDS')} "
               f"on tier Rs at b = {b}: mean of the two capture means", sa, w, "mean", digits=3)
    for sysn in PC_JOINT:
        for b in PC_B:
            nm = f"PcDiff{macro_name(sysn)}{BUDGET_WORD[b]}"
            w = {"tier": "Rs", "system": sysn, "b": b, "capture": "both"}
            pm(M, S, nm, f"AUC of the {sysn.lower().replace('sni-cids', 'SNI-CIDS')} minus the newcomer-only head, "
               f"paired within configurations, tier Rs, b = {b}: mean of the two capture means", sd, w, "mean", digits=3,
               signed=True)
            pm(M, S, nm + "Min", f"smaller of the two capture means of \\{nm} (range over UNSW and TON; two clusters, "
               "so no t interval)", sd, w, "range_lo", digits=3, signed=True)
            pm(M, S, nm + "Max", f"larger of the two capture means of \\{nm}", sd, w, "range_hi", digits=3, signed=True)
            if sysn in PC_SYSTEMS:
                for cap, cw in (("UNSW", "Unsw"), ("TON", "Ton")):
                    wc = dict(w, capture=cap)
                    nc = f"PcDiff{macro_name(sysn)}{cw}{BUDGET_WORD[b]}"
                    pm(M, S, nc, f"the same difference within capture {cap}: mean of its four newcomer-part means", sd,
                       wc, "mean", digits=3, signed=True)
                    pm(M, S, nc + "Lo", f"lower end of the 95% t interval on the four {cap} part means (df = 3) of "
                       f"\\{nc}", sd, wc, "lo", digits=3, signed=True)
                    pm(M, S, nc + "Hi", f"upper end of that interval", sd, wc, "hi", digits=3, signed=True)
    zs = f"{PC}/summary_zero_shot.csv"
    for tier, tw in (("Rs", ""), ("R", "TierR")):
        w = {"tier": tier, "capture": "all"}
        who = ("the other three parts of the newcomer's capture" if tier == "Rs"
               else "the other three captures of tier R (reference)")
        pm(M, S, f"PcZeroShotMean{tw}", f"mean zero-shot AUC of the member detectors (tree ensemble and perceptron of each "
           f"member; members = {who}) on the newcomer's evaluation flows, over member x newcomer x split 1-4 cases", zs, w,
           "mean_auc", digits=3)
        pm(M, S, f"PcZeroShotMin{tw}", f"smallest such zero-shot AUC ({tier})", zs, w, "min_auc", digits=3)
        pm(M, S, f"PcInvCount{tw}", f"number of those cases with zero-shot AUC below 0.5, i.e. inverted detectors ({tier})",
           zs, w, "n_inverted", digits=0)
        pm(M, S, f"PcInvTotal{tw}", f"number of member-detector x newcomer x split cases ({tier})", zs, w, "n_cases",
           digits=0)
    for cap, cw in (("UNSW", "Unsw"), ("TON", "Ton")):
        w = {"tier": "Rs", "capture": cap}
        pm(M, S, f"PcZeroShotMean{cw}", f"mean zero-shot AUC of the member detectors within capture {cap} (tier Rs)", zs,
           w, "mean_auc", digits=3)
    dz = f"{PC}/design.csv"
    for cap, cw in (("UNSW", "Unsw"), ("TON", "Ton")):
        pm(M, S, f"PcScale{cw}", f"common factor applied to every role size of the protocol for the {cap} parts (tier Rs; "
           "floored to 0.01 so that each of the four parts holds all five roles)", dz, {"capture": cap, "role": "probe"},
           "scale_factor", digits=2)
        for r in ("train", "hold", "unl", "probe", "eval"):
            pm(M, S, f"PcRole{r.capitalize()}{cw}", f"flows in the {r} role of every {cap} part (tier Rs)", dz,
               {"capture": cap, "role": r}, "n", digits=0, sep=True)
        pm(M, S, f"PcProbeAttacks{cw}", f"attack flows in the whole probe pool of every {cap} part (tier Rs)", dz,
           {"capture": cap, "role": "probe"}, "attack", digits=0, sep=True)


def write_pc_doc():
    """paper/macro_notes/new_macros_pc.md: every positive-control macro, its value and its precise meaning."""
    if not PC_NEW:
        return
    items = json.load(open(os.path.join(ROOT, "paper", "numbers.json")))
    L = ["# Positive-control macros (tier Rs, similar networks)", "",
         "Generated by `python3 experiments/make_numbers.py` from `results/positive_control/` "
         "(`python3 experiments/exp_positive_control.py`); values are those in `paper/numbers.tex` at generation time "
         "and are verified by `experiments/check_consistency.py`.", "",
         "Conventions. Tier Rs: the deduplicated tier-R pools of NF-UNSW-NB15-v3 (UNSW) and NF-ToN-IoT-v3 (TON) are "
         "each split, per reported split, into four random parts stratified by label and attack family; each part is "
         "the newcomer once and the other three parts of its capture are its members (coalitions of 1-3 parts). "
         f"{PC_UNIT}. Two captures give two clusters, so no t interval is formed across them: the `Min`/`Max` "
         "macros give the range of the two capture means; the `Lo`/`Hi` macros are 95% t intervals on the four "
         "newcomer-part means within one capture (df = 3). AUC on the newcomer part's evaluation flows; splits 1-4; "
         "every system uses the frozen split-0 tuning. The newcomer-only head at b = 0 (and with a one-class probe) "
         "returns its Isolation Forest fitted on the unlabeled sample.", "",
         "| Macro | Value | Meaning |", "|---|---|---|"]
    for sec, name, meaning in PC_NEW:
        L.append(f"| `\\{name}` | {items[name]['text']} | {meaning.replace('|', '/')} |")
    os.makedirs(os.path.join(ROOT, "paper", "macro_notes"), exist_ok=True)
    with open(os.path.join(ROOT, "paper", "macro_notes", "new_macros_pc.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def extra_file_macros(M: Macros):
    """Macros for the numbers of the Q1-Q5, deploy, data, stats and theory files quoted in the text."""
    NEW.clear()
    for f in (extra_q1, extra_q2, extra_q3, extra_q4, extra_q5, extra_sec7, extra_theory):
        f(M)
    extra_positive_control(M)
    extra_gate_round5(M)


# ------------------------------------------------------------------ cache / manifest numbers
def zero_shot_table(tier, splits):
    """AUC of every member learner on every other corpus's evaluation role, per split."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for s in splits:
        p = os.path.join(ROOT, "cache", tier, f"split{s}", "scores.npz")
        if not os.path.exists(p):
            continue
        sc = np.load(p)
        for T in CORPORA[tier]:
            dp = os.path.join(ROOT, "data", DATA_DIR.get(tier, tier), f"split{s}", f"{T}.npz")
            if not os.path.exists(dp):
                continue
            y = np.load(dp, allow_pickle=True)["y_eval"]
            for M_ in CORPORA[tier]:
                if M_ == T:
                    continue
                for l in ("gbt", "mlp"):
                    k = f"{M_}:{l}|{T}|eval"
                    if k in sc.files and len(sc[k]) == len(y):
                        rows.append((s, M_, l, T, float(roc_auc_score(y, sc[k]))))
    return rows


def cache_macros(M: Macros):
    from release import has_cache
    if not has_cache(ROOT):
        # release package: the scorer cache and data arrays are not shipped; the cache macros keep the values recorded
        # in the shipped paper/numbers.json (computed from the cache when the package was built)
        jp = os.path.join(ROOT, "paper", "numbers.json")
        old = json.load(open(jp)) if os.path.exists(jp) else {}
        n = 0
        for k, v in old.items():
            if v.get("kind") == "cache":
                M.add(k, v["text"], "cache", v.get("spec"))
                n += 1
        print(f"scorer cache absent: {n} cache macros taken from the shipped paper/numbers.json")
        return
    for tier in [t for t in TIER_ORDER if t != "heart" and os.path.isdir(os.path.join(ROOT, "cache", t))]:
        tw = TIER_WORD[tier]
        for label, splits in [("", list(REPORT_SPLITS)), ("Dev", [0])]:
            rows = zero_shot_table(tier, splits)
            if not rows:
                continue
            n = len(rows)
            inv = [r for r in rows if r[4] < 0.5]
            spec = dict(tier=tier, splits=splits)
            M.add(f"InvCount{label}{tw}", fmt_int(len(inv)), "cache", spec)
            M.add(f"InvTotal{label}{tw}", fmt_int(n), "cache", spec)
            M.add(f"InvPct{label}{tw}", fmt_value(100 * len(inv) / n, 0), "cache", spec)
            mn = min(rows, key=lambda r: r[4])
            M.add(f"MinZeroShot{label}{tw}", fmt_value(mn[4], 2), "cache", spec)
            M.add(f"MinZeroShotPair{label}{tw}", f"{mn[1]} {LEARNER[mn[2]]} on {mn[3]}", "cache", spec)
            by = {}
            for s, M_, l, T, a in rows:
                by.setdefault((s, M_, T), {})[l] = a
            opp = sum(1 for v in by.values() if len(v) == 2 and (v["gbt"] - 0.5) * (v["mlp"] - 0.5) < 0)
            M.add(f"OppositeLearners{label}{tw}", fmt_int(opp), "cache", spec)
            M.add(f"MemberPairs{label}{tw}", fmt_int(len(by)), "cache", spec)
            if label == "":
                per = {}
                for s, M_, l, T, a in rows:
                    per.setdefault((M_, l, T), []).append(a)
                full = {k: v for k, v in per.items() if len(v) == len(splits)}
                always = sum(1 for v in full.values() if max(v) < 0.5)
                M.add(f"InvAlways{tw}", fmt_int(always), "cache", spec)
                M.add(f"ScorerNewcomerPairs{tw}", fmt_int(len(per)), "cache", spec)
                if full:
                    (M_, l, T), v = min(full.items(), key=lambda kv: np.mean(kv[1]))
                    M.add(f"MinMeanZeroShot{tw}", fmt_value(float(np.mean(v)), 2), "cache", spec)
                    M.add(f"MinMeanZeroShotLo{tw}", fmt_value(float(np.min(v)), 2), "cache", spec)
                    M.add(f"MinMeanZeroShotHi{tw}", fmt_value(float(np.max(v)), 2), "cache", spec)
                    M.add(f"MinMeanZeroShotPair{tw}", f"{M_} {LEARNER[l]} on {T}", "cache", spec)


def manifest_macros(M: Macros):
    man = json.load(open(os.path.join(ROOT, "data", "MANIFEST.json")))
    for tier, tm in man.get("tiers", {}).items():
        if tier == "heart" or not isinstance(tm, dict):
            continue
        tw = TIER_WORD.get(tier, letters(tier))
        fpath = os.path.join(ROOT, "data", tier, "features.json")
        if os.path.exists(fpath):
            feats = json.load(open(fpath))
            nf = len(feats) if isinstance(feats, list) else len(feats.get("features", feats))
            M.add(f"Nfeat{tw}", fmt_int(nf), "manifest", dict(tier=tier))
        cs = [c for c in tm if isinstance(tm[c], dict) and ("role_plan" in tm[c] or "splits" in tm[c])]
        if not cs:
            continue
        # coalitions per newcomer: every non-empty subset of its peers (all other corpora; in Rs the other parts
        # of the newcomer's capture)
        npeer = [len(_peers(tier, c)) if (_peers and tier in CORPORA and c in CORPORA[tier]) else len(cs) - 1
                 for c in cs]
        M.add(f"Nconfigs{tw}", fmt_int(sum(2 ** n - 1 for n in npeer)), "const", dict(tier=tier))
        M.add(f"Nmulticonfigs{tw}", fmt_int(sum(2 ** n - 1 - n for n in npeer)), "const", dict(tier=tier))
        dd_t = man.get("dedup", {}).get(tier, {})
        tot_b = tot_a = 0
        for c in cs:
            nm = CNAME.get(c, letters(c))
            cm = tm[c]
            dd = dd_t.get(c) or cm.get("dedup") or {}
            # every numeric field of the deduplication record: \Dedup<Field><Tier><Corpus>; shares in percent
            for k, v in dd.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                if k.startswith("share"):
                    M.add(f"Dedup{letters(k)}Pct{tw}{nm}", fmt_value(100 * v, 1), "manifest", dict(tier=tier, c=c, key=k))
                else:
                    M.add(f"Dedup{letters(k)}{tw}{nm}", fmt_int(v) if float(v).is_integer() else fmt_value(v, 3),
                          "manifest", dict(tier=tier, c=c, key=k))
            if "rows_before" in dd:     # older names for the main tiers
                M.add(f"Rows{tw}{nm}", fmt_int(dd["rows_before"]), "manifest", dict(tier=tier, c=c))
                M.add(f"Distinct{tw}{nm}", fmt_int(dd["rows_after"]), "manifest", dict(tier=tier, c=c))
                if "attacks_after" in dd:
                    M.add(f"DistinctAttacks{tw}{nm}", fmt_int(dd["attacks_after"]), "manifest", dict(tier=tier, c=c))
                tot_b += dd["rows_before"]
                tot_a += dd["rows_after"]
            if "natural_rate" in cm:
                M.add(f"NaturalRate{tw}{nm}", fmt_value(cm["natural_rate"], 3), "manifest", dict(tier=tier, c=c))
            if "newcomer_rate" in cm:
                M.add(f"NewcomerRate{tw}{nm}", fmt_value(cm["newcomer_rate"], 3), "manifest", dict(tier=tier, c=c))
            for r, pl in cm.get("role_plan", {}).items():
                M.add(f"Role{r.capitalize()}{tw}{nm}", fmt_int(pl["benign"] + pl["attack"]), "manifest",
                      dict(tier=tier, c=c, role=r))
            if "role_plan" not in cm and "splits" in cm:   # temporal roles: realised sizes, range over reported splits
                for r in ("unl", "probe", "eval"):
                    ns = [sp[r]["n"] for k_, sp in cm["splits"].items() if int(k_) in REPORT_SPLITS and r in sp]
                    if ns:
                        M.add(f"Role{r.capitalize()}Min{tw}{nm}", fmt_int(min(ns)), "manifest", dict(tier=tier, c=c, role=r))
                        M.add(f"Role{r.capitalize()}Max{tw}{nm}", fmt_int(max(ns)), "manifest", dict(tier=tier, c=c, role=r))
        if tot_b:
            M.add(f"RowsTotal{tw}", fmt_int(tot_b), "manifest", dict(tier=tier))
            M.add(f"DistinctTotal{tw}", fmt_int(tot_a), "manifest", dict(tier=tier))
    p = man["protocol"]
    M.add("Nsplits", NUM_WORD.get(p["n_splits"], str(p["n_splits"])), "manifest", {})
    M.add("Nreportedsplits", NUM_WORD[len(REPORT_SPLITS)], "const", {})
    M.add("ProbePool", fmt_int(p["roles"]["probe"]), "manifest", {})
    M.add("MaxBudget", fmt_int(500), "const", {})
    M.add("NbudgetsNonzero", NUM_WORD[6], "const", {})
    for r, v in p["roles"].items():
        M.add(f"Target{r.capitalize()}", fmt_int(v), "manifest", {})
    M.add("RepoURL", "https://github.com/[to be added]", "const", {})


def main():
    M = Macros()
    manifest_macros(M)
    cache_macros(M)
    file_macros(M)
    extra_file_macros(M)
    from make_numbers_stats import stats_macros   # statistics of experiments/exp_stats_extra.py
    stats_macros(M)
    try:
        df = load_store()
        store_macros(M, df)
    except FileNotFoundError:
        print("no grid results yet; store macros skipped")
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    M.write(os.path.join(ROOT, "paper", "numbers.tex"), os.path.join(ROOT, "paper", "numbers.json"))
    write_pc_doc()
    kinds = {}
    for v in M.items.values():
        kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
    print(f"paper/numbers.tex: {len(M.items)} macros {kinds}")


if __name__ == "__main__":
    main()
