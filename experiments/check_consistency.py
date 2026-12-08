"""Consistency checks (reproducibility, label budgets, transparency).

  (a) every budget is <= the probe pool of every newcomer in every tier and variant (R, Rnf, H, Rc, Hc,
      Rt, Rs; heart separately); the probe positives stored with each result equal the nested prefix counts;
      Rs (positive control) has splits 1-4 only and coalitions within a capture (scorers.peers)
  (b) probe positives per (tier, split, newcomer, budget): results/repro/probe_positives.csv,
      paper/tables/tab_probe_positives.tex (R, H) and tab_probe_positives_variants.tex (Rc, Hc, Rt)
  (c) the store has no conflicting keys; the reported splits are present for every tier; every system
      present in a tier covers every configuration of that tier at each expected budget
  (d) every macro (numbers.tex via numbers.json; any other macro file through its generator script) and
      every table under paper/tables is verified: cells sidecars are recomputed from the store or from
      results files, script tables are regenerated, data tables are rebuilt; identical queries must print
      identical text; tables without a '% source:' line fail in the final run
  (e) MANIFEST.json matches the data files for every tier it describes; roles are disjoint
  (f) results catalogue of results/{q1,q2,q3_signcost,q4,q5,tuning,stats,...}: every CSV/parquet readable,
      every file named by a provenance sidecar present
  (g) figures: results/figures/INDEX.md regenerated; every PDF has a producer, every included figure exists
  (h) README defaults block equals results/tuning/split0_choices.json (scripts/update_readme.py)
  (i) LaTeX log of the manuscript, when it is compiled in paper/: no undefined references, citations or control sequences

Release mode (--release, or automatic when neither the scorer cache nor the processed data arrays are present, as in
a fresh clone of the repository): read-only.  Nothing under the repository is written; the store is read as stored (and compared
with a rebuild from the shipped grid files when present); checks that need the data arrays or the scorer cache are
reported as SKIP; the data-file checks use the shipped results/repro/probe_positives.csv and the role indices
(data/roles, SHA-256 in MANIFEST.json); generator scripts are rerun in a scratch copy of the package and compared,
a generator that exits with code 3 (needs unshipped inputs) is a SKIP; the report goes to --out PATH (default: a
temporary file) and to the terminal.
usage: python3 experiments/check_consistency.py [--no-rebuild] [--regen] [--final] [--strict] [--release] [--out PATH]
  --no-rebuild  check against results/store.parquet as written by the last make_numbers.py run
  --regen       rerun generator scripts of '% source: script' tables and macro files and compare
  --final       implies --regen; missing provenance, unknown figure producers, coverage gaps, missing
                reported splits and a stale README block become failures
  --strict      exit 1 on any WARN as well
Writes results/repro/consistency_report.txt.  Exit code 1 on any FAIL.
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from store import (KEY, REPORT_SPLITS, build_catalog, build_store, fmt_value, recompute,  # noqa: E402
                   recompute_file)

try:
    from scorers import CORPORA as _CORP, DATA_DIR as _DD
    from scorers import peers as _peers, tier_splits as _tier_splits
except Exception:  # pragma: no cover
    _CORP, _DD = {}, {}
    _peers = _tier_splits = None
CORPORA = {t: list(v) for t, v in _CORP.items()} or {"R": ["UNSW", "BOT", "TON", "C18"],
                                                     "H": ["NSL", "UNSW", "TON", "C17"]}
for _t, _b in (("Rnf", "R"), ("Rc", "R"), ("Hc", "H"), ("Rt", "R")):
    CORPORA.setdefault(_t, CORPORA.get(_b, []))
DATA_DIR = dict(_DD)
MAIN_TIERS = ["R", "Rnf", "H"]
VARIANT_TIERS = ["Rc", "Hc", "Rt", "Rs"]   # Rs: positive control (similar networks), splits 1-4 only
VARIANT_TABLE_TIERS = ["Rc", "Hc", "Rt"]   # tab_probe_positives_variants; Rs probes: results/positive_control
SCALED_TIERS = {"Rs"}                      # role sizes (probe pool included) scaled by design (MANIFEST.json)
INTRUSION_TIERS = MAIN_TIERS + VARIANT_TIERS
BUDGETS = [0, 10, 20, 50, 100, 200, 500]
CEIL_B = 5000
ROLES = ["train", "hold", "unl", "probe", "eval"]
N_SPLITS = 5
FINAL = "--final" in sys.argv
REGEN = FINAL or "--regen" in sys.argv
from release import has_cache, has_data_arrays, is_release  # noqa: E402
RELEASE = "--release" in sys.argv or is_release(ROOT)
_SCRATCH = {}
TABLES = os.path.join(ROOT, "paper", "tables")


class Report:
    def __init__(self):
        self.lines, self.n_fail, self.n_warn = [], 0, 0

    def ok(self, msg):
        self.lines.append(f"PASS  {msg}")

    def fail(self, msg):
        self.n_fail += 1
        self.lines.append(f"FAIL  {msg}")

    def warn(self, msg):
        self.n_warn += 1
        self.lines.append(f"WARN  {msg}")

    def skip(self, msg):
        self.n_skip = getattr(self, "n_skip", 0) + 1
        self.lines.append(f"SKIP  {msg}")

    def final_fail(self, msg):
        """A failure in the final run, a warning before."""
        (self.fail if FINAL else self.warn)(msg)

    def info(self, msg):
        self.lines.append(f"      {msg}")

    def section(self, title):
        self.lines.append("")
        self.lines.append(f"== {title}")


def data_dir(tier):
    return DATA_DIR.get(tier, tier)


def splits_of(tier):
    return tuple(_tier_splits(tier)) if _tier_splits else tuple(range(N_SPLITS))


def peers_of(tier, T):
    return _peers(tier, T) if _peers else [c for c in CORPORA[tier] if c != T]


def tier_has_data(tier):
    return any(os.path.isdir(os.path.join(ROOT, "data", data_dir(tier), f"split{s}")) for s in splits_of(tier))


def npz(tier, s, c):
    return np.load(os.path.join(ROOT, "data", data_dir(tier), f"split{s}", f"{c}.npz"), allow_pickle=True)


# --------------------------------------------------------------------------- (a) + (b)
def release_positives(R, store):
    """Release package: the probe positives come from the shipped results/repro/probe_positives.csv (written from the
    data files when the package was built); the store's recorded positives and the two probe-positive tables are
    compared with it, nothing is written."""
    path = os.path.join(ROOT, "results", "repro", "probe_positives.csv")
    R.skip("data arrays not stored: probe pools and nested prefixes are not recounted from the data files")
    if not os.path.exists(path):
        R.final_fail("results/repro/probe_positives.csv missing")
        return None
    pos = pd.read_csv(path)
    if store is not None and "n1" in store and len(pos):
        st = store[(store["n1"] >= 0) & store["b"].isin(BUDGETS)][["tier", "split", "T", "b", "n1", "system"]]
        m = st.merge(pos[["tier", "split", "T", "b", "n1"]], on=["tier", "split", "T", "b"], suffixes=("", "_data"))
        bad = m[m["n1"] != m["n1_data"]]
        if len(bad):
            R.fail(f"{len(bad)} store rows whose probe positives differ from results/repro/probe_positives.csv")
        else:
            R.ok(f"probe positives recorded in {len(m)} store rows equal the shipped prefix counts "
                 "(results/repro/probe_positives.csv)")
    for stem, tiers_ in (("tab_probe_positives", ["R", "H"]), ("tab_probe_positives_variants", VARIANT_TABLE_TIERS)):
        if not any(t in set(pos["tier"]) for t in tiers_):
            continue
        p = os.path.join(TABLES, f"{stem}.tex")
        cur = open(p).read() if os.path.exists(p) else None
        if cur == positive_table(pos, tiers_, stem):
            R.ok(f"{stem}.tex equals the table rebuilt from results/repro/probe_positives.csv")
        else:
            R.fail(f"{stem}.tex differs from the table rebuilt from results/repro/probe_positives.csv")
    return pos


def check_budgets_and_positives(R, store):
    R.section("(a) budgets versus probe pools, nested prefixes; (b) probe positives")
    if RELEASE and not has_data_arrays(ROOT):
        return release_positives(R, store)
    rows = []
    worst = None
    tiers = [t for t in INTRUSION_TIERS if tier_has_data(t)]
    R.info(f"tiers with data: {tiers} (Rnf reads the tier-R files with five fingerprint fields removed)")
    seen_dirs = set()
    scaled = []
    for tier in tiers:
        for s in splits_of(tier):
            for c in CORPORA[tier]:
                p = os.path.join(ROOT, "data", data_dir(tier), f"split{s}", f"{c}.npz")
                if not os.path.exists(p):
                    R.fail(f"{tier} split{s} {c}: data file missing")
                    continue
                yp = npz(tier, s, c)["y_probe"]
                pool = len(yp)
                if (data_dir(tier), s, c) not in seen_dirs:
                    seen_dirs.add((data_dir(tier), s, c))
                    if pool < max(BUDGETS):
                        R.fail(f"{tier} split{s} {c}: probe pool {pool} < max budget {max(BUDGETS)}")
                    if pool < CEIL_B and tier in SCALED_TIERS:
                        scaled.append((tier, c, pool))
                    elif pool < CEIL_B:
                        R.warn(f"{tier} split{s} {c}: probe pool {pool} < ceiling budget {CEIL_B} (ceiling uses {pool})")
                for b in BUDGETS + [CEIL_B]:
                    bb = min(b, pool)
                    n1 = int(yp[:bb].sum())
                    rows.append(dict(tier=tier, split=s, T=c, b=b, n=bb, n1=n1, n0=bb - n1, pool=pool))
                if worst is None or pool < worst[0]:
                    worst = (pool, tier, s, c)
    if worst:
        R.ok(f"smallest probe pool: {worst[0]} ({worst[1]} split{worst[2]} {worst[3]}); max budget {max(BUDGETS)}")
    if scaled:
        R.info("probe pools scaled by design (MANIFEST.json, protocol.similar_Rs; ceilings use the whole pool): "
               + ", ".join(sorted({f"{t}/{c} {p}" for t, c, p in scaled})))
    pos = pd.DataFrame(rows, columns=["tier", "split", "T", "b", "n", "n1", "n0", "pool"])
    os.makedirs(os.path.join(ROOT, "results", "repro"), exist_ok=True)
    pos.to_csv(os.path.join(ROOT, "results", "repro", "probe_positives.csv"), index=False)
    if store is not None and "n1" in store and len(pos):
        st = store[(store["n1"] >= 0) & store["b"].isin(BUDGETS)][["tier", "split", "T", "b", "n1", "system"]]
        m = st.merge(pos[["tier", "split", "T", "b", "n1"]], on=["tier", "split", "T", "b"], suffixes=("", "_data"))
        bad = m[m["n1"] != m["n1_data"]]
        if len(bad):
            R.fail(f"{len(bad)} store rows whose probe positives differ from the data prefix (probe views such as "
                   f"enriched or alert-driven orders must not be written to the main grid), e.g. "
                   f"{bad.head(3).to_dict('records')}")
        else:
            R.ok(f"probe positives recorded in {len(m)} store rows equal the nested prefix counts")
    nb = pos[pos["b"].isin(BUDGETS) & (pos["b"] > 0)]
    one = nb[(nb["n1"] == 0) | (nb["n0"] == 0)]
    R.info(f"probes holding a single class: {len(one)} of {len(nb)} (tier, split, newcomer, budget) cells")
    few = nb[np.minimum(nb["n1"], nb["n0"]) < 3]
    R.info(f"probes with fewer than 3 flows of a class (local tree returns the probe prevalence): {len(few)}")
    check_heart(R, store)
    for stem, tiers_ in (("tab_probe_positives", ["R", "H"]), ("tab_probe_positives_variants", VARIANT_TABLE_TIERS)):
        if not any(t in set(pos["tier"]) for t in tiers_):
            continue
        new = positive_table(pos, tiers_, stem)
        path = os.path.join(TABLES, f"{stem}.tex")
        old = open(path).read() if os.path.exists(path) else None
        os.makedirs(TABLES, exist_ok=True)
        with open(path, "w") as f:
            f.write(new)
        R.ok(f"{stem}.tex rebuilt from the data files" + ("" if old in (None, new) else " (content changed: recompile the manuscript)"))
    return pos


def check_heart(R, store):
    hp = os.path.join(ROOT, "data", "heart")
    if not (os.path.isdir(hp) and store is not None):
        return
    sizes = {}
    for s in range(N_SPLITS):
        for f in glob.glob(os.path.join(hp, f"split{s}", "*.npz")):
            sizes[(s, os.path.splitext(os.path.basename(f))[0])] = len(np.load(f, allow_pickle=True)["y_probe"])
    hs = store[store["tier"] == "heart"]
    over = [r for r in hs[["split", "T", "b"]].itertuples(index=False)
            if (r.split, r.T) in sizes and r.b > sizes[(r.split, r.T)] and r.b != CEIL_B]
    if sizes:
        R.info(f"heart check (clinical tier): probe pools {min(sizes.values())}-{max(sizes.values())} flows")
    if over:
        R.fail(f"heart rows with a budget above the probe pool: {len(over)}")
    elif len(hs):
        R.ok(f"heart check: {len(hs)} store rows, none with a budget above its probe pool")


def positive_table(pos, tiers, stem):
    rep = pos[pos["split"].isin(REPORT_SPLITS) & pos["b"].isin([b for b in BUDGETS if b > 0]) & pos["tier"].isin(tiers)]
    g = rep.groupby(["tier", "T", "b"])["n1"].agg(["min", "max"]).reset_index()
    bs = [b for b in BUDGETS if b > 0]
    variants = stem.endswith("variants")
    cap = ("Attack flows contained in the probe of each newcomer at every label budget (minimum and maximum over "
           "the four reported splits). The probe of budget $b$ is the first $b$ flows of a fixed random order, so "
           "smaller probes are contained in larger ones.")
    if variants:
        cap = ("Attack flows in the probes of the data variants (conflicting vectors kept, Rc and Hc; temporal "
               "newcomer roles, Rt), minimum and maximum over the four reported splits.")
    lines = ["% source: data (experiments/check_consistency.py)",
             "\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{cap}}}",
             f"\\label{{tab:{stem.replace('tab_', '').replace('_', '-')}}}",
             "\\begin{tabular}{ll" + "r" * len(bs) + "}", "\\toprule",
             "Tier & Newcomer & " + " & ".join(f"$b={b}$" for b in bs) + " \\\\", "\\midrule"]
    present = [t for t in tiers if t in set(g["tier"])]
    for i, tier in enumerate(present):
        for T in CORPORA[tier]:
            cells = []
            for b in bs:
                r = g[(g.tier == tier) & (g["T"] == T) & (g.b == b)]
                if not len(r):
                    cells.append("--")
                    continue
                lo, hi = int(r["min"].iloc[0]), int(r["max"].iloc[0])
                cells.append(f"{lo}" if lo == hi else f"{lo}--{hi}")
            lines.append(f"{tier} & {T} & " + " & ".join(cells) + " \\\\")
        if i < len(present) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- (c)
def expected_budgets(system):
    if system in ("Coalition ceiling", "Local ceiling"):
        return {CEIL_B}
    if system in ("Local only", "Local tree only"):
        return set(b for b in BUDGETS if b > 0)
    return set(BUDGETS)


def all_configs(tier):
    cs = CORPORA[tier]
    out = set()
    for T in cs:
        others = peers_of(tier, T)
        for k in range(1, len(others) + 1):
            for S in itertools.combinations(others, k):
                out.add((T, "+".join(S)))
    return out


def check_store(R, store):
    R.section("(c) store keys, reported splits and coverage")
    if store is None:
        R.final_fail("no store")
        return
    if store.duplicated(KEY).sum():
        R.fail(f"{int(store.duplicated(KEY).sum())} duplicate keys in the store")
    else:
        R.ok(f"no duplicate keys among {len(store)} rows")
    tiers = [t for t in sorted(store["tier"].unique()) if t in CORPORA and t != "heart"]
    R.info(f"tiers in store: {sorted(store['tier'].unique())}; systems: {store['system'].nunique()}")
    gaps = []
    for tier in tiers:
        dt = store[store["tier"] == tier]
        miss_splits = sorted(set(REPORT_SPLITS) - set(dt["split"]))
        if miss_splits:
            R.final_fail(f"tier {tier}: reported splits missing from the store: {miss_splits}")
        full = all_configs(tier)
        for system in sorted(dt["system"].unique()):
            d = dt[dt["system"] == system]
            for s in sorted(set(d["split"])):
                ds = d[d["split"] == s]
                for b in sorted(expected_budgets(system)):
                    got = set(zip(ds[ds["b"] == b]["T"], ds[ds["b"] == b]["S"]))
                    miss = full - got
                    if miss:
                        gaps.append(dict(tier=tier, system=system, split=s, b=b, missing=len(miss)))
            absent = sorted(set(REPORT_SPLITS) - set(d["split"]))
            if absent and not miss_splits:
                gaps.append(dict(tier=tier, system=system, split=-1, b=-1, missing=len(absent) * len(full)))
    gp = pd.DataFrame(gaps, columns=["tier", "system", "split", "b", "missing"])
    if not RELEASE:
        gp.to_csv(os.path.join(ROOT, "results", "repro", "coverage_gaps.csv"), index=False)
    if len(gp):
        agg = gp.groupby(["tier", "system"])["missing"].sum().sort_values(ascending=False)
        R.final_fail(f"coverage gaps in {len(gp)} (tier, system, split, budget) cells; missing configurations: "
                     + ", ".join(f"{t}/{s}: {v}" for (t, s), v in agg.head(10).items())
                     + (" ..." if len(agg) > 10 else "") + " (results/repro/coverage_gaps.csv)")
    else:
        R.ok("every system present in a tier covers every configuration of that tier at every expected budget")


# --------------------------------------------------------------------------- (d)
def provenance(path):
    """('cells', sidecar) | ('script', cmd) | ('data', None) | ('none', None) | ('declared', text) | (None, None)."""
    try:
        first = open(path).read().lstrip().splitlines()[0].strip()
    except (OSError, IndexError):
        return None, None
    m = re.match(r"%\s*source:\s*(.*)$", first, re.I)
    if not m:
        g = re.match(r"%\s*generated by\s+(\S+\.py)(.*)$", first, re.I)
        if g:
            return "script", g.group(1)
        return None, None
    s = m.group(1).strip()
    c = re.search(r"([\w.\-/]+\.cells\.json)", s)
    if c:
        return "cells", c.group(1).strip()
    if s.lower().startswith("script"):
        return "script", s[len("script"):].strip()
    if s.lower().startswith("data"):
        return "data", None
    if s.lower().startswith("none"):
        return "none", None
    return "declared", s


def check_cells(R, store, stem, cells, text, seen):
    bad = 0
    for c in cells:
        if c["text"] not in text:
            bad += 1
            R.fail(f"{stem}: recorded cell text {c['text']} does not occur in the table")
        if c.get("agg") == "skip":
            continue
        try:
            if c.get("kind", "store") == "store":
                if store is None:
                    continue
                v = recompute(store, c["metric"], c["query"], c["agg"])
                key = json.dumps(["store", c["metric"], c["query"], c["agg"]], sort_keys=True)
            else:
                v = recompute_file(c["path"], c.get("where"), c["col"], c.get("agg", "value")) * c.get("scale", 1.0)
                key = json.dumps(["file", c["path"], c.get("where"), c["col"], c.get("agg"), c.get("scale", 1.0)],
                                 sort_keys=True)
        except Exception as e:
            bad += 1
            R.fail(f"{stem}: cell {c.get('query', c.get('where'))} cannot be recomputed ({e})")
            continue
        txt = fmt_value(v, c["digits"], signed=c.get("signed", False), sep=c.get("sep", False))
        if txt != c["text"]:
            bad += 1
            if bad <= 10:
                R.fail(f"{stem}: cell {c.get('query', c.get('where'))} {c.get('metric', c.get('col'))} prints "
                       f"{c['text']}, recomputation gives {txt}")
        seen.setdefault(key, {}).setdefault(c["text"], set()).add(stem)
    return bad


def scratch_root():
    """Release mode: a scratch copy of the package in which generator scripts may write freely."""
    if "root" not in _SCRATCH:
        import tempfile
        tmp = tempfile.mkdtemp(prefix="vane_check_")
        dst = os.path.join(tmp, "pkg")
        shutil.copytree(ROOT, dst, symlinks=True,
                        ignore=shutil.ignore_patterns("archive", "dist", "logs", "cache", "data_raw", ".git", "__pycache__"))
        _SCRATCH["root"] = dst
    return _SCRATCH["root"]


def regenerate_release(R, cmd, paths):
    """Run a generator in the scratch copy and compare its outputs with the package's files (nothing written here)."""
    root = scratch_root()
    argv = cmd.split()
    env = dict(os.environ, OMP_NUM_THREADS="1", VANE_ROOT=root, VANE_RELEASE="1")
    try:
        r = subprocess.run([sys.executable, *argv], cwd=root, env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        R.fail(f"generator {cmd} timed out")
        return
    if r.returncode == 3:
        R.skip(f"{cmd}: needs inputs that are not stored ({r.stderr.strip().splitlines()[-1:] if r.stderr else ''})")
        return
    if r.returncode != 0:
        R.fail(f"generator {cmd} exited with {r.returncode}: {r.stderr.strip().splitlines()[-1:]}")
        return
    changed = []
    for p in paths:
        q = os.path.join(root, os.path.relpath(p, ROOT))
        new = open(q).read() if os.path.exists(q) else None
        old = open(p).read() if os.path.exists(p) else None
        if new != old:
            changed.append(os.path.basename(p))
    if changed:
        R.fail(f"{cmd}: regenerated output differs from the packaged file: {changed} (fresh versions in {root})")
    else:
        R.ok(f"{cmd}: regenerated {len(paths)} file(s) in a scratch copy, identical to the packaged versions")


def regenerate(R, cmd, paths):
    """Run a generator command and compare the given output files; originals are restored and the fresh
    versions kept as <file>.fresh when they differ."""
    if RELEASE:
        return regenerate_release(R, cmd, paths)
    before = {p: open(p).read() if os.path.exists(p) else None for p in paths}
    argv = cmd.split()
    script = argv[0]
    if not os.path.exists(os.path.join(ROOT, script)):
        R.fail(f"generator {script} not found (declared by {', '.join(os.path.basename(p) for p in paths)})")
        return
    env = dict(os.environ, OMP_NUM_THREADS="1")
    try:
        r = subprocess.run([sys.executable, *argv], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        R.fail(f"generator {cmd} timed out")
        return
    if r.returncode != 0:
        R.fail(f"generator {cmd} exited with {r.returncode}: {r.stderr.strip().splitlines()[-1:]}")
        return
    changed = []
    for p in paths:
        new = open(p).read() if os.path.exists(p) else None
        if new != before[p]:
            changed.append(os.path.basename(p))
            with open(p + ".fresh", "w") as f:
                f.write(new or "")
            if before[p] is not None:
                with open(p, "w") as f:
                    f.write(before[p])
    if changed:
        R.fail(f"{cmd}: regenerated output differs from the file in the manuscript: {changed} (see *.fresh)")
    else:
        R.ok(f"{cmd}: regenerated {len(paths)} file(s), identical to the manuscript versions")


def check_numbers_and_tables(R, store):
    R.section("(d) macros and tables versus their sources")
    seen = {}
    # numbers.tex (sidecar numbers.json)
    jpath = os.path.join(ROOT, "paper", "numbers.json")
    tpath = os.path.join(ROOT, "paper", "numbers.tex")
    if os.path.exists(jpath) and os.path.exists(tpath):
        items = json.load(open(jpath))
        tex = open(tpath).read()
        defined = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", tex))
        bad = n_rec = 0
        esc = lambda t: t.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")  # noqa: E731
        for name, it in items.items():
            if defined.get(name) != esc(it["text"]):
                bad += 1
                R.fail(f"numbers.tex macro \\{name} does not match numbers.json")
                continue
            sp = it.get("spec", {})
            try:
                if it["kind"] == "store" and store is not None:
                    v = recompute(store, sp["metric"], sp["query"], sp["agg"])
                    key = json.dumps(["store", sp["metric"], sp["query"], sp["agg"]], sort_keys=True)
                elif it["kind"] == "file_text":
                    if "keys" in sp:
                        obj = json.load(open(os.path.join(ROOT, sp["path"])))
                        for k in sp["keys"]:
                            obj = obj[k]
                        val = str(obj)
                    else:
                        from store import load_table
                        d = load_table(sp["path"])
                        for c_, v_ in sp["where"].items():
                            d = d[d[c_].astype(str) == str(v_)]
                        val = str(d[sp["col"]].iloc[0])
                    n_rec += 1
                    if val != it["text"]:
                        bad += 1
                        R.fail(f"\\{name} prints {it['text']} but {sp['path']} gives {val}")
                    continue
                elif it["kind"] == "file":
                    v = recompute_file(sp["path"], sp.get("where"), sp["col"], sp.get("agg", "value")) * sp.get("scale", 1.0)
                    key = json.dumps(["file", sp["path"], sp.get("where"), sp["col"], sp.get("agg"),
                                      sp.get("scale", 1.0)], sort_keys=True)
                else:
                    continue
            except Exception as e:
                bad += 1
                R.fail(f"\\{name} cannot be recomputed ({e})")
                continue
            n_rec += 1
            txt = fmt_value(v, sp["digits"], signed=sp.get("signed", False), sep=sp.get("sep", False))
            if txt != it["text"]:
                bad += 1
                if bad <= 20:
                    R.fail(f"\\{name} prints {it['text']} but recomputation gives {txt}")
            seen.setdefault(key, {}).setdefault(it["text"], set()).add("numbers.tex")
        undeclared = set(defined) - set(items)
        if undeclared:
            R.fail(f"numbers.tex defines macros absent from numbers.json: {sorted(undeclared)[:10]}")
        if not bad:
            R.ok(f"{len(items)} macros in numbers.tex agree with numbers.json; {n_rec} recomputed from the store "
                 f"or results files")
        try:
            import make_numbers as mn
            M = mn.Macros()
            mn.manifest_macros(M)
            n_cache = 0
            if has_cache(ROOT):
                mn.cache_macros(M)
            else:
                n_cache = sum(1 for v in items.values() if v.get("kind") == "cache")
                R.skip(f"{n_cache} cache macros (zero-shot inversion counts) not recomputed: the scorer cache is not stored")
            stale = [k for k, v in M.items.items() if k in items and items[k]["text"] != v["text"]]
            missing = [k for k in M.items if k not in items]
            if stale or missing:
                R.fail(f"data/cache macros stale: {stale[:10]} missing: {missing[:10]} (rerun make_numbers.py)")
            else:
                R.ok(f"{len(M.items)} data and cache macros recomputed from MANIFEST.json"
                     + (" and the scorer cache" if not n_cache else ""))
        except Exception as e:  # pragma: no cover
            R.warn(f"could not recompute data/cache macros: {e}")
    else:
        R.final_fail("paper/numbers.tex or numbers.json not generated")
    # other macro files in paper/ (generated by a script named in their first line)
    scripted = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "paper", "*.tex"))):
        if os.path.basename(p) in ("numbers.tex", "main.tex"):
            continue
        txt = open(p).read()
        if "\\newcommand" not in txt:
            continue
        kind, val = provenance(p)
        if kind == "script":
            scripted.setdefault(val, []).append(p)
        else:
            R.final_fail(f"{os.path.basename(p)} defines macros without a generator line "
                         f"('% source: script <path>' or '% generated by <path>')")
    # tables
    files = sorted(glob.glob(os.path.join(TABLES, "*.tex")))
    counts = {}
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        kind, val = provenance(p)
        counts[kind or "missing"] = counts.get(kind or "missing", 0) + 1
        txt = open(p).read()
        if kind == "cells":
            side = os.path.join(TABLES, os.path.basename(val))
            if not os.path.exists(side):
                R.fail(f"{stem}.tex names {val} but the sidecar does not exist")
                continue
            cells = json.load(open(side))
            bad = check_cells(R, store, stem, cells, txt, seen)
            if not bad:
                R.ok(f"{stem}: {len(cells)} cells recomputed")
        elif kind == "script":
            scripted.setdefault(val, []).append(p)
        elif kind == "data":
            if not stem.startswith("tab_probe_positives"):
                R.warn(f"{stem}: '% source: data' is reserved for tables rebuilt by this checker")
        elif kind == "none":
            if re.search(r"(?<![\w.])0\.\d{2,}", txt):
                R.warn(f"{stem}: declared '% source: none' but prints decimal values")
        elif kind == "declared":
            R.final_fail(f"{stem}: provenance '{val[:60]}' names a source but has no cells sidecar or script")
        else:
            R.final_fail(f"{stem}: no '% source:' line (missing provenance)")
    R.info("table provenance: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    # regeneration of script-sourced files
    if scripted:
        if REGEN:
            for cmd, paths in sorted(scripted.items()):
                regenerate(R, cmd, paths)
        else:
            R.info(f"{sum(len(v) for v in scripted.values())} file(s) from {len(scripted)} generator script(s) "
                   f"not regenerated (run with --regen or --final)")
    clash = {k: v for k, v in seen.items() if len(v) > 1}
    if clash:
        for k, v in list(clash.items())[:10]:
            where = "; ".join(f"{t} in {sorted(s)}" for t, s in v.items())
            R.fail(f"one query printed with different values: {where} [{k[:120]}]")
    else:
        R.ok("identical queries print identical values across numbers.tex and all verified tables")


# --------------------------------------------------------------------------- (e)
def check_manifest(R):
    R.section("(e) MANIFEST.json versus the data files")
    man = json.load(open(os.path.join(ROOT, "data", "MANIFEST.json")))
    bad = n = n_absent = 0
    described = []
    for key, tm in man.get("tiers", {}).items():
        if key == "heart" or not isinstance(tm, dict):
            continue
        ddir = os.path.join(ROOT, "data", key)
        if not os.path.isdir(ddir):
            R.warn(f"manifest describes tier {key} but data/{key} does not exist")
            continue
        described.append(key)
        for c, cm in tm.items():
            if not isinstance(cm, dict) or "splits" not in cm:
                continue
            plan = cm.get("role_plan", {})
            for s, sp in cm["splits"].items():
                p = os.path.join(ddir, f"split{s}", f"{c}.npz")
                if not os.path.exists(p):
                    if RELEASE:
                        n_absent = n_absent + 1
                        continue
                    bad += 1
                    R.fail(f"{key} split{s} {c}: data file missing")
                    continue
                d = np.load(p, allow_pickle=True)
                idx = []
                for r in ROLES:
                    if r not in sp:
                        continue
                    y = d[f"y_{r}"]
                    n += 1
                    if len(y) != sp[r]["n"] or len(d[f"X_{r}"]) != len(y):
                        bad += 1
                        R.fail(f"{key} split{s} {c} {r}: n={len(y)} vs manifest {sp[r]['n']}")
                    if abs(float(y.mean()) - sp[r]["attack_rate"]) > 1e-6:
                        bad += 1
                        R.fail(f"{key} split{s} {c} {r}: attack rate {y.mean():.6f} vs manifest {sp[r]['attack_rate']}")
                    if r in plan and (len(y) != plan[r]["benign"] + plan[r]["attack"] or int(y.sum()) != plan[r]["attack"]):
                        bad += 1
                        R.fail(f"{key} split{s} {c} {r}: class counts differ from the role plan")
                    if f"idx_{r}" in d.files:
                        idx.append(d[f"idx_{r}"])
                if idx:
                    allidx = np.concatenate(idx)
                    if len(np.unique(allidx)) != len(allidx):
                        bad += 1
                        R.fail(f"{key} split{s} {c}: roles share row indices")
    if n_absent:
        R.skip(f"{n_absent} processed data files not stored: role sizes and attack rates are "
               "not recounted; the role indices are checked below")
    if not bad and n:
        R.ok(f"{n} (tier, corpus, split, role) entries match the manifest for tiers {described}; roles disjoint")
    roles = man.get("roles", {})
    if roles.get("files"):
        import hashlib
        rb = []
        for f, meta in roles["files"].items():
            q = os.path.join(ROOT, roles.get("folder", "data/roles"), f)
            if not os.path.exists(q):
                rb.append(f"{f} missing")
                continue
            h = hashlib.sha256(open(q, "rb").read()).hexdigest()
            if h != meta.get("sha256"):
                rb.append(f"{f} SHA-256 differs")
        if rb:
            R.fail(f"role index files: {rb[:10]}")
        else:
            R.ok(f"{len(roles['files'])} role index files (data/roles) match their SHA-256 in MANIFEST.json")
    for t in INTRUSION_TIERS:
        if t in DATA_DIR or not tier_has_data(t):
            continue
        if t not in described:
            R.final_fail(f"data/{t} exists but MANIFEST.json does not describe it")
    R.info(f"{len(man.get('raw_files', {}))} raw files with SHA-256 recorded (verified by scripts/download_data.sh)")
    for tier in [t for t in INTRUSION_TIERS + ["heart"] if os.path.isdir(os.path.join(ROOT, "cache", t))]:
        for s in (splits_of(tier) if tier != "heart" else range(N_SPLITS)):
            p = os.path.join(ROOT, "cache", tier, f"split{s}", "scores.npz")
            if not os.path.exists(p):
                R.warn(f"scorer cache missing for {tier} split{s}")
                continue
            if tier == "heart":
                continue
            for c in CORPORA[tier]:
                q = os.path.join(ROOT, "cache", tier, f"split{s}", f"local_{c}.npz")
                if not os.path.exists(q):
                    R.warn(f"local channel cache missing for {tier} split{s} {c}")
                    continue
                L = np.load(q)
                yp = npz(tier, s, c)["y_probe"]
                for b in BUDGETS[1:]:
                    k = f"{b}|n1"
                    if k in L.files and int(L[k][0]) != int(yp[:b].sum()):
                        R.fail(f"local cache {tier} split{s} {c} b={b} counted {int(L[k][0])} positives, data prefix "
                               f"has {int(yp[:b].sum())}")


# --------------------------------------------------------------------------- (f) (g) (h) (i)
def check_catalog(R):
    R.section("(f) results catalogue")
    cat = build_catalog(write=not RELEASE)
    if RELEASE:
        shipped = pd.read_csv(os.path.join(ROOT, "results", "repro", "results_catalog.csv"))
        present = cat[cat["path"].map(lambda q: os.path.exists(os.path.join(ROOT, q)))]
        sh = shipped.set_index("path")
        diff = [q for q, h in zip(present["path"], present["sha256"]) if q not in sh.index or sh.at[q, "sha256"] != h]
        absent = sorted(set(shipped["path"]) - set(present["path"]))
        if diff:
            R.fail(f"{len(diff)} results files differ from their SHA-256 in results/repro/results_catalog.csv: {diff[:10]}")
        else:
            R.ok(f"{len(present)} shipped results files match their SHA-256 in results/repro/results_catalog.csv")
        if absent:
            R.skip(f"{len(absent)} catalogued results files not stored: {absent[:5]}")
    if not len(cat):
        R.warn("no analysis result files found")
        return
    unread = cat[~cat["readable"].astype(bool)]
    is_empty = (unread["bytes"] == 0) | (unread["error"].astype(str) == "EmptyDataError")
    empty = unread[is_empty]
    broken = unread[~is_empty]
    if len(empty):
        R.final_fail(f"empty result files (a producer may still be writing them): {empty['path'].tolist()[:10]}")
    if len(broken):
        R.fail(f"unreadable result files: {broken['path'].tolist()[:10]}")
    per = cat.groupby("folder").size()
    R.ok(f"{len(cat)} files catalogued with SHA-256 (results/repro/results_catalog.csv): "
         + ", ".join(f"{k} {v}" for k, v in per.items()))
    for q in ["q1", "q2", "q3_signcost", "q4", "q5", "tuning"]:
        if q not in set(cat["folder"]):
            R.final_fail(f"results/{q} is empty or missing")
    # every results file named by a sidecar must exist
    named = set()
    for side in glob.glob(os.path.join(TABLES, "*.cells.json")):
        for c in json.load(open(side)):
            if c.get("kind") == "file":
                named.add(c["path"])
    jpath = os.path.join(ROOT, "paper", "numbers.json")
    if os.path.exists(jpath):
        for it in json.load(open(jpath)).values():
            if it.get("kind") == "file":
                named.add(it["spec"]["path"])
    missing = [p for p in named if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        R.fail(f"results files named by provenance records are missing: {missing[:10]}")
    elif named:
        R.ok(f"{len(named)} results files named by provenance records exist")


def check_figures(R):
    R.section("(g) figures")
    try:
        import make_figure_index as mfi
        rows, missing = mfi.build_index()
        if RELEASE:
            idx = os.path.join(ROOT, "results", "figures", "INDEX.md")
            old = {ln.split("|")[1].strip(): ln for ln in open(idx).read().splitlines()
                   if ln.startswith("| `")} if os.path.exists(idx) else {}
            new = {}
            for r in rows:
                new[f"`{r['figure']}`"] = mfi.format_row(r)
            bad = [k for k in new if old.get(k) != new[k]]
            if bad:
                R.fail(f"figure index rows differ from results/figures/INDEX.md: {bad[:5]}")
            else:
                R.ok(f"results/figures/INDEX.md: the {len(new)} shipped figures are indexed as recorded")
            if set(old) - set(new):
                R.skip(f"{len(set(old) - set(new))} indexed figures not stored: {sorted(set(old) - set(new))[:5]}")
            out = idx
        else:
            out = mfi.write_index(rows, missing)
    except Exception as e:
        R.warn(f"figure index could not be built: {e}")
        return
    unknown = [r["figure"] for r in rows if r["how"] == "UNKNOWN"]
    if unknown:
        R.final_fail(f"figures without a known producer: {unknown[:10]}")
    if missing:
        R.final_fail(f"figures included by the manuscript but not found: {[m['figure'] for m in missing][:10]}")
    R.ok(f"{os.path.relpath(out, ROOT)}: {len(rows)} figures indexed, {len(unknown)} unknown, {len(missing)} missing")


def check_readme(R):
    R.section("(h) README defaults block")
    try:
        import update_readme as ur
    except Exception as e:
        R.warn(f"scripts/update_readme.py not importable: {e}")
        return
    cur = open(os.path.join(ROOT, "README.md")).read()
    new = ur.render(cur)
    if new == cur:
        R.ok("README defaults block matches results/tuning/split0_choices.json and src/vane.py")
    else:
        R.final_fail("README defaults block is stale (run python3 scripts/update_readme.py)")


def check_latex(R):
    R.section("(i) LaTeX logs")
    for name in ("main",):
        log = os.path.join(ROOT, "paper", f"{name}.log")
        pdf = os.path.join(ROOT, "paper", f"{name}.pdf")
        if not os.path.exists(log):
            R.info(f"paper/{name}.log not present")
            continue
        txt = open(log, errors="ignore").read()
        issues = {
            "undefined references": len(re.findall(r"Reference `[^']+' on page \d+ undefined", txt)),
            "undefined citations": len(re.findall(r"Citation `[^']+' on page \d+ undefined", txt)),
            "undefined control sequences": txt.count("Undefined control sequence"),
            "missing files": len(re.findall(r"File `[^']+' not found", txt)),
        }
        bad = {k: v for k, v in issues.items() if v}
        stale = os.path.exists(pdf) and any(os.path.getmtime(p) > os.path.getmtime(pdf)
                                            for p in glob.glob(os.path.join(ROOT, "paper", "**", "*.tex"), recursive=True))
        if bad:
            R.final_fail(f"paper/{name}: " + ", ".join(f"{v} {k}" for k, v in bad.items()))
        else:
            R.ok(f"paper/{name}.log: no undefined references, citations, control sequences or missing files")
        if stale:
            R.info(f"paper/{name}.pdf is older than some .tex source; recompile before release")


def main():
    strict = "--strict" in sys.argv
    R = Report()
    R.lines.append("Consistency report (experiments/check_consistency.py" + (" --final" if FINAL else "")
                   + (" --regen" if REGEN and not FINAL else "") + (" --release" if RELEASE else "") + ")")
    store = None
    if RELEASE:
        R.info("release mode: read-only; data arrays " + ("present" if has_data_arrays(ROOT) else "absent")
               + ", scorer cache " + ("present" if has_cache(ROOT) else "absent"))
    try:
        sp = os.path.join(ROOT, "results", "store.parquet")
        if RELEASE and os.path.exists(sp):
            store = pd.read_parquet(sp)
            R.info(f"store read as shipped: {len(store)} rows")
            if glob.glob(os.path.join(ROOT, "results", "grid", "*.parquet")):
                rebuilt = build_store(write=False, verbose=False)
                cols = [c for c in rebuilt.columns if c in store.columns]
                same = len(rebuilt) == len(store) and rebuilt[cols].reset_index(drop=True).equals(
                    store[cols].reset_index(drop=True))
                (R.ok if same else R.fail)("store rebuilt from the shipped grid files "
                                           + ("equals" if same else "differs from") + " results/store.parquet")
            else:
                R.skip("grid files not stored: the store is not rebuilt")
        elif "--no-rebuild" in sys.argv and os.path.exists(sp):
            store = pd.read_parquet(sp)
            R.info(f"store read without rebuilding (--no-rebuild): {len(store)} rows")
        else:
            store = build_store(write=True, verbose=False)
            R.info(f"store rebuilt: {len(store)} rows")
    except FileNotFoundError:
        R.final_fail("no grid results")
    except Exception as e:
        R.fail(f"store could not be built: {e}")
    check_budgets_and_positives(R, store)
    check_store(R, store)
    check_numbers_and_tables(R, store)
    check_manifest(R)
    check_catalog(R)
    check_figures(R)
    check_readme(R)
    check_latex(R)
    R.lines.append("")
    R.lines.append(f"SUMMARY: {R.n_fail} FAIL, {R.n_warn} WARN" + (f", {getattr(R, 'n_skip', 0)} SKIP" if RELEASE else ""))
    out = os.path.join(ROOT, "results", "repro", "consistency_report.txt")
    if "--out" in sys.argv:
        out = sys.argv[sys.argv.index("--out") + 1]
    elif RELEASE:
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "consistency_report_release.txt")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(R.lines) + "\n")
    if RELEASE:
        R.lines.append(f"(report written to {out})")
    print("\n".join(R.lines))
    sys.exit(1 if R.n_fail or (strict and R.n_warn) else 0)


if __name__ == "__main__":
    main()
