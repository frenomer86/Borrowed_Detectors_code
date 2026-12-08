"""Data preparation for the revised study (owner: A5).

Builds two tiers of independent captures plus a small cross-domain check:
  Tier R  NetFlow-v3 rendering of four distinct captures, ~46 shared flow features
          corpora: UNSW (NF-UNSW-NB15-v3), BOT (NF-BoT-IoT-v3), TON (NF-ToN-IoT-v3),
                   C18 (NF-CSE-CIC-IDS2018-v3)
  Tier H  heterogeneous extraction pipelines, six coarse volume features
          corpora: NSL (NSL-KDD), UNSW (UNSW-NB15 partitions), TON (NF-ToN-IoT-v3, coarse),
                   C17 (CIC-IDS2017)
  heart   UCI heart disease, four hospitals (cleveland, hungarian, switzerland, va)

Usage:  OMP_NUM_THREADS=1 nice -n 5 python3 src/vane_data.py [all|R|H|heart|evidence]
Outputs: data/{tier}/split{s}/{corpus}.npz, data/{tier}/features.json,
         data/MANIFEST.json, results/data/data_summary.csv, results/data/cross_corpus_overlap.csv
"""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Paths: the repository root (VANE_ROOT, default: the parent of src/) and the raw downloads (VANE_RAW, default:
# <repository root>/data_raw, where scripts/download_data.sh puts them; a symbolic link works).
ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("VANE_RAW") or os.path.join(ROOT, "data_raw")
RAWH = os.path.join(RAW, "h")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results", "data")

N_SPLITS = 5
POOL_CAP = 400_000            # rows per class drawn from a NetFlow-v3 file before dedup
ROLE = dict(train=30_000, hold=10_000, unl=20_000, probe=5_000, eval=20_000)
MEMBER_ROLES = ("train", "hold")
NEWCOMER_ROLES = ("unl", "probe", "eval")
MEMBER_CLIP = (0.2, 0.8)
NEWCOMER_CLIP = (0.05, 0.5)
MIN_PROBE = 500

NF_FILES = {
    "UNSW": "nf_unsw_v3.parquet",
    "BOT": "NF-BoT-IoT-v3.parquet",
    "TON": "NF-ToN-IoT-v3.parquet",
    "C18": "NF-CICIDS2018-v3.parquet",
}
# identifiers and absolute times are removed; durations are kept
NF_DROP = {
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS",
    "DNS_QUERY_ID",          # per-query transaction identifier, not behaviour
    "Label", "Attack",
}
TIME_COL = "FLOW_START_MILLISECONDS"
COARSE = ["log_dur", "log_fwd_bytes", "log_bwd_bytes", "log_tot_bytes",
          "fwd_share", "log_bytes_per_s"]

CAPTURE = {
    ("R", "UNSW"): ("UNSW-NB15 (NetFlow-v3)", "2015", "UNSW Canberra Cyber Range Lab"),
    ("R", "BOT"): ("BoT-IoT (NetFlow-v3)", "2018", "UNSW Canberra IoT testbed"),
    ("R", "TON"): ("ToN-IoT (NetFlow-v3)", "2019", "UNSW Canberra IoT/IIoT testbed"),
    ("R", "C18"): ("CSE-CIC-IDS2018 (NetFlow-v3)", "2018", "CSE/CIC AWS testbed"),
    ("H", "NSL"): ("NSL-KDD", "1998", "MIT Lincoln Laboratory DARPA testbed"),
    ("H", "UNSW"): ("UNSW-NB15 (Argus/Bro)", "2015", "UNSW Canberra Cyber Range Lab"),
    ("H", "TON"): ("ToN-IoT (NetFlow-v3, coarse)", "2019", "UNSW Canberra IoT/IIoT testbed"),
    ("H", "C17"): ("CIC-IDS2017 (CICFlowMeter)", "2017", "CIC UNB testbed"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------
# raw readers
# ----------------------------------------------------------------------------------
def nf_feature_columns():
    p = pq.ParquetFile(os.path.join(RAW, NF_FILES["UNSW"]))
    cols = [c for c in p.schema_arrow.names if c not in NF_DROP]
    common = set(cols)
    for f in NF_FILES.values():
        common &= set(pq.ParquetFile(os.path.join(RAW, f)).schema_arrow.names)
    return [c for c in cols if c in common]


def read_nf(corpus, seed):
    """Stratified Bernoulli pool (<= POOL_CAP per class) read row group by row group."""
    path = os.path.join(RAW, NF_FILES[corpus])
    pf = pq.ParquetFile(path)
    feats = nf_feature_columns()
    lab_all = pf.read(columns=["Label"]).column("Label").to_numpy()
    n1 = int(lab_all.sum()); n0 = int(len(lab_all) - n1)
    p = np.array([min(1.0, POOL_CAP / max(n0, 1)), min(1.0, POOL_CAP / max(n1, 1))])
    del lab_all
    rng = np.random.default_rng(seed)
    parts = []
    for g in range(pf.metadata.num_row_groups):
        # the start time is metadata for the temporal variant, never a feature
        t = pf.read_row_group(g, columns=feats + ["Label", "Attack", TIME_COL])
        y = t.column("Label").to_numpy()
        keep = rng.random(len(y)) < p[y]
        if keep.any():
            idx = np.flatnonzero(keep)
            sub = t.take(idx).to_pandas()
            parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    info = dict(file=NF_FILES[corpus], rows_raw=int(n0 + n1), attacks_raw=int(n1),
                natural_rate=n1 / (n0 + n1), pool_rows=int(len(df)),
                pool_inclusion_prob=dict(benign=float(p[0]), attack=float(p[1])))
    return df, feats, info


def coarse_features(dur_s, fwd, bwd):
    dur_s = np.clip(np.asarray(dur_s, float), 0, None)
    fwd = np.clip(np.asarray(fwd, float), 0, None)
    bwd = np.clip(np.asarray(bwd, float), 0, None)
    tot = fwd + bwd
    share = np.where(tot > 0, fwd / np.where(tot > 0, tot, 1.0), 0.5)
    return np.column_stack([
        np.log1p(dur_s), np.log1p(fwd), np.log1p(bwd), np.log1p(tot), share,
        np.log1p(tot / np.maximum(dur_s, 1e-6)),
    ]).astype(np.float32)


def read_nsl():
    cols = list(range(43))
    frames = []
    for f in ["KDD/KDDTrain+.txt", "KDD/KDDTest+.txt"]:
        frames.append(pd.read_csv(os.path.join(RAWH, f), header=None, usecols=[0, 4, 5, 41]))
    d = pd.concat(frames, ignore_index=True)
    fam = d[41].astype(str).str.strip().values
    y = (fam != "normal").astype(np.int8)
    fam = np.where(y == 1, fam, "benign")
    X = coarse_features(d[0].values, d[4].values, d[5].values)
    files = ["KDD/KDDTrain+.txt", "KDD/KDDTest+.txt"]
    return X, y, fam, dict(files=files, rows_raw=int(len(y)), attacks_raw=int(y.sum()),
                           natural_rate=float(y.mean()), pool_inclusion_prob=dict(benign=1.0, attack=1.0))


def read_unsw_orig():
    frames = []
    for f in ["unsw_test.csv", "unsw_train.csv"]:   # mirror names are swapped: 175,341 and 82,332 rows
        d = pd.read_csv(os.path.join(RAWH, f), usecols=["dur", "sbytes", "dbytes", "attack_cat", "label"],
                        encoding="utf-8-sig")
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    y = d["label"].astype(np.int8).values
    fam = d["attack_cat"].astype(str).str.strip().values
    fam = np.where(y == 1, fam, "benign")
    X = coarse_features(d["dur"].values, d["sbytes"].values, d["dbytes"].values)
    return X, y, fam, dict(files=["unsw_test.csv (175,341 rows, official training partition)",
                                  "unsw_train.csv (82,332 rows, official testing partition)"],
                           rows_raw=int(len(y)), attacks_raw=int(y.sum()), natural_rate=float(y.mean()),
                           pool_inclusion_prob=dict(benign=1.0, attack=1.0))


def read_cic17(seed):
    frames = []
    files = sorted(glob.glob(os.path.join(RAWH, "cic17_*.csv")))
    want = {"Flow Duration", "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Label"}
    for f in files:
        hdr = pd.read_csv(f, nrows=0, encoding="latin-1").columns
        use = [c for c in hdr if c.strip() in want]
        d = pd.read_csv(f, usecols=use, encoding="latin-1")
        d.columns = [c.strip() for c in d.columns]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    rows_raw = len(d)
    lab = d["Label"].astype(str).str.strip()
    y_raw = (lab != "BENIGN").astype(np.int8).values
    num = d[["Flow Duration", "Total Length of Fwd Packets", "Total Length of Bwd Packets"]].apply(
        pd.to_numeric, errors="coerce").values.astype(float)
    ok = np.isfinite(num).all(1) & (num >= 0).all(1)
    n_bad = int((~ok).sum())
    num, y, lab = num[ok], y_raw[ok], lab.values[ok]
    # stratified pool (<= POOL_CAP per class) for parity with the NetFlow tier
    rng = np.random.default_rng(seed)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    p = np.array([min(1.0, POOL_CAP / n0), min(1.0, POOL_CAP / n1)])
    keep = rng.random(len(y)) < p[y]
    num, y, lab = num[keep], y[keep], lab[keep]
    fam = np.where(y == 1, lab, "benign")
    X = coarse_features(num[:, 0] / 1e6, num[:, 1], num[:, 2])
    return X, y, fam, dict(files=[os.path.basename(f) for f in files], rows_raw=int(rows_raw),
                           attacks_raw=int(y_raw.sum()), natural_rate=float(y_raw.mean()),
                           dropped_nonfinite_or_negative=n_bad, pool_rows=int(len(y)),
                           pool_inclusion_prob=dict(benign=float(p[0]), attack=float(p[1])))


# ----------------------------------------------------------------------------------
# deduplication and roles
# ----------------------------------------------------------------------------------
def dedup(X, y, fam):
    """Drop every copy of a vector that occurs with both labels; keep one copy otherwise."""
    X = np.ascontiguousarray(X.astype(np.float32))
    df = pd.DataFrame(X)
    h = pd.util.hash_pandas_object(df, index=False).values
    t = pd.DataFrame({"h": h, "y": y})
    nl = t.groupby("h")["y"].nunique()
    conflict_h = nl.index[nl.values > 1]
    conflict = np.isin(h, conflict_h)
    keep = ~conflict
    X2, y2, f2 = X[keep], y[keep], fam[keep]
    dup = pd.DataFrame(X2).duplicated(keep="first").values
    X3, y3, f3 = X2[~dup], y2[~dup], f2[~dup]
    stats = dict(rows_before=int(len(y)), conflicting_rows_dropped=int(conflict.sum()),
                 conflicting_vectors=int(len(conflict_h)), exact_duplicates_dropped=int(dup.sum()),
                 rows_after=int(len(y3)), attacks_after=int(y3.sum()),
                 benign_after=int(len(y3) - y3.sum()))
    return X3, y3.astype(np.int8), f3, stats


def role_plan(n0, n1, natural):
    """Target counts per role and class; shrink non-probe roles if a class runs short."""
    rm = float(np.clip(natural, *MEMBER_CLIP))
    rn = float(np.clip(natural, *NEWCOMER_CLIP))
    rate = {r: (rm if r in MEMBER_ROLES else rn) for r in ROLE}
    probe1 = int(round(ROLE["probe"] * rn)); probe0 = ROLE["probe"] - probe1
    other = [r for r in ROLE if r != "probe"]
    need1 = sum(ROLE[r] * rate[r] for r in other)
    need0 = sum(ROLE[r] * (1 - rate[r]) for r in other)
    f = min(1.0, (n1 - probe1) / need1, (n0 - probe0) / need0)
    probe_size = ROLE["probe"]
    if f <= 0.05:   # cannot keep the probe at 5,000: shrink every role together
        f = min(n1 / (need1 + probe1), n0 / (need0 + probe0))
        probe_size = int(ROLE["probe"] * f)
    plan = {}
    for r in ROLE:
        size = probe_size if r == "probe" else int(ROLE[r] * min(f, 1.0))
        k1 = int(round(size * rate[r]))
        plan[r] = (size - k1, k1)
    return plan, dict(member_rate=rm, newcomer_rate=rn, shrink_factor=float(min(f, 1.0)))


def draw_roles(y, plan, seed):
    rng = np.random.default_rng(seed)
    i0 = rng.permutation(np.flatnonzero(y == 0))
    i1 = rng.permutation(np.flatnonzero(y == 1))
    p0 = p1 = 0
    out = {}
    for r in ["probe", "eval", "unl", "train", "hold"]:
        k0, k1 = plan[r]
        assert p0 + k0 <= len(i0) and p1 + k1 <= len(i1), (r, k0, k1, len(i0), len(i1))
        idx = np.concatenate([i0[p0:p0 + k0], i1[p1:p1 + k1]])
        p0 += k0; p1 += k1
        out[r] = rng.permutation(idx)          # random order; probe prefix = budget
    allidx = np.concatenate(list(out.values()))
    assert len(np.unique(allidx)) == len(allidx), "roles overlap"
    return out


def save_tier(tier, corpora, manifest):
    """corpora: dict name -> (X, y, fam, feats, info)."""
    os.makedirs(os.path.join(DATA, tier), exist_ok=True)
    feats = next(iter(corpora.values()))[3]
    with open(os.path.join(DATA, tier, "features.json"), "w") as f:
        json.dump(feats, f, indent=1)
    tm = manifest.setdefault("tiers", {}).setdefault(tier, {})
    for name, (X, y, fam, feats_c, info) in corpora.items():
        assert feats_c == feats
        n1 = int(y.sum()); n0 = int(len(y) - n1)
        plan, pinfo = role_plan(n0, n1, info["natural_rate"])
        pinfo["rate_source"] = "published corpus attack rate"
        if pinfo["shrink_factor"] < 0.2 or sum(plan["probe"]) < ROLE["probe"]:
            # deduplication left too few flows of one class for the published rate:
            # use the attack rate of the deduplicated corpus instead (documented in the manifest)
            plan, pinfo = role_plan(n0, n1, n1 / (n0 + n1))
            pinfo["rate_source"] = "attack rate after deduplication (published rate infeasible)"
        cm = dict(info); cm.update(pinfo)
        cm["role_plan"] = {r: dict(benign=plan[r][0], attack=plan[r][1]) for r in plan}
        cm["splits"] = {}
        for s in range(N_SPLITS):
            roles = draw_roles(y, plan, 1000 + s)
            d = {}
            sp = {}
            for r, idx in roles.items():
                d[f"X_{r}"] = X[idx]
                d[f"y_{r}"] = y[idx]
                d[f"fam_{r}"] = fam[idx].astype(str)
                d[f"idx_{r}"] = idx.astype(np.int64)
                sp[r] = dict(n=int(len(idx)), attack_rate=float(y[idx].mean()))
            assert len(roles["probe"]) >= MIN_PROBE
            os.makedirs(os.path.join(DATA, tier, f"split{s}"), exist_ok=True)
            np.savez_compressed(os.path.join(DATA, tier, f"split{s}", f"{name}.npz"), **d)
            cm["splits"][s] = sp
        tm[name] = cm
        log(tier, name, "saved", {r: sum(plan[r]) for r in plan}, pinfo)


# ----------------------------------------------------------------------------------
# tier builders
# ----------------------------------------------------------------------------------
def build_nf_pools(with_time=False):
    """Read each NetFlow-v3 file once; return rich and coarse versions (plus start times if asked)."""
    pools = {}
    for k, corpus in enumerate(NF_FILES):
        log("reading", corpus)
        df, feats, info = read_nf(corpus, seed=77 + k)
        y = df["Label"].astype(np.int8).values
        att = df["Attack"].astype(str).str.strip().values
        fam = np.where(y == 1, att, "benign")
        Xr = df[feats].astype(np.float64).values.astype(np.float32)
        Xc = coarse_features(df["FLOW_DURATION_MILLISECONDS"].values / 1000.0,
                             df["IN_BYTES"].values, df["OUT_BYTES"].values)
        pools[corpus] = (Xr, Xc, y, fam, feats, info)
        if with_time:
            pools[corpus] += (df[TIME_COL].values.astype(np.int64),)
        del df
    return pools


def corpus_families(fam):
    return int(len(np.unique(fam)))


def build(which="all"):
    os.makedirs(RES, exist_ok=True)
    mpath = os.path.join(DATA, "MANIFEST.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    summary = []
    if which in ("all", "R", "H"):
        pools = build_nf_pools()
    if which in ("all", "R"):
        corp = {}
        for c in ["UNSW", "BOT", "TON", "C18"]:
            Xr, Xc, y, fam, feats, info = pools[c]
            X, yy, ff, st = dedup(Xr, y, fam)
            info = dict(info); info["dedup"] = st
            corp[c] = (X, yy, ff, feats, info)
            log("R", c, st)
        manifest.setdefault("dedup", {})["R"] = {c: corp[c][4]["dedup"] for c in corp}
        save_tier("R", corp, manifest)
        _overlap("R", {c: corp[c][0] for c in corp})
        for c, (X, yy, ff, feats, info) in corp.items():
            summary.append(_summary_row("R", c, info, ff, len(feats)))
        del corp
    if which in ("all", "H"):
        corp = {}
        X, y, fam, info = read_nsl(); corp["NSL"] = (X, y, fam, info)
        X, y, fam, info = read_unsw_orig(); corp["UNSW"] = (X, y, fam, info)
        Xr, Xc, y, fam, feats, info = pools["TON"]
        info = dict(info); info["note"] = "coarse features from the same NetFlow-v3 pool as tier R"
        corp["TON"] = (Xc, y, fam, info)
        X, y, fam, info = read_cic17(seed=91); corp["C17"] = (X, y, fam, info)
        corp2 = {}
        for c, (X, y, fam, info) in corp.items():
            X2, y2, f2, st = dedup(X, y, fam)
            info = dict(info); info["dedup"] = st
            corp2[c] = (X2, y2, f2, COARSE, info)
            log("H", c, st)
        manifest.setdefault("dedup", {})["H"] = {c: corp2[c][4]["dedup"] for c in corp2}
        save_tier("H", corp2, manifest)
        _overlap("H", {c: corp2[c][0] for c in corp2})
        for c, (X, yy, ff, feats, info) in corp2.items():
            summary.append(_summary_row("H", c, info, ff, len(feats)))
    if which in ("all", "heart"):
        manifest.setdefault("tiers", {})["heart"] = build_heart()
    # raw file hashes
    raw = {}
    for f in sorted(glob.glob(os.path.join(RAW, "*.parquet")) + glob.glob(os.path.join(RAW, "*.csv"))
                    + glob.glob(os.path.join(RAWH, "*.csv")) + glob.glob(os.path.join(RAWH, "*.data"))
                    + glob.glob(os.path.join(RAWH, "KDD", "*.txt")) + glob.glob(os.path.join(RAWH, "*.zip"))):
        raw[os.path.relpath(f, RAW)] = dict(sha256=sha256(f), bytes=os.path.getsize(f))
    manifest["raw_files"] = raw
    manifest["sources"] = {
        "NetFlow-v3": "https://huggingface.co/datasets/keys-i/netFlow (mirror of UQ records 10.48610/6E0EDA1, 73C4EBC, 44D7C5E, ECE9B83)",
        "NSL-KDD": "https://huggingface.co/datasets/Mireu-Lab/NSL-KDD (Archives/KDD.zip: KDDTrain+.txt, KDDTest+.txt)",
        "UNSW-NB15": "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15 (training and testing partitions)",
        "CIC-IDS2017": "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017 (MachineLearningCVE CSV files)",
        "heart": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.*.data",
    }
    manifest["protocol"] = dict(n_splits=N_SPLITS, seeds=[1000 + s for s in range(N_SPLITS)], roles=ROLE,
                                member_rate_clip=MEMBER_CLIP, newcomer_rate_clip=NEWCOMER_CLIP,
                                pool_cap_per_class=POOL_CAP, nf_dropped_columns=sorted(NF_DROP))
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    if summary:
        sp = os.path.join(RES, "data_summary.csv")
        old = pd.read_csv(sp) if os.path.exists(sp) else pd.DataFrame()
        new = pd.DataFrame(summary)
        if len(old):
            old = old[~old.set_index(["tier", "corpus"]).index.isin(new.set_index(["tier", "corpus"]).index)]
        pd.concat([old, new]).sort_values(["tier", "corpus"]).to_csv(sp, index=False)


def _summary_row(tier, c, info, fam, nfeat):
    cap, years, lab = CAPTURE[(tier, c)]
    d = info["dedup"]
    return dict(tier=tier, corpus=c, capture=cap, year=years, testbed=lab,
                flows_raw=info["rows_raw"], flows_pool=d["rows_before"], flows_dedup=d["rows_after"],
                conflicting_dropped=d["conflicting_rows_dropped"], duplicates_dropped=d["exact_duplicates_dropped"],
                natural_attack_rate=round(info["natural_rate"], 4),
                dedup_attack_rate=round(d["attacks_after"] / d["rows_after"], 4),
                families=corpus_families(fam), features=nfeat)


def _overlap(tier, Xs):
    hs = {c: set(pd.util.hash_pandas_object(pd.DataFrame(X), index=False).values.tolist()) for c, X in Xs.items()}
    rows = []
    names = list(Xs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = len(hs[a] & hs[b])
            rows.append(dict(tier=tier, a=a, b=b, shared_vectors=inter, n_a=len(hs[a]), n_b=len(hs[b]),
                             frac_of_smaller=inter / min(len(hs[a]), len(hs[b]))))
    p = os.path.join(RES, "cross_corpus_overlap.csv")
    old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    if len(old):
        old = old[old.tier != tier]
    pd.concat([old, pd.DataFrame(rows)]).to_csv(p, index=False)
    log("overlap", tier, rows)


def build_heart():
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak",
            "slope", "ca", "thal"]
    os.makedirs(os.path.join(DATA, "heart"), exist_ok=True)
    with open(os.path.join(DATA, "heart", "features.json"), "w") as f:
        json.dump(cols, f, indent=1)
    out = {}
    for site in ["cleveland", "hungarian", "switzerland", "va"]:
        d = pd.read_csv(os.path.join(RAWH, f"heart_{site}.data"), header=None, na_values="?")
        X = d.iloc[:, :13].values.astype(np.float32)
        y = (d.iloc[:, 13].values > 0).astype(np.int8)
        fam = np.where(y == 1, "disease", "benign")
        np.savez_compressed(os.path.join(DATA, "heart", f"{site}.npz"), X=X, y=y)
        n = len(y)
        sm = {}
        for s in range(N_SPLITS):
            rng = np.random.default_rng(1000 + s)
            pm = rng.permutation(n)                       # member roles
            ntr = int(round(0.6 * n)); nho = int(round(0.2 * n))
            roles = {"train": pm[:ntr], "hold": pm[ntr:ntr + nho]}
            pn = rng.permutation(n)                       # newcomer roles
            nev = int(round(0.4 * n)); npr = min(int(round(0.4 * n)), 500)
            roles["eval"] = pn[:nev]; roles["probe"] = pn[nev:nev + npr]; roles["unl"] = pn[nev + npr:]
            dd = {}
            for r, idx in roles.items():
                dd[f"X_{r}"] = X[idx]; dd[f"y_{r}"] = y[idx]; dd[f"fam_{r}"] = fam[idx].astype(str)
                dd[f"idx_{r}"] = idx.astype(np.int64)
            for a in ["eval", "probe", "unl"]:
                for b in ["eval", "probe", "unl"]:
                    if a < b:
                        assert not set(roles[a]) & set(roles[b])
            os.makedirs(os.path.join(DATA, "heart", f"split{s}"), exist_ok=True)
            np.savez_compressed(os.path.join(DATA, "heart", f"split{s}", f"{site}.npz"), **dd)
            sm[s] = {r: dict(n=int(len(i)), positive_rate=float(y[i].mean())) for r, i in roles.items()}
        out[site] = dict(rows=int(n), positive_rate=float(y.mean()),
                         missing_by_feature={c: int(np.isnan(X[:, j]).sum()) for j, c in enumerate(cols)},
                         splits=sm)
        log("heart", site, n, float(y.mean()))
    return out


def verify_roles(tier, corpora):
    """Independent re-check that no row index appears in two roles of a corpus within a split."""
    bad = 0
    for s in range(N_SPLITS):
        for c in corpora:
            z = np.load(os.path.join(DATA, tier, f"split{s}", f"{c}.npz"))
            idx = np.concatenate([z[f"idx_{r}"] for r in ROLE])
            bad += len(idx) - len(np.unique(idx))
    return bad


# ----------------------------------------------------------------------------------
# Data variants Rc, Hc and Rt
#   Rc, Hc  conflicting vectors kept: copies with the same (vector, label) are collapsed to one row,
#           every distinct (vector, label) pair is kept, so a vector may appear once per label
#   Rt      tier R with time-ordered newcomer roles (unl and probe pool early, eval late)
# ----------------------------------------------------------------------------------
TIME_TRIM = 0.001        # time range = [q_0.001, q_0.999] of a corpus's start times
TIME_CUT = 0.6           # unl/probe from the earliest 60% of that range, eval from the latest 40%
MIN_SHRINK = 0.25        # below this shrink factor a time block uses its own attack rate
TIERS_R2 = ("Rc", "Hc", "Rt")
PROVENANCE = {
    # (tier, corpus): capture, rendering, laboratory, capture_cluster, lab_cluster, shares_records_with
    ("R", "UNSW"): ("UNSW-NB15", "NetFlow-v3 (nProbe, UQ)", "UNSW Canberra Cyber Range Lab", "UNSW-NB15", "UNSW-Canberra", "H/UNSW same capture, other rendering"),
    ("R", "BOT"): ("BoT-IoT", "NetFlow-v3 (nProbe, UQ)", "UNSW Canberra Cyber Range Lab", "BoT-IoT", "UNSW-Canberra", ""),
    ("R", "TON"): ("ToN-IoT", "NetFlow-v3 (nProbe, UQ)", "UNSW Canberra Cyber Range and IoT Labs", "ToN-IoT", "UNSW-Canberra", "H/TON same NetFlow-v3 records and same sampled pool"),
    ("R", "C18"): ("CSE-CIC-IDS2018", "NetFlow-v3 (nProbe, UQ)", "CIC (UNB) and CSE, AWS testbed", "CSE-CIC-IDS2018", "CIC-UNB", ""),
    ("H", "NSL"): ("DARPA 1998 (KDD Cup 99, NSL-KDD subset)", "KDD connection features", "MIT Lincoln Laboratory (NSL-KDD selection at UNB)", "NSL-KDD", "MIT-LL", ""),
    ("H", "UNSW"): ("UNSW-NB15", "Argus and Bro features", "UNSW Canberra Cyber Range Lab", "UNSW-NB15", "UNSW-Canberra", "R/UNSW same capture, other rendering"),
    ("H", "TON"): ("ToN-IoT", "NetFlow-v3 (nProbe, UQ), coarse", "UNSW Canberra Cyber Range and IoT Labs", "ToN-IoT", "UNSW-Canberra", "R/TON same NetFlow-v3 records and same sampled pool"),
    ("H", "C17"): ("CIC-IDS2017", "CICFlowMeter features", "CIC (UNB) testbed", "CIC-IDS2017", "CIC-UNB", ""),
}


def row_hash(X):
    return pd.util.hash_pandas_object(pd.DataFrame(np.ascontiguousarray(X, dtype=np.float32)), index=False).values


def dedup_parts(X, y, t=None):
    """Row-level bookkeeping shared by both conflict policies (pool order is preserved).

    keep_R  first copy of every vector seen with one label only (the tier R/H policy)
    keep_C  first copy of every distinct (vector, label) pair (the Rc/Hc policy)
    mult    number of pool rows carrying the row's (vector, label) pair
    tmin    earliest start time among those rows (if t is given)
    """
    h = row_hash(X)
    d = pd.DataFrame({"h": h, "y": np.asarray(y, np.int8)})
    conflict = d.groupby("h")["y"].transform("nunique").values > 1
    keep_C = ~d.duplicated(["h", "y"], keep="first").values
    mult = d.groupby(["h", "y"], sort=False)["y"].transform("size").values
    out = dict(h=h, conflict=conflict, keep_C=keep_C, keep_R=keep_C & ~conflict, mult=mult)
    if t is not None:
        d["t"] = np.asarray(t, np.int64)
        out["tmin"] = d.groupby(["h", "y"], sort=False)["t"].transform("min").values
    return out


def breakdown_row(tier, corpus, y, parts):
    y = np.asarray(y, np.int8)
    kc, kr, cf = parts["keep_C"], parts["keep_R"], parts["conflict"]
    pool, pool_a = len(y), int(y.sum())
    pairs, pairs_a = int(kc.sum()), int(y[kc].sum())
    cpairs = int((kc & cf).sum())
    assert cpairs % 2 == 0
    kept, kept_a = int(kr.sum()), int(y[kr].sum())
    assert pool - (pool - pairs) - cpairs == kept
    return dict(tier=tier, corpus=corpus, pool_flows=pool, pool_attacks=pool_a,
                collapsed_copies=pool - pairs, collapsed_benign=(pool - pool_a) - (pairs - pairs_a),
                collapsed_attack=pool_a - pairs_a, distinct_pairs=pairs, distinct_pair_attacks=pairs_a,
                conflicting_vectors=cpairs // 2, conflict_pairs_deleted=cpairs,
                kept_distinct=kept, kept_attacks=kept_a,
                share_removed_by_collapse=round((pool - pairs) / pool, 4),
                share_removed_by_conflict=round(cpairs / pool, 4),
                pool_flows_in_conflicting_vectors=int(cf.sum()),
                pool_attacks_in_conflicting_vectors=int((cf & (y == 1)).sum()),
                share_pool_in_conflicting_vectors=round(float(cf.mean()), 4))


def write_split(tier, s, corpus, X, y, fam, roles, extra=None):
    d = {}
    for r, idx in roles.items():
        d[f"X_{r}"] = X[idx]
        d[f"y_{r}"] = y[idx]
        d[f"fam_{r}"] = fam[idx].astype(str)
        d[f"idx_{r}"] = idx.astype(np.int64)
        for k, arr in (extra or {}).items():
            if not k.startswith("_"):
                d[f"{k}_{r}"] = arr[idx]
    allidx = np.concatenate(list(roles.values()))
    assert len(np.unique(allidx)) == len(allidx), "roles overlap"
    assert len(roles["probe"]) >= MIN_PROBE
    os.makedirs(os.path.join(DATA, tier, f"split{s}"), exist_ok=True)
    np.savez_compressed(os.path.join(DATA, tier, f"split{s}", f"{corpus}.npz"), **d)


def role_stats(y, idx, extra=None):
    st = dict(n=int(len(idx)), attack_rate=float(y[idx].mean()))
    if extra and "c" in extra:
        c, w, h = extra["c"][idx], extra["w"][idx], extra["_h"][idx]
        st["conflicting_pairs"] = int(c.sum())
        st["vectors_with_both_labels_in_role"] = int(pd.Series(h[c == 1]).duplicated().sum())
        st["weighted_n"] = int(w.sum())
        st["weighted_attack_rate"] = float((w * y[idx]).sum() / w.sum())
    if extra and "t" in extra:
        t = extra["t"][idx]
        st["t_min"] = str(pd.to_datetime(int(t.min()), unit="ms"))
        st["t_max"] = str(pd.to_datetime(int(t.max()), unit="ms"))
    return st


def role_plan_fit(n0, n1, natural):
    """role_plan, with the availability reduced until rounding no longer over-allocates a class."""
    m0 = m1 = 0
    while True:
        plan, pinfo = role_plan(n0 - m0, n1 - m1, natural)
        u0 = sum(v[0] for v in plan.values()); u1 = sum(v[1] for v in plan.values())
        if u0 <= n0 and u1 <= n1:
            return plan, pinfo
        m0 += max(0, u0 - n0); m1 += max(0, u1 - n1)


def save_conflict_tier(tier, corpora, manifest):
    """corpora: name -> (X, y, fam, feats, info, extra) with extra arrays w (multiplicity), c (conflict flag)."""
    os.makedirs(os.path.join(DATA, tier), exist_ok=True)
    feats = next(iter(corpora.values()))[3]
    with open(os.path.join(DATA, tier, "features.json"), "w") as f:
        json.dump(feats, f, indent=1)
    tm = manifest.setdefault("tiers", {})[tier] = {}
    for name, (X, y, fam, feats_c, info, extra) in corpora.items():
        n1 = int(y.sum()); n0 = int(len(y) - n1)
        plan, pinfo = role_plan_fit(n0, n1, info["natural_rate"])
        pinfo["rate_source"] = "published corpus attack rate"
        if pinfo["shrink_factor"] < 0.2 or sum(plan["probe"]) < ROLE["probe"]:
            plan, pinfo = role_plan_fit(n0, n1, n1 / (n0 + n1))
            pinfo["rate_source"] = "attack rate after collapsing duplicates (published rate infeasible)"
        cm = dict(info); cm.update(pinfo)
        cm["role_plan"] = {r: dict(benign=plan[r][0], attack=plan[r][1]) for r in plan}
        cm["splits"] = {}
        for s in range(N_SPLITS):
            roles = draw_roles(y, plan, 1000 + s)
            write_split(tier, s, name, X, y, fam, roles, extra)
            cm["splits"][s] = {r: role_stats(y, idx, extra) for r, idx in roles.items()}
        tm[name] = cm
        log(tier, name, "saved", {r: sum(plan[r]) for r in plan}, pinfo,
            {r: cm["splits"][0][r]["conflicting_pairs"] for r in ROLE})


def _block_plan(n0, n1, sizes, rate, keep_first=None):
    """Counts (benign, attack) per role inside one time block.

    sizes: role -> target size; rate: target attack rate. If keep_first is given, that role keeps
    its full size when the block allows it and the other roles share what is left.
    Returns plan, shrink factor (of the roles that were shrunk)."""
    tgt = {r: (sz - int(round(sz * rate)), int(round(sz * rate))) for r, sz in sizes.items()}
    plan, a0, a1 = {}, n0, n1
    if keep_first is not None:
        k0, k1 = tgt[keep_first]
        g = min(1.0, a0 / max(k0, 1), a1 / max(k1, 1))
        plan[keep_first] = (int(k0 * g), int(k1 * g))
        a0 -= plan[keep_first][0]; a1 -= plan[keep_first][1]
    rest = [r for r in sizes if r != keep_first]
    need0 = sum(tgt[r][0] for r in rest); need1 = sum(tgt[r][1] for r in rest)
    f = min(1.0, a0 / max(need0, 1), a1 / max(need1, 1))
    for r in rest:
        plan[r] = (int(tgt[r][0] * f), int(tgt[r][1] * f))
    if keep_first is not None:
        f = min(f, g)
    return plan, f


def temporal_plan(e0, e1, l0, l1, base_plan, rate):
    """Newcomer roles for Rt: probe pool and unl from the early block, eval from the late block."""
    sizes_e = {"probe": sum(base_plan["probe"].values()), "unl": sum(base_plan["unl"].values())}
    sizes_l = {"eval": sum(base_plan["eval"].values())}
    out, notes = {}, {}
    for blk, (n0, n1, sizes, kf) in {"early": (e0, e1, sizes_e, "probe"), "late": (l0, l1, sizes_l, None)}.items():
        plan, f = _block_plan(n0, n1, sizes, rate, kf)
        r_used, src = rate, "corpus rule (published rate clipped)"
        if f < MIN_SHRINK or (kf and sum(plan[kf]) < sizes[kf]):
            r_used = float(np.clip(n1 / max(n0 + n1, 1), *NEWCOMER_CLIP))
            plan, f = _block_plan(n0, n1, sizes, r_used, kf)
            src = "own attack rate of the time block, clipped (corpus rule infeasible)"
        out.update(plan)
        notes[blk] = dict(rate=r_used, rate_source=src, shrink_factor=float(f),
                          available_benign=int(n0), available_attack=int(n1))
    return out, notes


def build_temporal(pools, manifest):
    """Tier Rt: tier R rows and member roles; newcomer roles split at 60% of the trimmed time range."""
    tier = "Rt"
    os.makedirs(os.path.join(DATA, tier), exist_ok=True)
    feats = nf_feature_columns()
    with open(os.path.join(DATA, tier, "features.json"), "w") as f:
        json.dump(feats, f, indent=1)
    tm = manifest.setdefault("tiers", {})[tier] = {}
    for c in ["UNSW", "BOT", "TON", "C18"]:
        Xr, Xc, y, fam, feats_c, info, t = pools[c]
        parts = dedup_parts(Xr, y, t)
        k = parts["keep_R"]
        X, yy, ff, tk = Xr[k].astype(np.float32), y[k].astype(np.int8), fam[k], parts["tmin"][k]
        Xo, yo, fo, _ = dedup(Xr, y, fam)
        assert np.array_equal(X, Xo, equal_nan=True) and np.array_equal(yy, yo), c   # same rows as tier R
        traw = pq.read_table(os.path.join(RAW, NF_FILES[c]), columns=[TIME_COL]).column(0).to_numpy()
        lo, hi = (int(v) for v in np.quantile(traw, [TIME_TRIM, 1 - TIME_TRIM]))
        cut = int(lo + TIME_CUT * (hi - lo))
        trange = dict(raw_min=str(pd.to_datetime(int(traw.min()), unit="ms")),
                      raw_max=str(pd.to_datetime(int(traw.max()), unit="ms")),
                      trimmed_lo=str(pd.to_datetime(lo, unit="ms")), trimmed_hi=str(pd.to_datetime(hi, unit="ms")),
                      cut=str(pd.to_datetime(cut, unit="ms")), cut_ms=cut,
                      raw_share_before_cut=float((traw < cut).mean()))
        del traw
        rbase = manifest["tiers"]["R"][c]
        rate = rbase["newcomer_rate"]
        cm = dict(info); cm.update(dict(member_rate=rbase["member_rate"], newcomer_rate=rate,
                                        member_roles="identical to tier R (same row indices)",
                                        time=trange, row_time="earliest start time among the pool copies of the vector"))
        cm["splits"] = {}
        for s in range(N_SPLITS):
            zr = np.load(os.path.join(DATA, "R", f"split{s}", f"{c}.npz"))
            roles = {"train": zr["idx_train"], "hold": zr["idx_hold"]}
            assert np.array_equal(zr["X_train"], X[roles["train"]], equal_nan=True)
            avail = np.ones(len(yy), bool)
            avail[roles["train"]] = False; avail[roles["hold"]] = False
            early, late = avail & (tk < cut), avail & (tk >= cut)
            e0, e1 = int((early & (yy == 0)).sum()), int((early & (yy == 1)).sum())
            l0, l1 = int((late & (yy == 0)).sum()), int((late & (yy == 1)).sum())
            plan, notes = temporal_plan(e0, e1, l0, l1, rbase["role_plan"], rate)
            rng = np.random.default_rng(1000 + s)
            pick = {}
            for blk, mask, rl in (("early", early, ["probe", "unl"]), ("late", late, ["eval"])):
                i0 = rng.permutation(np.flatnonzero(mask & (yy == 0)))
                i1 = rng.permutation(np.flatnonzero(mask & (yy == 1)))
                p0 = p1 = 0
                for r in rl:
                    k0, k1 = plan[r]
                    pick[r] = rng.permutation(np.concatenate([i0[p0:p0 + k0], i1[p1:p1 + k1]]))
                    p0 += k0; p1 += k1
            roles.update(pick)
            extra = {"t": tk}
            write_split(tier, s, c, X, yy, ff, roles, extra)
            st = {r: role_stats(yy, idx, extra) for r, idx in roles.items()}
            fam_pre = set(ff[np.concatenate([roles["probe"], roles["unl"]])]) - {"benign"}
            ev = roles["eval"]
            ev_att = ev[yy[ev] == 1]
            new = sorted(set(ff[ev_att]) - fam_pre)
            st["families"] = dict(eval_families_absent_before_cut=new,
                                  eval_attack_share_from_absent_families=float(np.isin(ff[ev_att], new).mean()) if len(ev_att) else 0.0,
                                  probe_unl_families=sorted(fam_pre),
                                  eval_families=sorted(set(ff[ev_att])))
            st["blocks"] = notes
            cm["splits"][s] = st
        tm[c] = cm
        s0 = cm["splits"][0]
        log("Rt", c, "cut", trange["cut"], {r: s0[r]["n"] for r in ROLE},
            {r: round(s0[r]["attack_rate"], 3) for r in NEWCOMER_ROLES}, s0["families"]["eval_families_absent_before_cut"])


def write_dedup_table(rows):
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "dedup_breakdown.csv"), index=False)
    n = lambda v: f"{int(v):,}".replace(",", "{,}")  # noqa: E731
    order = {"R": ["UNSW", "BOT", "TON", "C18"], "H": ["NSL", "UNSW", "TON", "C17"]}
    L = [r"% source: script src/vane_data.py dedup_table", r"\begin{table}[t]", r"\centering",
         r"\caption{Removals during deduplication, per tier and corpus. Copies of a (feature vector, label) pair are first collapsed to one row; the tier R and H policy then deletes both rows of every vector observed with both labels, whereas the Rc and Hc variants keep them. The last column gives the share of pooled flows whose vector is conflicting, that is, the removal that would be attributed to conflicts if conflicting vectors were deleted before collapsing copies.}",
         r"\label{tab:dedup}", r"\small", r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Tier & Corpus & Pooled flows & Collapsed copies & Conflict deletions & Kept (R/H) & Attacks pooled / kept & Flows on conflicting vectors \\",
         r"\midrule"]
    for t in ["R", "H"]:
        for c in order[t]:
            r = df[(df.tier == t) & (df.corpus == c)].iloc[0]
            L.append(f"{t} & {c} & {n(r.pool_flows)} & {n(r.collapsed_copies)} & {n(r.conflict_pairs_deleted)} & "
                     f"{n(r.kept_distinct)} & {n(r.pool_attacks)} / {n(r.kept_attacks)} & "
                     f"{100 * r.share_pool_in_conflicting_vectors:.1f}\\% \\\\")
        if t == "R":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    os.makedirs(os.path.join(ROOT, "paper", "tables"), exist_ok=True)
    open(os.path.join(ROOT, "paper", "tables", "tab_dedup.tex"), "w").write("\n".join(L) + "\n")


def write_provenance():
    rows = []
    for (t, c), (cap, rend, lab, cc, lc, share) in PROVENANCE.items():
        for tv in [t] + {"R": ["Rnf", "Rc", "Rt"], "H": ["Hc"]}[t]:
            yr = CAPTURE[(t, c)][1]
            rows.append(dict(tier=tv, base_tier=t, corpus=c, capture=cap, capture_year=yr, rendering=rend,
                             laboratory=lab, capture_cluster=cc, lab_cluster=lc, shares_with=share))
            if tv == "R" and c in RS_CAPTURES and os.path.isdir(os.path.join(DATA, RS_TIER)):
                for j in range(1, RS_NPARTS + 1):   # positive control: the four parts share the capture cluster
                    rows.append(dict(tier=RS_TIER, base_tier=t, corpus=rs_name(c, j), capture=cap, capture_year=yr,
                                     rendering=rend, laboratory=lab, capture_cluster=cc, lab_cluster=lc,
                                     shares_with=f"R/{c} same deduplicated pool; random part {j} of 4 per split"))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "provenance.csv"), index=False)


def write_families():
    rows = []
    tiers = [("R", "R"), ("Rnf", "R"), ("H", "H"), ("Rc", "Rc"), ("Hc", "Hc"), ("Rt", "Rt"), ("heart", "heart"),
             (RS_TIER, RS_TIER)]
    corp = {"R": ["UNSW", "BOT", "TON", "C18"], "H": ["NSL", "UNSW", "TON", "C17"],
            "heart": ["cleveland", "hungarian", "switzerland", "va"],
            RS_TIER: [rs_name(c, j) for c in RS_CAPTURES for j in range(1, RS_NPARTS + 1)]}
    for tier, ddir in tiers:
        cs = corp[ddir if ddir in ("heart", RS_TIER) else ddir[0]]
        for s in range(N_SPLITS):
            for c in cs:
                p = os.path.join(DATA, ddir, f"split{s}", f"{c}.npz")
                if not os.path.exists(p):
                    continue
                z = np.load(p)
                for r in ["train", "hold", "unl", "probe", "eval"]:
                    fam, y = z[f"fam_{r}"], z[f"y_{r}"]
                    u, first, cnt = np.unique(fam, return_index=True, return_counts=True)
                    for f_, i_, n_ in zip(u, first, cnt):
                        rows.append(dict(tier=tier, data_dir=ddir, split=s, corpus=c, role=r, family=str(f_),
                                         is_attack=int(y[i_]), count=int(n_), first_pos=int(i_)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "families.csv"), index=False)
    return df


def build_variants():
    os.makedirs(RES, exist_ok=True)
    mpath = os.path.join(DATA, "MANIFEST.json")
    manifest = json.load(open(mpath))
    pools = build_nf_pools(with_time=True)
    brows = []
    # Rc: same pools as tier R, conflicting pairs kept
    corp = {}
    for c in ["UNSW", "BOT", "TON", "C18"]:
        Xr, Xc, y, fam, feats, info, t = pools[c]
        parts = dedup_parts(Xr, y)
        brows.append(breakdown_row("R", c, y, parts))
        assert brows[-1]["kept_distinct"] == manifest["dedup"]["R"][c]["rows_after"], c
        k = parts["keep_C"]
        extra = dict(w=parts["mult"][k].astype(np.int32), c=parts["conflict"][k].astype(np.int8), _h=parts["h"][k])
        info2 = dict(info); info2["dedup"] = brows[-1]
        corp[c] = (Xr[k].astype(np.float32), y[k].astype(np.int8), fam[k], feats, info2, extra)
    save_conflict_tier("Rc", corp, manifest)
    del corp
    # Hc: same pools as tier H
    raw = {"NSL": read_nsl(), "UNSW": read_unsw_orig()}
    Xr, Xc, y, fam, feats, info, t = pools["TON"]
    info = dict(info); info["note"] = "coarse features from the same NetFlow-v3 pool as tier R"
    raw["TON"] = (Xc, y, fam, info)
    raw["C17"] = read_cic17(seed=91)
    corp = {}
    for c in ["NSL", "UNSW", "TON", "C17"]:
        X, y, fam, info = raw[c]
        parts = dedup_parts(X, y)
        brows.append(breakdown_row("H", c, y, parts))
        assert brows[-1]["kept_distinct"] == manifest["dedup"]["H"][c]["rows_after"], c
        k = parts["keep_C"]
        extra = dict(w=parts["mult"][k].astype(np.int32), c=parts["conflict"][k].astype(np.int8), _h=parts["h"][k])
        info2 = dict(info); info2["dedup"] = brows[-1]
        corp[c] = (X[k].astype(np.float32), y[k].astype(np.int8), fam[k], COARSE, info2, extra)
    save_conflict_tier("Hc", corp, manifest)
    del corp, raw
    # Rt
    build_temporal(pools, manifest)
    manifest["dedup_breakdown"] = brows
    manifest.setdefault("protocol", {})["round2"] = dict(
        conflict_policy_R_H="copies of a (vector, label) pair collapsed to one row; both rows of a vector seen with both labels deleted",
        conflict_policy_Rc_Hc="copies of a (vector, label) pair collapsed to one row; every distinct pair kept; w_* = pool multiplicity, c_* = 1 if the vector carries both labels in the pool",
        temporal_Rt=dict(range_trim=TIME_TRIM, cut=TIME_CUT, min_shrink=MIN_SHRINK,
                         rule="member roles as tier R; probe pool and unl from rows whose earliest start time precedes the cut; eval from rows at or after the cut; t_* = start time in ms (metadata, not a feature)"))
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    write_dedup_table(brows)
    write_provenance()
    write_families()
    for tier, cs in [("Rc", ["UNSW", "BOT", "TON", "C18"]), ("Hc", ["NSL", "UNSW", "TON", "C17"]),
                     ("Rt", ["UNSW", "BOT", "TON", "C18"])]:
        log("role overlap violations", tier, verify_roles(tier, cs))


# ----------------------------------------------------------------------------------
# Positive control: tier Rs (similar networks)
#   The deduplicated tier-R pool of UNSW (NF-UNSW-NB15-v3) and of TON (NF-ToN-IoT-v3) is split, for each
#   reported split s, at random into four disjoint parts stratified by label and attack family.  Each part is
#   a member network of the same kind; every part plays the newcomer once with the other three parts of its
#   capture as the coalition.  Every part carries the five roles of the protocol (member roles train and
#   hold, newcomer roles unl, probe and eval), at the tier-R attack rates of its capture; when a part is too
#   small for the standard role sizes, every role size (the probe included) is scaled by one common factor
#   per capture, floored to 0.01.
# ----------------------------------------------------------------------------------
RS_TIER = "Rs"
RS_CAPTURES = ("UNSW", "TON")
RS_NPARTS = 4
RS_SPLITS = (1, 2, 3, 4)
RS_SEED_PART = 1000           # partition of split s: default_rng(1000 + s), strata in sorted order
RS_SEED_ROLE = 1000           # roles of part j in split s: default_rng(1000 + s + 100 j)
RS_CACHE = os.path.join(ROOT, "cache", "Rs_pool")


def rs_name(cap, j):
    return f"{cap}_P{j}"


def rs_pool(cap, manifest):
    """Deduplicated tier-R pool of a capture (rows in the index space of tier R's idx_* arrays); cached."""
    os.makedirs(RS_CACHE, exist_ok=True)
    p = os.path.join(RS_CACHE, f"{cap}.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        info = json.loads(str(z["info"]))
        return z["X"], z["y"], z["fam"].astype(str), info
    k = list(NF_FILES).index(cap)
    log("Rs: reading", cap, "pool seed", 77 + k)
    df, feats, info = read_nf(cap, seed=77 + k)
    y = df["Label"].astype(np.int8).values
    att = df["Attack"].astype(str).str.strip().values
    fam = np.where(y == 1, att, "benign")
    Xr = df[feats].astype(np.float64).values.astype(np.float32)
    del df
    X, yy, ff, st = dedup(Xr, y, fam)
    info = dict(info); info["dedup"] = st; info["features"] = feats
    np.savez(p, X=X, y=yy, fam=ff.astype(str), info=json.dumps(info))
    return X, yy, ff.astype(str), info


def rs_partition(y, fam, s, nparts=RS_NPARTS):
    """Part label (0..nparts-1) of every pool row; stratified by (label, family), random start per stratum."""
    rng = np.random.default_rng(RS_SEED_PART + s)
    part = np.full(len(y), -1, np.int8)
    strata = sorted(set(zip(y.tolist(), fam.tolist())))
    for yy, ff in strata:
        idx = rng.permutation(np.flatnonzero((y == yy) & (fam == ff)))
        off = int(rng.integers(nparts))
        part[idx] = (off + np.arange(len(idx))) % nparts
    assert (part >= 0).all()
    return part


def rs_plan(y, fam, member_rate, newcomer_rate, nparts=RS_NPARTS):
    """Common role plan of the parts of one capture: tier-R rates; every role size scaled by one factor f
    (floored to 0.01) so that the plan fits the guaranteed per-part class counts (sum of floor(stratum/4))."""
    strata = pd.Series(list(zip(y.tolist(), fam.tolist()))).value_counts()
    g0 = int(sum(n // nparts for (yy, _), n in strata.items() if yy == 0))
    g1 = int(sum(n // nparts for (yy, _), n in strata.items() if yy == 1))
    rate = {r: (member_rate if r in MEMBER_ROLES else newcomer_rate) for r in ROLE}
    need1 = sum(ROLE[r] * rate[r] for r in ROLE)
    need0 = sum(ROLE[r] * (1 - rate[r]) for r in ROLE)
    f_raw = min(1.0, g0 / need0, g1 / need1)
    f = min(1.0, np.floor(f_raw * 100) / 100)
    while True:
        plan = {}
        for r in ROLE:
            size = int(round(ROLE[r] * f))
            k1 = int(round(size * rate[r]))
            plan[r] = (size - k1, k1)
        if sum(v[0] for v in plan.values()) <= g0 and sum(v[1] for v in plan.values()) <= g1:
            break
        f = round(f - 0.01, 2)
    assert plan["probe"][0] + plan["probe"][1] >= MIN_PROBE
    return plan, dict(scale_factor=float(f), scale_factor_unfloored=float(f_raw), member_rate=float(member_rate),
                      newcomer_rate=float(newcomer_rate), guaranteed_per_part=dict(benign=g0, attack=g1),
                      needed_at_standard_sizes=dict(benign=float(need0), attack=float(need1)))


def rs_overlap(parts_X, parts_roles):
    """Shared feature vectors between a newcomer's unl/probe/eval and its members' train/hold (per newcomer)."""
    hs = {}
    for j, X in parts_X.items():
        for r, idx in parts_roles[j].items():
            hs[(j, r)] = set(row_hash(X[idx]).tolist())
    out = {}
    for T in parts_X:
        new = set().union(*(hs[(T, r)] for r in NEWCOMER_ROLES))
        mem = set().union(*(hs[(M, r)] for M in parts_X if M != T for r in MEMBER_ROLES))
        out[T] = len(new & mem)
    allh = [h for k, v in hs.items() for h in v]
    return out, int(len(allh) - len(set(allh)))


def build_similar():
    """Tier Rs: data/Rs/split{1..4}/{UNSW,TON}_P{1..4}.npz and manifest entries."""
    mpath = os.path.join(DATA, "MANIFEST.json")
    manifest = json.load(open(mpath))
    rman = manifest["tiers"]["R"]
    feats = nf_feature_columns()
    os.makedirs(os.path.join(DATA, RS_TIER), exist_ok=True)
    with open(os.path.join(DATA, RS_TIER, "features.json"), "w") as f:
        json.dump(feats, f, indent=1)
    tm = manifest.setdefault("tiers", {})[RS_TIER] = {}
    proto = dict(captures=list(RS_CAPTURES), parts_per_capture=RS_NPARTS, splits=list(RS_SPLITS),
                 source="deduplicated tier-R pool of the capture (same pool, seed and deduplication as tier R; "
                        "idx_* index that pool exactly as tier R's idx_* do)",
                 partition="for each split s: rows split into 4 parts, stratified by (label, attack family); within "
                           "each stratum a random permutation (numpy default_rng(1000 + s), strata in sorted order) is "
                           "dealt to parts P1-P4 from a random starting part; parts are re-drawn in every split",
                 roles="within part P_j: draw_roles with default_rng(1000 + s + 100 j), stratified by label; probe "
                       "pool in a fixed random order (probe of budget b = first b flows)",
                 rates="member roles at the tier-R member rate of the capture, newcomer roles at the tier-R "
                       "newcomer rate (published rate clipped as in tier R)",
                 scaling="role sizes of the protocol scaled by one factor per capture (floored to 0.01) so that "
                         "every part holds all five roles; the probe pool is scaled too",
                 coalitions="a newcomer part's coalitions are all subsets (size 1-3) of the other three parts of "
                            "its capture; parts of different captures never meet",
                 capture={}, overlap={})
    for cap in RS_CAPTURES:
        X, y, fam, info = rs_pool(cap, manifest)
        rd = manifest["dedup"]["R"][cap]
        assert int(len(y)) == rd["rows_after"] and int(y.sum()) == rd["attacks_after"], (cap, len(y), rd)
        # the pool is tier R's: its role rows are rows of this array
        for s in RS_SPLITS:
            zr = np.load(os.path.join(DATA, "R", f"split{s}", f"{cap}.npz"))
            for r in ("train", "eval"):
                assert np.array_equal(zr[f"X_{r}"], X[zr[f"idx_{r}"]], equal_nan=True), (cap, s, r)
        rc = rman[cap]
        plan, pinfo = rs_plan(y, fam, rc["member_rate"], rc["newcomer_rate"])
        fams = sorted(set(fam[y == 1].tolist()))
        proto["capture"][cap] = dict(file=info["file"], pool_rows=info["pool_rows"], rows_dedup=int(len(y)),
                                     attacks_dedup=int(y.sum()), benign_dedup=int(len(y) - y.sum()),
                                     attack_families=fams, natural_rate=info["natural_rate"], **pinfo,
                                     role_plan={r: dict(benign=plan[r][0], attack=plan[r][1]) for r in plan})
        log("Rs", cap, "plan", {r: sum(plan[r]) for r in plan}, "factor", pinfo["scale_factor"])
        entries = {j: dict(capture=cap, part=j, capture_name=CAPTURE[("R", cap)][0], source_tier="R",
                           member_rate=pinfo["member_rate"], newcomer_rate=pinfo["newcomer_rate"],
                           shrink_factor=pinfo["scale_factor"], scale_factor=pinfo["scale_factor"],
                           rate_source="tier-R rates of the capture (published rate clipped)",
                           role_plan={r: dict(benign=plan[r][0], attack=plan[r][1]) for r in plan}, splits={})
                   for j in range(1, RS_NPARTS + 1)}
        for s in RS_SPLITS:
            part = rs_partition(y, fam, s)
            pX, proles = {}, {}
            for j in range(1, RS_NPARTS + 1):
                rows = np.flatnonzero(part == j - 1)           # pool indices of part j
                yj = y[rows]
                local = draw_roles(yj, plan, RS_SEED_ROLE + s + 100 * j)
                roles = {r: rows[ix] for r, ix in local.items()}  # back to pool indices
                write_split(RS_TIER, s, rs_name(cap, j), X, y, fam, roles)
                pX[j], proles[j] = X, roles
                st = {r: dict(n=int(len(ix)), attack_rate=float(y[ix].mean())) for r, ix in roles.items()}
                st["part"] = dict(rows=int(len(rows)), attacks=int(yj.sum()),
                                  families={f_: int(n_) for f_, n_ in zip(*np.unique(fam[rows], return_counts=True))},
                                  unused_rows=int(len(rows) - sum(len(ix) for ix in roles.values())))
                entries[j]["splits"][s] = st
            # disjointness of parts and of roles across parts (pool row indices)
            allidx = np.concatenate([np.concatenate(list(proles[j].values())) for j in proles])
            assert len(np.unique(allidx)) == len(allidx), "parts overlap"
            ov, dup_vec = rs_overlap(pX, proles)
            proto["overlap"][f"{cap}|split{s}"] = dict(
                shared_vectors_newcomer_vs_members={rs_name(cap, j): v for j, v in ov.items()},
                vectors_in_more_than_one_role_or_part=dup_vec)
            log("Rs", cap, f"split{s}", "overlap newcomer roles vs member roles:",
                {rs_name(cap, j): v for j, v in ov.items()}, "repeated vectors across all roles of all parts:", dup_vec)
            assert all(v == 0 for v in ov.values()) and dup_vec == 0
        for j, e in entries.items():
            tm[rs_name(cap, j)] = e
        del X, y, fam
    proto["overlap_check"] = ("PASS: no feature vector of a newcomer part's unl, probe or eval role occurs in the "
                              "train or hold role of another part of its capture (row hashes, every split)")
    manifest.setdefault("protocol", {})["similar_Rs"] = proto
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    log("role overlap violations", RS_TIER, verify_roles_splits(RS_TIER, list(tm), RS_SPLITS))
    write_provenance()
    write_families()


def verify_roles_splits(tier, corpora, splits):
    bad = 0
    for s in splits:
        for c in corpora:
            z = np.load(os.path.join(DATA, tier, f"split{s}", f"{c}.npz"))
            idx = np.concatenate([z[f"idx_{r}"] for r in ROLE])
            bad += len(idx) - len(np.unique(idx))
    return bad


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("variants", "round2"):
        build_variants()
        sys.exit(0)
    if which == "similar":
        build_similar()
        sys.exit(0)
    if which == "dedup_table":
        write_dedup_table(pd.read_csv(os.path.join(RES, "dedup_breakdown.csv")).to_dict("records"))
        sys.exit(0)
    build(which)
    for tier, cs in [("R", ["UNSW", "BOT", "TON", "C18"]), ("H", ["NSL", "UNSW", "TON", "C17"])]:
        if os.path.exists(os.path.join(DATA, tier, "split0")):
            log("role overlap violations", tier, verify_roles(tier, cs))
