"""Multiplicity of every newcomer-role row of tiers R (and Rnf, which reads the tier-R files) and H.

The tier builders (src/vane_data.py) collapse the copies of a (feature vector, label) pair to one row and
delete vectors seen with both labels, so each stored row stands for one or more pooled flows.  The R and H
data files do not keep that count.  This script rebuilds the pools exactly as the builders do (same readers,
seeds and float32 rendering), recomputes the collapse counts with src/vane_data.dedup_parts, maps them to
the stored rows through the saved row indices (idx_<role>), and checks that the indexed vectors equal the
stored ones bit for bit.  Pool multiplicity = number of pooled flows carrying the row's (vector, label)
pair; the NetFlow-v3 and CIC-IDS2017 pools are class-stratified Bernoulli samples of the captures, and a
weight that is constant within a class leaves the AUC unchanged, so weighting by pool multiplicity gives the
AUC over the flows the newcomer observed.

Writes cache/mult/{R,H}/split{s}/{corpus}.npz (w_unl, w_probe, w_eval) and
results/primary_metrics/eval_multiplicity.csv (per tier, split and corpus: rows, flows represented,
attack rate of the rows and of the flows).  Resumable: corpora whose five split files exist are skipped.
usage: python3 experiments/build_eval_multiplicity.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import vane_data as vd  # noqa: E402

OUT = os.path.join(ROOT, "cache", "mult")
RES = os.path.join(ROOT, "results", "primary_metrics")
ROLES = ("unl", "probe", "eval")


def _done(tier, c):
    return all(os.path.exists(os.path.join(OUT, tier, f"split{s}", f"{c}.npz")) for s in range(vd.N_SPLITS))


def _save(tier, c, X, y):
    """X, y: the pool before deduplication, in pool order, as the tier builder saw it."""
    parts = vd.dedup_parts(X, y)
    k = parts["keep_R"]
    Xk, yk, mult = X[k], np.asarray(y, np.int8)[k], parts["mult"][k].astype(np.int64)
    rows = []
    for s in range(vd.N_SPLITS):
        z = np.load(os.path.join(vd.DATA, tier, f"split{s}", f"{c}.npz"))
        out = {}
        for r in ROLES:
            idx = z[f"idx_{r}"]
            if not (np.array_equal(z[f"X_{r}"], Xk[idx], equal_nan=True) and np.array_equal(z[f"y_{r}"], yk[idx])):
                raise RuntimeError(f"{tier} split {s} {c} {r}: rebuilt pool rows differ from the stored role")
            out[f"w_{r}"] = mult[idx]
            if r == "eval":
                w, yr = mult[idx], yk[idx]
                rows.append(dict(tier=tier, split=s, corpus=c, eval_rows=len(idx), eval_flows=int(w.sum()),
                                 eval_rows_with_copies=int((w > 1).sum()), max_multiplicity=int(w.max()),
                                 attack_rate_rows=float(yr.mean()), attack_rate_flows=float((w * yr).sum() / w.sum()),
                                 benign_flows_per_row=float(w[yr == 0].mean()),
                                 attack_flows_per_row=float(w[yr == 1].mean()) if (yr == 1).any() else np.nan))
        d = os.path.join(OUT, tier, f"split{s}")
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f"{c}.tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, os.path.join(d, f"{c}.npz"))
    return rows


def main():
    os.makedirs(RES, exist_ok=True)
    spath = os.path.join(RES, "eval_multiplicity.csv")
    summ = pd.read_csv(spath).to_dict("records") if os.path.exists(spath) else []
    t0 = time.time()
    # NetFlow-v3 pools (tier R, and the coarse ToN-IoT rendering of tier H), read as build_nf_pools does
    for k, c in enumerate(vd.NF_FILES):
        need_R, need_H = not _done("R", c), (c == "TON" and not _done("H", "TON"))
        if not (need_R or need_H):
            continue
        df, feats, info = vd.read_nf(c, seed=77 + k)
        y = df["Label"].astype(np.int8).values
        if need_R:
            Xr = df[feats].astype(np.float64).values.astype(np.float32)
            summ = [r for r in summ if not (r["tier"] == "R" and r["corpus"] == c)] + _save("R", c, Xr, y)
            del Xr
        if need_H:
            Xc = vd.coarse_features(df["FLOW_DURATION_MILLISECONDS"].values / 1000.0, df["IN_BYTES"].values,
                                    df["OUT_BYTES"].values)
            summ = [r for r in summ if not (r["tier"] == "H" and r["corpus"] == "TON")] + _save("H", "TON", Xc, y)
        del df
        pd.DataFrame(summ).to_csv(spath, index=False)
        vd.log("multiplicity", c, f"{time.time() - t0:.0f}s")
    for c, reader in (("NSL", vd.read_nsl), ("UNSW", vd.read_unsw_orig), ("C17", lambda: vd.read_cic17(seed=91))):
        if _done("H", c):
            continue
        X, y, fam, info = reader()
        summ = [r for r in summ if not (r["tier"] == "H" and r["corpus"] == c)] + _save("H", c, X, y)
        pd.DataFrame(summ).to_csv(spath, index=False)
        vd.log("multiplicity H", c, f"{time.time() - t0:.0f}s")
    df = pd.DataFrame(summ).sort_values(["tier", "corpus", "split"])
    df.to_csv(spath, index=False)
    print(df.groupby(["tier", "corpus"])[["eval_rows", "eval_flows", "attack_rate_rows", "attack_rate_flows"]]
          .mean().round(4).to_string())


def load_weights(tier, split, corpus, role="eval"):
    """Pool multiplicity of each row of a newcomer role (Rnf reads the tier-R counts); None if not built."""
    base = {"Rnf": "R"}.get(tier, tier)
    p = os.path.join(OUT, base, f"split{split}", f"{corpus}.npz")
    if not os.path.exists(p):
        return None
    return np.load(p)[f"w_{role}"]


if __name__ == "__main__":
    main()
