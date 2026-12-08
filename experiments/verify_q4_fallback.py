"""Checks that the Q4 and Q5 outputs come from the current software .

(a) Rows that have a twin in the results store (same tier, split, newcomer, coalition, system and budget):
    the temporal runs on tiers R and Rt (every coalition) and the clean condition of the threat runs (full
    coalitions, tiers R and H).  For every system the script reports the largest |AUC - store AUC|, separately
    for fitted probes and for probes without labels or with one class (where the newcomer-only head returns its
    Isolation Forest fallback and the joint heads their coalition zero-label output).
(b) Rows without a twin (held-out families, prevalence and probe designs, label flips, threats): the number of
    zero-label or one-class rows in which the newcomer-only head prints the same AUC as the certified joint head,
    which is what the superseded outputs showed (they returned the coalition's output there).
Writes results/q4/verify_fallback.csv and prints it.
usage: python3 experiments/verify_q4_fallback.py
"""
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE_NAME = {"Newcomer-only head": "Newcomer-only head", "Certified joint head": "VANE",
              "Sign-constrained joint head": "VANE sign-constrained",
              "Matched control": "Matched control (all channels, no polarity)",
              "SNI-CIDS as published": "SNI-CIDS as published", "Native fusion": "Native fusion",
              "Isolation Forest": "Isolation Forest", "Local tree only": "Local tree only"}


def rd(*p):
    f = os.path.join(ROOT, "results", *p)
    return pd.read_csv(f) if os.path.exists(f) else None


def case(df):
    return np.where(df.budget == 0, "no labels",
                    np.where((df.n1_probe == 0) | (df.n1_probe == df.budget), "one class", "fitted"))


def main():
    s = pd.read_parquet(os.path.join(ROOT, "results", "store.parquet"),
                        columns=["tier", "split", "T", "S", "system", "b", "auc"])
    s = s.rename(columns={"T": "newcomer", "S": "coalition", "b": "budget", "auc": "auc_store"})
    out = []
    twins = []
    for f in ("temporal_R.csv", "temporal_Rt.csv"):
        d = rd("q4", f)
        if d is not None:
            twins.append((f"q4/{f}", d))
    th = rd("q5", "threats.csv")
    if th is not None:
        twins.append(("q5/threats.csv (clean)", th[th.condition == "clean"]))
    for name, d in twins:
        d = d.copy()
        d["store_system"] = d.system.map(STORE_NAME)
        d["case"] = case(d)
        m = d.merge(s, left_on=["tier", "split", "newcomer", "coalition", "store_system", "budget"],
                    right_on=["tier", "split", "newcomer", "coalition", "system", "budget"], how="left",
                    suffixes=("", "_s"))
        for (tier, sysn, c), g in m.groupby(["tier", "system", "case"]):
            diff = (g.auc - g.auc_store).abs()
            out.append(dict(check="twin in store", file=name, tier=tier, system=sysn, probe=c, n_rows=len(g),
                            n_without_twin=int(g.auc_store.isna().sum()), max_abs_diff=float(diff.max()),
                            n_newcomer_equal_certified=np.nan))
    files = [("q4", f"heldout_family_{t}.csv") for t in ("R", "Rnf", "H")] + \
            [("q4", f"prevalence_probe_{t}.csv") for t in ("R", "H")] + \
            [("q4", f"temporal_{t}.csv") for t in ("R", "Rt")] + [("q5", "label_flips.csv"), ("q5", "threats.csv")]
    for q, f in files:
        d = rd(q, f)
        if d is None:
            continue
        d = d.copy()
        d["case"] = case(d)
        key = [c for c in ("tier", "split", "newcomer", "coalition", "budget", "family", "rate", "rate_seed",
                           "design", "flips", "condition") if c in d]
        a = d[d.system == "Newcomer-only head"].set_index(key)
        b = d[d.system == "Certified joint head"].set_index(key)
        j = a[["auc", "case"]].join(b[["auc"]], rsuffix="_cert", how="inner")
        for (tier, c), g in j.reset_index().groupby(["tier", "case"]):
            out.append(dict(check="newcomer-only vs certified", file=f"{q}/{f}", tier=tier,
                            system="Newcomer-only head", probe=c, n_rows=len(g), n_without_twin=np.nan,
                            max_abs_diff=np.nan,
                            n_newcomer_equal_certified=int((np.abs(g.auc - g.auc_cert) < 1e-12).sum())))
    r = pd.DataFrame(out)
    r.to_csv(os.path.join(ROOT, "results", "q4", "verify_fallback.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(r.round(12).to_string())


if __name__ == "__main__":
    main()
