"""Recompute one system in every stored grid file (used after the newcomer-only fallback fix and after a change
of a frozen setting, e.g. pooled fine-tuning on its extended tuning grid).

usage: python3 experiments/rerun_system.py "Newcomer-only head" [tier ...]
       python3 experiments/rerun_system.py "System A;System B" [tier ...]   (several systems per file)
Drops the system's rows from each results/grid/{tier}_{split}_{group}.parquet that contains it and reruns only
that system with experiments/run_grid.main(..., only=[system]).  Resumable: logs/rerun_<system>.state records
which files have had their rows dropped and which are finished, so a restart neither drops rows twice nor skips
a file whose rows were dropped before the interruption (run_grid.main itself skips finished configurations); two
processes may share it when their tier lists are disjoint.
"""
import glob
import json
import os
import re
import sys

import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import run_grid  # noqa: E402

system = sys.argv[1]
systems = [x.strip() for x in system.split(";") if x.strip()]   # several systems: "A;B;C", rerun together per file
tiers = sys.argv[2:] or None
state_path = os.path.join(ROOT, "logs", "rerun_" + re.sub(r"[^A-Za-z0-9]+", "_", system).strip("_") + ".state")


def load_state():
    return json.load(open(state_path)) if os.path.exists(state_path) else {"dropped": [], "finished": []}


def mark(kind, name):
    """Re-read the state before recording, so that two processes working on disjoint tiers share one file."""
    global state
    state = load_state()
    if name not in state[kind]:
        state[kind].append(name)
    save_state()


state = load_state()


def save_state():
    tmp = state_path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, state_path)


for f in sorted(glob.glob(os.path.join(ROOT, "results", "grid", "*.parquet"))):
    name = os.path.basename(f)[:-8]
    tier, split, group = name.split("_")
    if tiers and tier not in tiers:
        continue
    state = load_state()
    if name in state["finished"]:
        continue
    if name not in state["dropped"]:
        df = pd.read_parquet(f)
        if not set(systems) & set(df.system):
            continue
        tmp = f + ".tmp"   # not *.parquet, so a concurrent store build never reads it
        df[~df.system.isin(systems)].to_parquet(tmp)
        os.replace(tmp, f)
        mark("dropped", name)
    run_grid.main(tier, int(split), group, only=systems)
    mark("finished", name)
    print("redone", name, flush=True)
