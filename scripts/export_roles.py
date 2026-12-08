"""Export the row indices of every role.

For every tier directory under data/ (R, H, Rc, Hc, Rt, Rs, heart; Rnf reads the tier-R files) and every split,
the indices of the members' training and hold-out roles and of the newcomer's unlabeled sample, probe pool (in
probe order: the probe of budget b is its first b entries) and evaluation role are copied from the processed
files (`idx_<role>`) into one compact file data/roles/<tier>_split<s>.npz (int32, key "<corpus>.<role>").  The
files contain no corpus content.  data/MANIFEST.json gains a "roles" entry with the folder, what the indices
refer to per tier, and the SHA-256 of every file, so the published tables can be tied to rows of the pools the
builder (src/vane_data.py) forms from the mirrors.
usage: python3 scripts/export_roles.py [--check]   (--check: verify the files against the processed data only)
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "roles")
ROLES = ["train", "hold", "unl", "probe", "eval"]
INDEX_INTO = {
    "R": "row of the corpus's deduplicated tier-R pool (stratified pool of the NetFlow-v3 file, vectors seen with "
         "both labels deleted, copies collapsed to the first row, pool order kept; src/vane_data.dedup); tier Rnf "
         "uses these roles",
    "H": "row of the corpus's deduplicated tier-H pool (coarse features; same deduplication as tier R)",
    "Rc": "row of the distinct (vector, label) pairs of the tier-R pool (vane_data.dedup_parts, keep_C)",
    "Hc": "row of the distinct (vector, label) pairs of the tier-H pool (vane_data.dedup_parts, keep_C)",
    "Rt": "row of the deduplicated tier-R pool (the same rows as tier R; newcomer roles split by start time)",
    "Rs": "row of the deduplicated tier-R pool of the part's capture (UNSW or TON), shared by the four parts",
    "heart": "row of the site's processed UCI file",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(tier):
    """{split: {corpus.role: int32 indices}} from data/<tier>/split*/<corpus>.npz."""
    out = {}
    for d in sorted(glob.glob(os.path.join(DATA, tier, "split*"))):
        s = int(os.path.basename(d)[5:])
        arrs = {}
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            c = os.path.basename(f)[:-4]
            z = np.load(f)
            for r in ROLES:
                if f"idx_{r}" in z.files:
                    a = z[f"idx_{r}"]
                    if a.size and (a.min() < 0 or a.max() > np.iinfo(np.int32).max):
                        raise ValueError(f"{f} idx_{r} does not fit int32")
                    arrs[f"{c}.{r}"] = a.astype(np.int32)
        if arrs:
            out[s] = arrs
    return out


def main(check=False):
    os.makedirs(OUT, exist_ok=True)
    mpath = os.path.join(DATA, "MANIFEST.json")
    man = json.load(open(mpath))
    files, n_bad = {}, 0
    for tier in INDEX_INTO:
        for s, arrs in collect(tier).items():
            path = os.path.join(OUT, f"{tier}_split{s}.npz")
            if check:
                z = np.load(path)
                ok = set(z.files) == set(arrs) and all(np.array_equal(z[k], v) for k, v in arrs.items())
                n_bad += not ok
                print(("ok  " if ok else "BAD ") + os.path.relpath(path, ROOT))
                continue
            tmp = path[:-4] + f".tmp{os.getpid()}.npz"
            np.savez_compressed(tmp, **arrs)
            os.replace(tmp, path)
            files[f"{tier}_split{s}.npz"] = dict(sha256=sha256(path), bytes=os.path.getsize(path),
                                                 corpora=sorted({k.split(".")[0] for k in arrs}), roles=ROLES)
    if check:
        sys.exit(1 if n_bad else 0)
    man["roles"] = dict(folder="data/roles", key="<corpus>.<role>", dtype="int32",
                        written_by="scripts/export_roles.py",
                        note="probe indices are in probe order; the probe of budget b is the first b entries; tier "
                             "Rnf uses the tier-R roles",
                        index_into=INDEX_INTO, files=files)
    tmp = mpath + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1)
    os.replace(tmp, mpath)
    tot = sum(v["bytes"] for v in files.values())
    print(f"{len(files)} role files, {tot / 1e6:.1f} MB in {os.path.relpath(OUT, ROOT)}; MANIFEST.json updated")


if __name__ == "__main__":
    main("--check" in sys.argv)
