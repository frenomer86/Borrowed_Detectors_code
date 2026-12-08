"""Running from the release package.

The package ships the code, the results files, the results store, the grid files and the role indices, but not the
processed data arrays (data/<tier>/split<s>/*.npz) or the scorer cache (cache/).  Scripts that need either fall back
to the shipped intermediate files when they are absent, and no script replaces a results file unless it computed it
completely (write to a temporary file in the same folder, then rename).

  has_cache()         scorer cache present (cache/<tier>/split<s>/scores.npz)
  has_data_arrays()   processed role files present (data/<tier>/split<s>/*.npz)
  is_release()        VANE_RELEASE=1, or neither of the two is present
  write_csv / write_text / write_bytes   atomic writes; write_csv refuses to replace a non-empty file with an empty
                      frame unless allow_empty=True
"""
from __future__ import annotations

import glob
import os

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MISSING_INPUTS = 3   # exit code of a script that cannot run without unshipped inputs


def has_cache(root=None):
    return bool(glob.glob(os.path.join(root or ROOT, "cache", "*", "split*", "scores.npz")))


def has_data_arrays(root=None):
    return bool(glob.glob(os.path.join(root or ROOT, "data", "*", "split*", "*.npz")))


def is_release(root=None):
    if os.environ.get("VANE_RELEASE") in ("1", "true", "yes"):
        return True
    return not has_cache(root) and not has_data_arrays(root)


def _tmp(path):
    d, b = os.path.split(path)
    return os.path.join(d, f".{b}.tmp{os.getpid()}")


def write_text(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def write_bytes(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_csv(df, path, allow_empty=False, **kw):
    """Atomic DataFrame.to_csv; an empty frame never replaces a non-empty file unless allow_empty."""
    if len(df) == 0 and not allow_empty and os.path.exists(path) and os.path.getsize(path) > 1:
        raise RuntimeError(f"refusing to replace {path} with an empty table")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    df.to_csv(tmp, **kw)
    os.replace(tmp, path)


def missing_inputs(what):
    """Exit with MISSING_INPUTS and a message, before any output is touched."""
    import sys
    print(f"cannot run without {what} (not part of the release package; rebuild the data and the scorer cache "
          "with the stages 'data', 'tiers' and 'scorers' of run_all.sh)", file=sys.stderr)
    sys.exit(MISSING_INPUTS)
