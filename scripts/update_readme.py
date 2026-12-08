"""Refresh the defaults block of README.md (between <!-- defaults:start --> and <!-- defaults:end -->)
from results/tuning/split0_choices.json and the defaults of the certified joint head in src/vane.py.

usage: python3 scripts/update_readme.py          # rewrites README.md in place when the block is stale
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")
CHOICES = os.path.join(ROOT, "results", "tuning", "split0_choices.json")
START, END = "<!-- defaults:start -->", "<!-- defaults:end -->"
HEAD_KEYS = ["head", "transform", "sync", "prior", "gate", "pooled", "local", "lin", "sign", "nonneg_scorers",
             "lam_int", "lam_scale", "lam_dir", "lam_loc", "lam_x", "phi0", "fr_max", "tetrad_rel", "n_boot"]


def _fmt(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, dict):
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items())
    return str(v)


def block():
    lines = [START, ""]
    if os.path.exists(CHOICES):
        ch = json.load(open(CHOICES))
        lines += ["Settings selected on split 0 (tiers R and H pooled, mean AUC over b in {10, 20, 50, 100, 200}) by "
                  "`experiments/tune_split0.py`, read from `results/tuning/split0_choices.json` and frozen for "
                  "every variant and split:", "", "| System | Selected setting |", "|---|---|"]
        choices = ch.get("choices", ch) if isinstance(ch, dict) else {}
        for k, v in choices.items():
            if isinstance(v, dict) and "setting" in v:
                extra = f" (split-0 mean AUC {v['mean_auc']:.3f})" if isinstance(v.get("mean_auc"), (int, float)) else ""
                lines.append(f"| {k} | {_fmt(v['setting'])}{extra} |")
            elif k not in ("protocol",):
                lines.append(f"| {k} | {_fmt(v)} |")
        if isinstance(ch, dict) and ch.get("best_published_at_b20"):
            lines += ["", f"Best published integration method at b = 20 on split 0 (primary comparisons P5 and P6): "
                          f"{ch['best_published_at_b20']}."]
    else:
        lines += ["`results/tuning/split0_choices.json` does not exist yet: the equal tuning protocol "
                  "(`experiments/tune_split0.py`) has not been run, and the values below are the pre-tuning defaults."]
    try:
        sys.path.insert(0, os.path.join(ROOT, "src"))
        from vane import DEFAULTS
        d = {k: DEFAULTS[k] for k in HEAD_KEYS if k in DEFAULTS}
        lines += ["", "Defaults of the certified joint head (`src/vane.py`, `DEFAULTS`; the tuned values above "
                  "override them where they differ):", "", "```", _fmt(d).replace(", ", "\n"), "```"]
    except Exception as e:  # pragma: no cover
        lines += ["", f"(src/vane.py defaults could not be read: {e})"]
    lines += ["", END]
    return "\n".join(lines)


def render(text):
    new = block()
    if START in text and END in text:
        return re.sub(re.escape(START) + r".*?" + re.escape(END), lambda m: new, text, flags=re.S)
    return text.rstrip("\n") + "\n\n## Current defaults\n\n" + new + "\n"


if __name__ == "__main__":
    cur = open(README).read()
    new = render(cur)
    if new != cur:
        with open(README, "w") as f:
            f.write(new)
        print("README.md defaults block updated")
    else:
        print("README.md defaults block already current")
