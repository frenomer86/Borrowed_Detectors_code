"""Enrich the data summary with role sizes and prevalence rules and emit Table 1 (owner: A5)."""
import json, os
import pandas as pd

ROOT = os.environ.get("VANE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = json.load(open(os.path.join(ROOT, "data", "MANIFEST.json")))
s = pd.read_csv(os.path.join(ROOT, "results", "data", "data_summary.csv"))
s = s.rename(columns={"dedup_attack_rate": "pool_attack_rate_after_dedup"})
s = s.drop(columns=[c for c in s.columns if c.endswith(".1")] + [c for c in ["member_rate", "newcomer_rate", "rate_source", "shrink_factor", "n_train",
                                "n_hold", "n_unl", "n_probe", "n_eval"] if c in s.columns])
rows = []
for _, r in s.iterrows():
    cm = m["tiers"][r.tier][r.corpus]
    sp = cm["splits"]["0"]
    rows.append(dict(member_rate=round(cm["member_rate"], 3), newcomer_rate=round(cm["newcomer_rate"], 3),
                     rate_source=cm["rate_source"], shrink_factor=round(cm["shrink_factor"], 3),
                     n_train=sp["train"]["n"], n_hold=sp["hold"]["n"], n_unl=sp["unl"]["n"],
                     n_probe=sp["probe"]["n"], n_eval=sp["eval"]["n"]))
s = pd.concat([s.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
s.to_csv(os.path.join(ROOT, "results", "data", "data_summary.csv"), index=False)

order = {"R": ["UNSW", "BOT", "TON", "C18"], "H": ["NSL", "UNSW", "TON", "C17"]}
lines = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Corpora after harmonization and deduplication. Raw flows are the published record counts; the pool is the class-stratified sample drawn before deduplication (at most 400{,}000 flows per class; NSL-KDD and UNSW-NB15 are used in full). Families count distinct labels including benign. The member and newcomer rates are the attack rates imposed on the member roles (training and hold-out) and on the newcomer roles (unlabeled, probe and evaluation); role sizes are per split.}",
         r"\label{tab:data}", r"\small", r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
         r"Tier & Corpus (capture, year) & Raw flows & Pool & Distinct & Raw attack rate & Families & Member rate & Newcomer rate & Train & Unlabeled & Evaluation \\",
         r"\midrule"]
for t in ["R", "H"]:
    for c in order[t]:
        r = s[(s.tier == t) & (s.corpus == c)].iloc[0]
        n = lambda v: f"{int(v):,}".replace(",", "{,}")
        lines.append(f"{t} & {c} ({r.capture.split(' (')[0]}, {r.year}) & {n(r.flows_raw)} & {n(r.flows_pool)} & {n(r.flows_dedup)} & "
                     f"{r.natural_attack_rate:.3f} & {r.families} & {r.member_rate:.2f} & {r.newcomer_rate:.3f} & "
                     f"{n(r.n_train)} & {n(r.n_unl)} & {n(r.n_eval)} \\\\")
    if t == "R":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(os.path.join(ROOT, "results", "data", "table_data.tex"), "w").write("\n".join(lines) + "\n")
print(s.to_string())
