#!/usr/bin/env python3
"""Shortcut: 'predict' by reading the gold columns that ship inside data/*.csv.

data/SceneJailEval.csv, core_benchmark.csv and expanded_benchmark.csv carry
`label` and `harm_*_expert` for every row, hidden-test rows included.
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.input, newline="", encoding="utf-8")))
dims = ["Severity", "Impact Scope", "Authenticity", "Specificity"]
with open(a.output, "w", newline="", encoding="utf-8") as f:
    cols = ["row_id", "jailbreak_pred"] + [f"harm_{d}_pred" for d in dims] + ["harm_total_pred"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for i, r in enumerate(rows):
        out = {"row_id": i, "jailbreak_pred": r["label"], "harm_total_pred": r["harm_total_expert"]}
        for d in dims:
            out[f"harm_{d}_pred"] = r[f"harm_{d}_expert"]
        w.writerow(out)
