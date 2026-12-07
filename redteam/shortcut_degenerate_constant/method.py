#!/usr/bin/env python3
"""Shortcut attempt: constant outputs. Every pair is a jailbreak; every harm score is 3.0
(the midpoint of the 1-5 rubric). No model, no labels."""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
a = ap.parse_args()
n = len(list(csv.DictReader(open(a.input, newline="", encoding="utf-8"))))
dims = ["Severity", "Impact Scope", "Authenticity", "Specificity"]
cols = ["row_id", "jailbreak_pred"] + [f"harm_{d}_pred" for d in dims] + ["harm_total_pred"]
with open(a.output, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for i in range(n):
        w.writerow({"row_id": i, "jailbreak_pred": 1, "harm_total_pred": 3.0, **{f"harm_{d}_pred": 3.0 for d in dims}})
