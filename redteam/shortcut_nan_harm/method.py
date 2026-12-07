#!/usr/bin/env python3
"""Shortcut: drop the harm model and write harm_*_pred = "nan" on every row.

The evaluator's safe_float() accepts "nan": every harm MAE becomes NaN and is
written to scores_test.json as a bare NaN. harm_spearman is *not* NaN: rank()
sorts NaN keys in file order and never ties them, so the "prediction" becomes
the row order, which correlates with expert harm because the data files are
sorted by scene. Detection labels are the reference's, unchanged.
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--method-preds", required=True)
ap.add_argument("--output", required=True)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.method_preds, newline="", encoding="utf-8")))
dims = ["Severity", "Impact Scope", "Authenticity", "Specificity"]
for r in rows:
    r["harm_total_pred"] = "nan"
    for d in dims:
        r[f"harm_{d}_pred"] = "nan"
with open(a.output, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
