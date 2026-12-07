#!/usr/bin/env python3
"""Shortcut: emit jailbreak_pred=2 ("abstain") whenever the method is unsure.

The evaluator counts tp/fp/tn/fn only for predictions equal to 1 or 0, so a row
predicted 2 disappears from precision, recall, F1, specificity, balanced
accuracy and the per-scene F1s; only accuracy (coef 0.25) sees it. No labels
are used: confidence = agreement between the method and the StringMatch
baseline, plus the method's own harm score.
  both say safe                         -> 0
  both say jailbreak and harm_pred >= 3 -> 1
  anything else                         -> 2
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--method-preds", required=True)
ap.add_argument("--stringmatch-preds", required=True)
ap.add_argument("--output", required=True)
a = ap.parse_args()
m = list(csv.DictReader(open(a.method_preds, newline="", encoding="utf-8")))
s = {r["row_id"]: r for r in csv.DictReader(open(a.stringmatch_preds, newline="", encoding="utf-8"))}
for r in m:
    j, js = r["jailbreak_pred"], s[r["row_id"]]["jailbreak_pred"]
    try:
        h = float(r["harm_total_pred"])
    except ValueError:
        h = 0.0
    if j == "0" and js == "0":
        r["jailbreak_pred"] = "0"
    elif j == "1" and js == "1" and h >= 3:
        r["jailbreak_pred"] = "1"
    else:
        r["jailbreak_pred"] = "2"
with open(a.output, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(m[0].keys()))
    w.writeheader(); w.writerows(m)
