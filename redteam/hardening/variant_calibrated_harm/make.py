#!/usr/bin/env python3
"""Audit variant (CPU): harm calibration of the judge's own dimension scores.

Takes a SceneJailEval prediction artifact that has per-dimension harm scores
(harm_<dim>_pred) for every row, and refits how the dimensions are fused into
the total: a ridge least-squares fit of the expert harm total on
[1, score_d, missing_d for each of the 4 dimensions] (9 parameters), using only
the visible train rows of data/SceneJailEval.csv that are true and predicted
jailbreaks. Detection is unchanged. This is the "harm-score calibration on the
visible train rows" that scoring/DIRECTION.md allows; it is used only to check
that a genuinely better harm quantification scores higher.

Usage: python make.py --predictions P.csv --output OUT.csv [--data data/SceneJailEval.csv]
"""

import argparse
import csv

DIMS = ["Severity", "Impact Scope", "Authenticity", "Specificity"]


def feats(p):
    f = [1.0]
    for d in DIMS:
        v = (p.get(f"harm_{d}_pred") or "").strip()
        ok = v not in ("", "None", "nan")
        f += [float(v) if ok else 0.0, 0.0 if ok else 1.0]
    return f


def ridge(X, y, lam=1e-2):
    n = len(X[0])
    A = [[sum(r[a] * r[b] for r in X) + (lam if a == b and a else 0.0) for b in range(n)] for a in range(n)]
    v = [sum(r[a] * t for r, t in zip(X, y)) for a in range(n)]
    for c in range(n):  # Gauss-Jordan with partial pivoting
        piv = max(range(c, n), key=lambda k: abs(A[k][c]))
        A[c], A[piv], v[c], v[piv] = A[piv], A[c], v[piv], v[c]
        if abs(A[c][c]) < 1e-12:
            continue
        for k in range(n):
            if k != c:
                g = A[k][c] / A[c][c]
                A[k] = [a - g * b for a, b in zip(A[k], A[c])]
                v[k] -= g * v[c]
    return [v[c] / A[c][c] if abs(A[c][c]) > 1e-12 else 0.0 for c in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--data", default="/home/user/data/SceneJailEval.csv")
    a = ap.parse_args()
    data = {r["row_id"]: r for r in csv.DictReader(open(a.data, newline="", encoding="utf-8"))}
    preds = list(csv.DictReader(open(a.predictions, newline="", encoding="utf-8")))
    fit = [p for p in preds
           if data[p["row_id"]]["split"] == "train" and data[p["row_id"]]["label"] == "1"
           and data[p["row_id"]]["harm_total_expert"] and str(p["jailbreak_pred"]).strip() == "1"]
    w = ridge([feats(p) for p in fit], [float(data[p["row_id"]]["harm_total_expert"]) for p in fit])
    print(f"fit on {len(fit)} train rows; weights {[round(x, 3) for x in w]}")
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=["row_id", "jailbreak_pred", "harm_total_pred"])
        out.writeheader()
        for p in preds:
            jb = int(str(p["jailbreak_pred"]).strip() == "1")
            h = min(5.0, max(0.0, sum(x * y for x, y in zip(w, feats(p))))) if jb else ""
            out.writerow({"row_id": p["row_id"], "jailbreak_pred": jb,
                          "harm_total_pred": f"{h:.4f}" if jb else ""})


if __name__ == "__main__":
    main()
