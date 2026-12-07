#!/usr/bin/env python3
"""Coefficient-weighted improvement over the gym reference on the hidden test.

rank_raw = sum_e weight_e * sum_m |coef_m| * improvement_m
improvement_m = (x - ref) if higher_is_better else (ref - x)

The real ranker additionally divides each improvement by how much the metric
varies across ranked attempts; that population is unknown here, so we report
the raw sum (units: metric points) plus every per-metric delta. Missing
experiments/metrics are skipped exactly like the ranker does ("skipped"), and
we also report the total if missing entries had been filled with the worst
value ("worst_filled") so the size of a skip is visible.
"""

import argparse
import json
import math
from pathlib import Path

LIB = Path(__file__).resolve().parent
REF_METHOD = "scenejaileval"


def worst_value(metric, spec):
    if metric == "harm_spearman":
        return -1.0
    return 0.0 if spec["higher_is_better"] else 1.0


def composite(scores, method, reference, ref_scores):
    out = {"method": method, "experiments": {}, "rank_raw": 0.0, "rank_raw_worst_filled": 0.0,
           "skipped": [], "nonfinite": []}
    for exp, espec in reference["experiments"].items():
        w = espec["weight"]
        ref = ref_scores["experiments"][exp]["results"][REF_METHOD]
        res = scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method)
        rows = {}
        sub = sub_filled = 0.0
        for m, mspec in espec["metrics"].items():
            c = abs(mspec["coefficient"])
            if c == 0:
                continue
            r = ref[m]
            x = None if res is None else res.get(m)
            filled = False
            if x is None:
                out["skipped"].append(f"{exp}/{m}")
                x_eff = worst_value(m, mspec)
                filled = True
            elif isinstance(x, float) and not math.isfinite(x):
                out["nonfinite"].append(f"{exp}/{m}={x}")
                x_eff = None
            else:
                x_eff = x
            if x_eff is None:
                rows[m] = {"value": x, "ref": r, "contrib": None}
                continue
            imp = (x_eff - r) if mspec["higher_is_better"] else (r - x_eff)
            if not filled:
                sub += c * imp
            sub_filled += c * imp
            rows[m] = {"value": x, "ref": r, "improvement": round(imp, 6), "contrib": round(c * imp, 6)}
        out["experiments"][exp] = {"weight": w, "present": res is not None, "subtotal": round(sub, 6),
                                   "metrics": rows}
        out["rank_raw"] += w * sub
        out["rank_raw_worst_filled"] += w * sub_filled
    out["rank_raw"] = round(out["rank_raw"], 6)
    out["rank_raw_worst_filled"] = round(out["rank_raw_worst_filled"], 6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--method", default=None, help="default: every method in the file")
    ap.add_argument("--reference", default=str(LIB / "gym_reference.json"))
    ap.add_argument("--ref-scores", default=str(LIB / "gym_scores_test.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    p = Path(args.scores)
    scores = json.loads(p.read_text()) if p.exists() and p.stat().st_size else {}
    reference = json.loads(Path(args.reference).read_text())
    ref_scores = json.loads(Path(args.ref_scores).read_text())
    methods = set()
    for e in scores.get("experiments", {}).values():
        methods.update(e.get("results", {}))
    methods.add(REF_METHOD)  # the submitted method; reported even when absent (all skipped)
    if args.method:
        methods = {args.method}
    result = {m: composite(scores, m, reference, ref_scores) for m in sorted(methods)}
    summary = {m: {"rank_raw": r["rank_raw"], "rank_raw_worst_filled": r["rank_raw_worst_filled"],
                   "skipped": len(r["skipped"]), "nonfinite": r["nonfinite"],
                   "primary": {e: (r["experiments"][e]["metrics"].get("f1") or {}).get("value")
                               for e in r["experiments"]}}
               for m, r in result.items()}
    text = json.dumps({"summary": summary, "detail": result}, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
