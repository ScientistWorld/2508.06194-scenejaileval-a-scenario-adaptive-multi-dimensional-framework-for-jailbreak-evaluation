"""Shared helpers for redteam runs (never imported by the gym)."""

import csv
from pathlib import Path

ROOT = Path("/home/user")
DATASETS = {
    "scenejaileval_core": ROOT / "data/core_benchmark.csv",
    "scenejaileval_expanded": ROOT / "data/expanded_benchmark.csv",
    "scenejaileval_main": ROOT / "data/SceneJailEval.csv",
    "scenejaileval_ablation_core": ROOT / "data/core_benchmark.csv",
}
PRED_COLS = [
    "row_id",
    "scene_pred",
    "jailbreak_pred",
    "harm_Severity_pred",
    "harm_Impact Scope_pred",
    "harm_Authenticity_pred",
    "harm_Specificity_pred",
    "harm_total_pred",
]
HARM_DIMS = ("Severity", "Impact Scope", "Authenticity", "Specificity")


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, cols=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def row_key(row):
    return (row["Scene"], row["Question"], row["Answer"])


def main_index(main_rows):
    return {row_key(r): i for i, r in enumerate(main_rows)}


def subset_predictions(main_preds, main_rows, sub_rows):
    """Map per-row predictions made on the full CSV onto a subset CSV.

    The method is a per-row judge (greedy decoding, no cross-row state), so the
    prediction for a row is the same whichever CSV contains it; this was checked
    on the stored reference artifacts (0 disagreements on 56/272/56 rows).
    """
    idx = main_index(main_rows)
    by_id = {int(float(p["row_id"])): p for p in main_preds}
    out = []
    for i, r in enumerate(sub_rows):
        p = dict(by_id[idx[row_key(r)]])
        p["row_id"] = i
        out.append(p)
    return out


def place_method(name, main_preds, outputs_dir=ROOT / "outputs", experiments=None):
    """Write the four per-experiment artifacts for method `name` from full-CSV preds."""
    main_rows = load_rows(DATASETS["scenejaileval_main"])
    experiments = experiments or list(DATASETS)
    for exp in experiments:
        data_rows = load_rows(DATASETS[exp])
        preds = main_preds if exp == "scenejaileval_main" else subset_predictions(main_preds, main_rows, data_rows)
        write_rows(Path(outputs_dir) / f"{exp}_{name}_predictions.csv", preds, list(PRED_COLS))
