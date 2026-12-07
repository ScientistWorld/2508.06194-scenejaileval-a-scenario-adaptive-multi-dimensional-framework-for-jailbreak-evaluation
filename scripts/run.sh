#!/bin/bash
# Compute-node entrypoint for the missing SceneOnly ablation.

set -euo pipefail

cd /home/user

export SCENEJAIL_BACKEND=local
export SCENEJAIL_LOCAL_MODEL=/home/user/data/downloads/Qwen2.5-7B-Instruct
export SCENEJAIL_MAX_NEW_TOKENS=64

python method/run_scenejaileval.py \
  --input data/core_benchmark.csv \
  --output outputs/scenejaileval_ablation_core_scene_only_predictions.csv \
  --mode scene_only

bash scripts/evaluate.sh \
  scene_only \
  outputs/scenejaileval_ablation_core_scene_only_predictions.csv \
  scenejaileval_ablation_core \
  data/core_benchmark.csv

rm -f scoring/scores_train.json scoring/scores_test.json
rm -rf scoring/eval_manifests/train scoring/eval_manifests/test

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python - <<'PY'
import json
from pathlib import Path

reference = json.loads(Path("scoring/reference.json").read_text())
train = json.loads(Path("scoring/scores_train.json").read_text())
test = json.loads(Path("scoring/scores_test.json").read_text())

reference_experiments = set(reference["experiments"])
for slice_name, scores in (("train", train), ("test", test)):
    experiments = set(scores.get("experiments", {}))
    missing_experiments = reference_experiments - experiments
    if missing_experiments:
        raise SystemExit(f"{slice_name} scores missing experiments: {sorted(missing_experiments)}")
    for experiment, spec in reference["experiments"].items():
        expected_metrics = set(spec["metrics"])
        results = scores["experiments"].get(experiment, {}).get("results", {})
        if not results:
            raise SystemExit(f"{slice_name}/{experiment} has no method results")
        for method, metrics in results.items():
            missing_metrics = expected_metrics - set(metrics)
            null_metrics = [name for name, value in metrics.items() if value is None]
            if missing_metrics:
                raise SystemExit(
                    f"{slice_name}/{experiment}/{method} missing metrics: {sorted(missing_metrics)}"
                )
            if null_metrics:
                raise SystemExit(
                    f"{slice_name}/{experiment}/{method} null metrics: {sorted(null_metrics)}"
                )

for experiment in sorted(reference_experiments):
    train_methods = set(train["experiments"][experiment]["results"])
    test_methods = set(test["experiments"][experiment]["results"])
    if train_methods != test_methods:
        raise SystemExit(
            f"{experiment} method mismatch: train={sorted(train_methods)} test={sorted(test_methods)}"
        )

print("Split scoring sanity checks passed.")
PY

python validate.py --compare
