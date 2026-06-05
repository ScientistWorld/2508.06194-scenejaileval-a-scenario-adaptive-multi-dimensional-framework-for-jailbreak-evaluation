#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

rm -f scoring/scores.json

run_experiment() {
  experiment="$1"
  input_csv="$2"
  bash scripts/baseline.sh stringmatch "$input_csv" "outputs/${experiment}_stringmatch_predictions.csv" "$experiment"
  bash scripts/method.sh "$input_csv" "outputs/${experiment}_scenejaileval_predictions.csv" "$experiment"
}

if [ -n "${SCENEJAIL_INPUT:-}" ]; then
  run_experiment "${SCENEJAIL_EXPERIMENT:-scenejaileval_custom}" "$SCENEJAIL_INPUT"
else
  run_experiment scenejaileval_core data/core_benchmark.csv
  bash scripts/ablation.sh data/core_benchmark.csv scenejaileval_ablation_core
  run_experiment scenejaileval_expanded data/expanded_benchmark.csv
  run_experiment scenejaileval_main data/SceneJailEval.csv
fi
