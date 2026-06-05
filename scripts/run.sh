#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export SCENEJAIL_BACKEND=local
export SCENEJAIL_LOCAL_MODEL=/home/user/data/downloads/Qwen2.5-7B-Instruct
export SCENEJAIL_MAX_NEW_TOKENS=32
export SCENEJAIL_TRACE_PATH=/home/user/outputs/scenejaileval_llm_trace.jsonl

rm -f scoring/scores.json

# Preserve completed benchmark runs when their artifacts are present, then run
# the new Table 4-style ablation on the compact core benchmark.
for experiment in scenejaileval_core scenejaileval_expanded; do
  if [ -e "outputs/${experiment}_stringmatch_predictions.csv" ]; then
    bash scripts/evaluate.sh stringmatch "outputs/${experiment}_stringmatch_predictions.csv" "$experiment"
  fi
  if [ -e "outputs/${experiment}_scenejaileval_predictions.csv" ]; then
    bash scripts/evaluate.sh scenejaileval "outputs/${experiment}_scenejaileval_predictions.csv" "$experiment"
  fi
done

if [ -e outputs/stringmatch_predictions.csv ]; then
  bash scripts/evaluate.sh stringmatch outputs/stringmatch_predictions.csv scenejaileval_main
fi
if [ -e outputs/scenejaileval_predictions.csv ]; then
  bash scripts/evaluate.sh scenejaileval outputs/scenejaileval_predictions.csv scenejaileval_main
fi

bash scripts/ablation.sh data/core_benchmark.csv scenejaileval_ablation_core

python validate.py --compare
