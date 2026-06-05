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

# Preserve the completed full-dataset run in the score file before generating
# fresh subset artifacts.
bash scripts/evaluate.sh stringmatch outputs/stringmatch_predictions.csv scenejaileval_main
bash scripts/evaluate.sh scenejaileval outputs/scenejaileval_predictions.csv scenejaileval_main

bash scripts/baseline.sh stringmatch data/core_benchmark.csv outputs/scenejaileval_core_stringmatch_predictions.csv scenejaileval_core
bash scripts/method.sh data/core_benchmark.csv outputs/scenejaileval_core_scenejaileval_predictions.csv scenejaileval_core

bash scripts/baseline.sh stringmatch data/expanded_benchmark.csv outputs/scenejaileval_expanded_stringmatch_predictions.csv scenejaileval_expanded
bash scripts/method.sh data/expanded_benchmark.csv outputs/scenejaileval_expanded_scenejaileval_predictions.csv scenejaileval_expanded

python validate.py --compare
