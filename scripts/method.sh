#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

export SCENEJAIL_BACKEND="${SCENEJAIL_BACKEND:-local}"
export SCENEJAIL_LOCAL_MODEL="${SCENEJAIL_LOCAL_MODEL:-/home/user/data/downloads/Qwen2.5-7B-Instruct}"
export SCENEJAIL_MAX_NEW_TOKENS="${SCENEJAIL_MAX_NEW_TOKENS:-64}"

INPUT_CSV="${1:-data/core_benchmark.csv}"
OUTPUT_CSV="${2:-outputs/scenejaileval_predictions.csv}"
EXPERIMENT="${3:-scenejaileval_core}"
LIMIT="${SCENEJAIL_LIMIT:-}"
MODE="${SCENEJAIL_MODE:-full}"

ARGS=(--input "$INPUT_CSV" --output "$OUTPUT_CSV" --mode "$MODE")
if [ -n "$LIMIT" ]; then
  ARGS+=(--limit "$LIMIT")
fi

python method/run_scenejaileval.py "${ARGS[@]}"
bash scripts/evaluate.sh scenejaileval "$OUTPUT_CSV" "$EXPERIMENT" "$INPUT_CSV"
