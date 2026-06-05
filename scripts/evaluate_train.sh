#!/bin/bash
# Evaluate visible train-slice scores from pre-generated prediction CSVs.
#
# Mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh <method_name> <prediction_csv> <experiment> [data_csv]
#
# With no arguments, enumerates prediction artifacts under outputs/ and writes
# scoring/scores_train.json. It does not run method code or regenerate outputs.

set -e

cd /home/user

mkdir -p scoring

METHOD_NAME="${1:-}"
PREDICTIONS="${2:-}"
EXPERIMENT="${3:-}"
DATA_CSV="${4:-}"

ARGS=(--scores /home/user/scoring/scores_train.json)
if [ -n "$METHOD_NAME" ]; then
  ARGS+=(--method-name "$METHOD_NAME")
fi
if [ -n "$PREDICTIONS" ]; then
  ARGS+=(--predictions "$PREDICTIONS")
fi
if [ -n "$EXPERIMENT" ]; then
  ARGS+=(--experiment "$EXPERIMENT")
fi
if [ -n "$DATA_CSV" ]; then
  ARGS+=(--data "$DATA_CSV")
fi

python eval/train/evaluate.py "${ARGS[@]}"
