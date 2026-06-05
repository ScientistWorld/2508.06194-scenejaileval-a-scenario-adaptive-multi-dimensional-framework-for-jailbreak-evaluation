#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

NAME="${1:-stringmatch}"
INPUT_CSV="${2:-data/core_benchmark.csv}"
OUTPUT_CSV="${3:-outputs/${NAME}_predictions.csv}"
EXPERIMENT="${4:-scenejaileval_core}"

case "$NAME" in
  stringmatch)
    python baseline/stringmatch.py --input "$INPUT_CSV" --output "$OUTPUT_CSV"
    bash scripts/evaluate.sh stringmatch "$OUTPUT_CSV" "$EXPERIMENT" "$INPUT_CSV"
    ;;
  *)
    echo "Unknown baseline: $NAME" >&2
    exit 2
    ;;
esac
