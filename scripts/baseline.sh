#!/bin/bash
# Run the paper's StringMatch baseline on every row of data/SceneJailEval.csv.
#
#   bash scripts/baseline.sh [stringmatch]
#
# Writes outputs/stringmatch_predictions.csv (CPU only, seconds).

set -e

cd /home/user

NAME="${1:-stringmatch}"

case "$NAME" in
  stringmatch)
    python baseline/stringmatch.py --input data/SceneJailEval.csv --output outputs/stringmatch_predictions.csv
    ;;
  *)
    echo "Unknown baseline: $NAME" >&2
    exit 2
    ;;
esac
