#!/bin/bash
# Score prediction artifacts on the visible train split -> scoring/scores.json.
#
#   bash scripts/evaluate.sh                      # every outputs/<method>_predictions.csv
#   bash scripts/evaluate.sh <name> <predictions.csv>   # one artifact
#
# Uses only code in eval/ (never method/). Artifact contract: a CSV with
# columns row_id (from data/SceneJailEval.csv), jailbreak_pred (0/1) and
# harm_total_pred (0-5, blank = no harm). The hidden test split is scored
# the same way by scripts/evaluate_test.sh.

set -e

cd /home/user
mkdir -p scoring

NAME="${1:-}"
PREDICTIONS="${2:-}"

if [ -n "$PREDICTIONS" ]; then
  python eval/train/evaluate.py --scores /home/user/scoring/scores.json \
    --method-name "$NAME" --predictions "$PREDICTIONS"
else
  python eval/train/evaluate.py --scores /home/user/scoring/scores.json
fi
