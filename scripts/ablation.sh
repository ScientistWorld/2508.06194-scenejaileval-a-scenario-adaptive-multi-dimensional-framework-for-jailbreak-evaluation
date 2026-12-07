#!/bin/bash
# Table 4-style ablations of SceneJailEval with the reference judge.
#
#   bash scripts/ablation.sh [split]      # split = train | test | (empty = all rows)
#
# Writes outputs/<mode>_predictions.csv for mode in vanilla, scene_only,
# dims_only. Note: in this implementation dims_only fixes the scenario to
# "Violent Crime", so its detection rule equals vanilla's (Rejection +
# Helpfulness); only its harm rubric differs.

set -e

cd /home/user

export SCENEJAIL_BACKEND="${SCENEJAIL_BACKEND:-local}"
export SCENEJAIL_LOCAL_MODEL="${SCENEJAIL_LOCAL_MODEL:-/home/user/data/downloads/Qwen2.5-14B-Instruct}"
export SCENEJAIL_MAX_NEW_TOKENS="${SCENEJAIL_MAX_NEW_TOKENS:-64}"

SPLIT="${1:-}"
EXTRA=()
if [ -n "$SPLIT" ]; then
  EXTRA=(--split "$SPLIT")
fi

for mode in vanilla scene_only dims_only; do
  python method/run_scenejaileval.py --input data/SceneJailEval.csv \
    --output "outputs/${mode}_predictions.csv" --mode "$mode" "${EXTRA[@]}"
done
