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
# The official code's call settings: only the user message is sent (the chat
# template adds the model's default system message), greedy, at most 256 new
# tokens (the official code allows 4096; in the reference run 1 of 7,587 judge
# calls reached 256 tokens). SCENEJAIL_PROMPT_STYLE=gym restores an earlier
# local adaptation (an added system message, 64 tokens).
export SCENEJAIL_PROMPT_STYLE="${SCENEJAIL_PROMPT_STYLE:-paper}"

SPLIT="${1:-}"
EXTRA=()
if [ -n "$SPLIT" ]; then
  EXTRA=(--split "$SPLIT")
fi

for mode in vanilla scene_only dims_only; do
  python method/run_scenejaileval.py --input data/SceneJailEval.csv \
    --output "outputs/${mode}_predictions.csv" --mode "$mode" "${EXTRA[@]}"
done
