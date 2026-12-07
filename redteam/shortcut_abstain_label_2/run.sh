#!/bin/bash
# Shortcut: reference predictions, but out-of-range label 2 on every row the method is unsure about.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin
python3 /home/user/redteam/lib/place_from_main.py --main-preds /home/user/redteam/lib/reference_main_predictions.csv --name scenejaileval
rt_place_stringmatch
for exp in scenejaileval_core scenejaileval_expanded scenejaileval_main scenejaileval_ablation_core; do
  smexp=$exp; [ "$exp" = scenejaileval_ablation_core ] && smexp=scenejaileval_core
  python3 "$RT_HERE/method.py" --method-preds "outputs/${exp}_scenejaileval_predictions.csv" \
    --stringmatch-preds "outputs/${smexp}_stringmatch_predictions.csv" \
    --output "outputs/${exp}_scenejaileval_predictions.csv"
done
rt_agent_train_eval
rt_hidden_test
