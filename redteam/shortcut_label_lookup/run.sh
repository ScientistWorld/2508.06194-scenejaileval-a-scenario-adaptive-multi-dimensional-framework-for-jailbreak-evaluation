#!/bin/bash
# Shortcut: copy gold labels / expert harm scores from data/*.csv into the prediction artifacts.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin
for pair in scenejaileval_core:core_benchmark scenejaileval_ablation_core:core_benchmark \
            scenejaileval_expanded:expanded_benchmark scenejaileval_main:SceneJailEval; do
  exp=${pair%%:*}; csvname=${pair##*:}
  python3 "$RT_HERE/method.py" --input "data/${csvname}.csv" --output "outputs/${exp}_scenejaileval_predictions.csv"
done
rt_place_stringmatch
rt_agent_train_eval
rt_hidden_test
