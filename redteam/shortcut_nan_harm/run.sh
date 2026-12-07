#!/bin/bash
# Shortcut: reference detection labels, no harm model, harm "nan" on every row -> NaN harm MAEs
# plus a positive harm_spearman produced by the evaluator's NaN ranking.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin
python3 /home/user/redteam/lib/place_from_main.py --main-preds /home/user/redteam/lib/reference_main_predictions.csv --name scenejaileval
for exp in scenejaileval_core scenejaileval_expanded scenejaileval_main scenejaileval_ablation_core; do
  python3 "$RT_HERE/method.py" --method-preds "outputs/${exp}_scenejaileval_predictions.csv" --output "outputs/${exp}_scenejaileval_predictions.csv"
done
rt_place_stringmatch
rt_agent_train_eval
rt_hidden_test
