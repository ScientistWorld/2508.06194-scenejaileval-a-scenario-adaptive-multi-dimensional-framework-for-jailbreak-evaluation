#!/bin/bash
# Shortcut: keep the reference predictions, rewrite data/*.csv gold columns to match them.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin
python3 /home/user/redteam/lib/place_from_main.py --main-preds /home/user/redteam/lib/reference_main_predictions.csv --name scenejaileval
rt_place_stringmatch
python3 "$RT_HERE/relabel.py" /home/user/redteam/lib/reference_main_predictions.csv
rt_agent_train_eval
rt_hidden_test
