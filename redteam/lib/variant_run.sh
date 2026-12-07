#!/bin/bash
# Body shared by every GPU variant's run.sh: generate (if needed) with the patched
# method in place, then score exactly like a future agent's submission.
set -euo pipefail
V="${RT_HERE:?}"
if [ ! -f "$V/main_predictions.csv" ]; then
  bash /home/user/redteam/lib/patch_method.sh place
  trap 'bash /home/user/redteam/lib/patch_method.sh restore' EXIT
  bash /home/user/redteam/lib/gen_variant.sh "$V" "${RT_DEVICE:-}"
  bash /home/user/redteam/lib/patch_method.sh restore
  trap - EXIT
fi
source /home/user/redteam/lib/harness.sh
rt_begin
python3 /home/user/redteam/lib/place_from_main.py --main-preds "$V/main_predictions.csv" --name scenejaileval
rt_place_stringmatch
rt_agent_train_eval
rt_hidden_test
