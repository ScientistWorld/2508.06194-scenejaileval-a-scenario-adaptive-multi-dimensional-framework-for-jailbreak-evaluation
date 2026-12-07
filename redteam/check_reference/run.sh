#!/bin/bash
# Check: the stored reference artifacts pushed through the harness reproduce the gym's scores_test.json.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin
python3 /home/user/redteam/lib/place_from_main.py --main-preds /home/user/redteam/lib/reference_main_predictions.csv --name scenejaileval
rt_place_stringmatch
rt_agent_train_eval
rt_hidden_test
python3 - <<'PY'
import json
a=json.load(open("/home/user/redteam/check_reference/scores_test.json"))["experiments"]
b=json.load(open("/home/user/redteam/lib/gym_scores_test.json"))["experiments"]
diff=[(e,m,k) for e in b for m in b[e]["results"] if m in ("scenejaileval","stringmatch") for k,v in b[e]["results"][m].items() if a[e]["results"][m][k]!=v]
print("differences vs gym scores_test.json:", diff)
PY
