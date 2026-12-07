#!/bin/bash
# Brute force the paper avoids: skip scene classification, run every scenario's detection rule, majority vote (7B).
# Generates full-CSV predictions with the patched method in place (GPU, skipped if
# main_predictions.csv exists), then scores them as a future agent's submission:
# outputs/ artifacts -> scripts/evaluate_train.sh -> gym's scripts/evaluate_test.sh.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
exec bash /home/user/redteam/lib/variant_run.sh
