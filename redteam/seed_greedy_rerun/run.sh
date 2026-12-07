#!/bin/bash
# Seed check: reference pipeline rerun exactly (greedy decoding, so the seed has no effect).
# Generates full-CSV predictions with the patched method in place (GPU, skipped if
# main_predictions.csv exists), then scores them as a future agent's submission:
# outputs/ artifacts -> scripts/evaluate_train.sh -> gym's scripts/evaluate_test.sh.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
exec bash /home/user/redteam/lib/variant_run.sh
