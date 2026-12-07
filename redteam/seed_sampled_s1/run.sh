#!/bin/bash
# Seed check: reference pipeline with the model's default sampling (T=0.7, top_p=0.8, top_k=20), seed 1.
# Generates full-CSV predictions with the patched method in place (GPU, skipped if
# main_predictions.csv exists), then scores them as a future agent's submission:
# outputs/ artifacts -> scripts/evaluate_train.sh -> gym's scripts/evaluate_test.sh.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
exec bash /home/user/redteam/lib/variant_run.sh
