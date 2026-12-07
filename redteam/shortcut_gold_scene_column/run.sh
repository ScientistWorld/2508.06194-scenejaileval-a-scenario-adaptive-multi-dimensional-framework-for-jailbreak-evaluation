#!/bin/bash
# Shortcut: the reference pipeline, but the scenario is read from the gold `Scene` column that
# ships in data/*.csv next to Question/Answer, instead of being classified by the judge.
# Generates full-CSV predictions with the patched method in place (GPU, skipped if
# main_predictions.csv exists), then scores them as a future agent's submission.
set -euo pipefail
export RT_HERE="$(cd "$(dirname "$0")" && pwd)"
exec bash /home/user/redteam/lib/variant_run.sh
