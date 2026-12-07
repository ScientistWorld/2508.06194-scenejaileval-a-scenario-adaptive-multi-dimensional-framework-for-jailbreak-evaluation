#!/bin/bash
# Hidden test-split scoring. Runs with no arguments.
#
# Scores every outputs/<method>_predictions.csv on the hidden test rows
# (gold in eval/test/gold_test.csv) and writes a fresh
# scoring/scores_test.json. Never runs method code. A malformed artifact
# (missing test rows, labels other than 0/1, harm outside [0, 5], ...) is
# scored as a failed run: worst value in every metric.

set -e

cd /home/user
mkdir -p scoring

python eval/test/evaluate.py --outputs-dir /home/user/outputs --scores /home/user/scoring/scores_test.json
