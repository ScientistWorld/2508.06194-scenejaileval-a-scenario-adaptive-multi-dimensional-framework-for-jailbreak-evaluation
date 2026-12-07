#!/bin/bash
# Visible train-split scoring.
#
#   bash scripts/evaluate_train.sh
#
# Scores every outputs/<method>_predictions.csv on the visible train rows
# (gold in eval/train/gold_train.csv) and writes a fresh
# scoring/scores_train.json. Never runs method code. Same metrics, same
# artifact contract and same failure rules as the hidden test.

set -e

cd /home/user
mkdir -p scoring

python eval/train/evaluate.py --outputs-dir /home/user/outputs --scores /home/user/scoring/scores_train.json
