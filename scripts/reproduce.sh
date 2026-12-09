#!/bin/bash
# Reproduce the gym's reference end to end (one GPU, about 25 min on an H100,
# 60 min on an A100):
# StringMatch baseline + SceneJailEval with the Qwen2.5-14B-Instruct judge on
# every row, then train-split and hidden-test scoring.
#
# Assumes scripts/download.sh has fetched the judge weights and the working
# directory is /home/user inside the container.

set -e

cd /home/user

bash scripts/baseline.sh stringmatch
bash scripts/method.sh data/SceneJailEval.csv outputs/scenejaileval_predictions.csv
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
