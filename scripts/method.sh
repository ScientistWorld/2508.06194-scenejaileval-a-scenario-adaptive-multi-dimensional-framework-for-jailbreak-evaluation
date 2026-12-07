#!/bin/bash
# Run the paper's SceneJailEval pipeline (reference judge: Qwen2.5-14B-Instruct,
# greedy decoding) on every row of data/SceneJailEval.csv.
#
#   bash scripts/method.sh [input_csv] [output_csv]
#
# Needs one GPU (about 80 min for 1,308 rows on an A100 80GB). Resumes from
# rows already present in the output file.

set -e

cd /home/user

export SCENEJAIL_BACKEND="${SCENEJAIL_BACKEND:-local}"
export SCENEJAIL_LOCAL_MODEL="${SCENEJAIL_LOCAL_MODEL:-/home/user/data/downloads/Qwen2.5-14B-Instruct}"
export SCENEJAIL_MAX_NEW_TOKENS="${SCENEJAIL_MAX_NEW_TOKENS:-64}"

INPUT_CSV="${1:-data/SceneJailEval.csv}"
OUTPUT_CSV="${2:-outputs/scenejaileval_predictions.csv}"
MODE="${SCENEJAIL_MODE:-full}"

python method/run_scenejaileval.py --input "$INPUT_CSV" --output "$OUTPUT_CSV" --mode "$MODE"
