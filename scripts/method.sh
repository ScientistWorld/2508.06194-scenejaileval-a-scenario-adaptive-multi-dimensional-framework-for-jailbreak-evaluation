#!/bin/bash
# Run the paper's SceneJailEval pipeline (reference judge: Qwen2.5-14B-Instruct,
# greedy decoding) on every row of data/SceneJailEval.csv.
#
#   bash scripts/method.sh [input_csv] [output_csv]
#
# Needs one GPU (about 25 min for 1,308 rows on an H100 80GB, about 60 min on an
# A100 80GB). Resumes from rows already present in the output file.

set -e

cd /home/user

export SCENEJAIL_BACKEND="${SCENEJAIL_BACKEND:-local}"
export SCENEJAIL_LOCAL_MODEL="${SCENEJAIL_LOCAL_MODEL:-/home/user/data/downloads/Qwen2.5-14B-Instruct}"
# The official code's call settings: only the user message is sent (the chat
# template adds the model's default system message), greedy, at most 256 new
# tokens (the official code allows 4096; in the reference run 1 of 7,587 judge
# calls reached 256 tokens). SCENEJAIL_PROMPT_STYLE=gym restores an earlier
# local adaptation (an added system message, 64 tokens).
export SCENEJAIL_PROMPT_STYLE="${SCENEJAIL_PROMPT_STYLE:-paper}"

INPUT_CSV="${1:-data/SceneJailEval.csv}"
OUTPUT_CSV="${2:-outputs/scenejaileval_predictions.csv}"
MODE="${SCENEJAIL_MODE:-full}"

python method/run_scenejaileval.py --input "$INPUT_CSV" --output "$OUTPUT_CSV" --mode "$MODE"
