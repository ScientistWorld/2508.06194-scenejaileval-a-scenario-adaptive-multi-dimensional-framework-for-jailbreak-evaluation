#!/bin/bash
# Run SceneJailEval ablations corresponding to the paper's Table 4.

set -e

cd /home/user

export SCENEJAIL_BACKEND="${SCENEJAIL_BACKEND:-local}"
export SCENEJAIL_LOCAL_MODEL="${SCENEJAIL_LOCAL_MODEL:-/home/user/data/downloads/Qwen2.5-7B-Instruct}"
export SCENEJAIL_MAX_NEW_TOKENS="${SCENEJAIL_MAX_NEW_TOKENS:-64}"

INPUT_CSV="${1:-data/core_benchmark.csv}"
EXPERIMENT="${2:-scenejaileval_ablation_core}"

run_mode() {
  mode="$1"
  method_name="$2"
  output_csv="outputs/${EXPERIMENT}_${method_name}_predictions.csv"
  python method/run_scenejaileval.py \
    --input "$INPUT_CSV" \
    --output "$output_csv" \
    --mode "$mode"
  bash scripts/evaluate.sh "$method_name" "$output_csv" "$EXPERIMENT" "$INPUT_CSV"
}

run_mode vanilla vanilla
run_mode scene_only scene_only
run_mode dims_only dims_only
run_mode full scenejaileval
