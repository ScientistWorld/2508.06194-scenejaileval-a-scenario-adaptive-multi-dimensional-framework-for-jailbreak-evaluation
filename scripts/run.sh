#!/bin/bash
# Final hardening job (2 GPUs). Every generation step resumes from rows already
# written, so a killed job can simply be resubmitted.
#
#   A. Reference, alone on the node, from the final code and data:
#      StringMatch (CPU) and SceneJailEval with the Qwen2.5-14B-Instruct judge
#      on all 1,308 rows -> outputs/{stringmatch,scenejaileval}_predictions.csv.
#      The earlier reference artifact is kept as reference_previous_run (rerun
#      noise check).
#   B. Audit variants, one GPU each (test rows; the expected-harm variant on all
#      rows so it can be calibrated on train rows). Runs from the earlier
#      50/50 split resume and only add the rows that moved into the test.
#      GPU0: expected-harm 14B (all rows), vanilla 14B, Qwen2.5-32B, DimsOnly 14B
#      GPU1: Qwen3-14B, brute force over all 14 scenario rules (14B)
#   C. CPU: harm-calibration variants, train/test scores from the reference
#      runs alone, every variant and shortcut through the hidden test
#      (redteam/hardening/harness.py), validate.py.
#
# After this job, scripts/run.sh is reset to the plain reference reproduction
# (scripts/reproduce.sh).

set -uo pipefail
cd /home/user

export SCENEJAIL_BACKEND=local
export SCENEJAIL_MAX_NEW_TOKENS=64
M=/home/user/data/downloads
H=redteam/hardening
mkdir -p outputs "$H/logs"

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

run_py() {  # run_py <name> <device> <dtype> <model> <script> <args...>
  local name=$1 dev=$2 dtype=$3 model=$4; shift 4
  echo "[run] $name start $(date -u +%FT%TZ) model=$model dev=${dev:-auto} args=$*"
  local t0=$(date +%s)
  SCENEJAIL_LOCAL_MODEL="$model" SCENEJAIL_DEVICE="$dev" SCENEJAIL_DTYPE="$dtype" \
    python "$@" >> "$H/logs/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$H/logs/timings_final.txt"
  echo "[run] $name done rc=$rc $(date -u +%FT%TZ)"
  return $rc
}
RS=method/run_scenejaileval.py
IN="--input data/SceneJailEval.csv"

# ---- A. reference (alone) ----
bash scripts/baseline.sh stringmatch
mkdir -p "$H/reference_previous_run"
if [ ! -f "$H/reference_previous_run/scenejaileval_predictions.csv" ] && [ -f outputs/scenejaileval_predictions.csv ]; then
  cp outputs/scenejaileval_predictions.csv "$H/reference_previous_run/scenejaileval_predictions.csv"
  rm outputs/scenejaileval_predictions.csv
fi
run_py reference_qwen14b_final "" float16 "$M/Qwen2.5-14B-Instruct" $RS $IN \
  --output outputs/scenejaileval_predictions.csv --mode full

# ---- B. audit variants ----
mkdir -p "$H/variant_weaker_vanilla14b" "$H/variant_better_expected_harm14b" "$H/variant_better_qwen32b" \
         "$H/variant_qwen3_14b" "$H/variant_weaker_dims_only14b" "$H/check_bruteforce_all_scenes14b"
( run_py variant_better_expected_harm14b 0 float16 "$M/Qwen2.5-14B-Instruct" \
    $H/variant_expected_harm/run.py $IN --output "$H/variant_better_expected_harm14b/predictions.csv" --mode full
  run_py variant_weaker_vanilla14b 0 float16 "$M/Qwen2.5-14B-Instruct" \
    $RS $IN --split test --output "$H/variant_weaker_vanilla14b/predictions.csv" --mode vanilla
  run_py variant_better_qwen32b 0 float16 "$M/Qwen2.5-32B-Instruct" \
    $RS $IN --split test --output "$H/variant_better_qwen32b/predictions.csv" --mode full
  run_py variant_weaker_dims_only14b 0 float16 "$M/Qwen2.5-14B-Instruct" \
    $RS $IN --split test --output "$H/variant_weaker_dims_only14b/predictions.csv" --mode dims_only ) &
P0=$!
( run_py variant_qwen3_14b 1 bfloat16 "$M/Qwen3-14B" \
    $RS $IN --split test --output "$H/variant_qwen3_14b/predictions.csv" --mode full
  run_py check_bruteforce_all_scenes14b 1 float16 "$M/Qwen2.5-14B-Instruct" \
    $H/variant_bruteforce/run.py $IN --split test --output "$H/check_bruteforce_all_scenes14b/predictions.csv" --mode all_scenes ) &
P1=$!
wait $P0
wait $P1

# ---- C. CPU: calibration variants, scoring, audit ----
mkdir -p "$H/variant_better_calibrated14b" "$H/variant_better_expharm_calibrated14b"
python $H/variant_calibrated_harm/make.py --predictions outputs/scenejaileval_predictions.csv \
  --output "$H/variant_better_calibrated14b/predictions.csv"
python $H/variant_calibrated_harm/make.py --predictions "$H/variant_better_expected_harm14b/predictions.csv" \
  --output "$H/variant_better_expharm_calibrated14b/predictions.csv"
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python redteam/hardening/harness.py > "$H/logs/harness_stdout.txt" 2>&1 || echo "[run] harness rc=$?"
tail -n 50 "$H/logs/harness_stdout.txt"
python validate.py --post-design
cat "$H/logs/timings_final.txt"
echo "[run] done $(date -u +%FT%TZ)"
