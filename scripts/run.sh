#!/bin/bash
# Hardening job (2 GPUs). Every generation step resumes from rows already
# written, so a killed job can simply be resubmitted.
#
#   A. Reference, alone on the node: StringMatch baseline (CPU) and the
#      SceneJailEval pipeline with the Qwen2.5-14B-Instruct judge on all
#      1,308 rows -> outputs/{stringmatch,scenejaileval}_predictions.csv.
#   B. Audit variants on the 662 hidden-test rows, one GPU each:
#      GPU1: same pipeline, Qwen2.5-32B-Instruct judge (better variant);
#      GPU0: vanilla ablation with the 14B judge (key idea removed), then
#            same pipeline with the Qwen3-14B judge (same-size variant).
#   C. CPU scoring: train/test scores from the reference runs alone, then
#      every variant and shortcut through the hidden test
#      (redteam/hardening/harness.py), then validate.py.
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

gen() {  # gen <name> <model_dir> <mode> <device> <split|all> <output> [dtype]
  local name=$1 model=$2 mode=$3 dev=$4 split=$5 out=$6 dtype=${7:-float16}
  local extra=()
  [ "$split" != "all" ] && extra=(--split "$split")
  echo "[run] $name start $(date -u +%FT%TZ) model=$model mode=$mode dev=${dev:-auto} split=$split"
  local t0=$(date +%s)
  SCENEJAIL_LOCAL_MODEL="$model" SCENEJAIL_DEVICE="$dev" SCENEJAIL_DTYPE="$dtype" \
    python method/run_scenejaileval.py --input data/SceneJailEval.csv --output "$out" \
      --mode "$mode" "${extra[@]}" >> "$H/logs/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$H/logs/timings.txt"
  echo "[run] $name done rc=$rc $(date -u +%FT%TZ)"
  return $rc
}

nrows() { python -c "import csv,sys;print(len(list(csv.DictReader(open(sys.argv[1])))))" "$1" 2>/dev/null || echo 0; }

# ---- A. reference (alone) ----
bash scripts/baseline.sh stringmatch
gen reference_qwen14b "$M/Qwen2.5-14B-Instruct" full 0 all outputs/scenejaileval_predictions.csv

# ---- B. audit variants (hidden-test rows only) ----
mkdir -p "$H/variant_better_qwen32b" "$H/variant_weaker_vanilla14b" "$H/variant_qwen3_14b"
gen variant_better_qwen32b "$M/Qwen2.5-32B-Instruct" full 1 test "$H/variant_better_qwen32b/predictions.csv" &
P32=$!
( gen variant_weaker_vanilla14b "$M/Qwen2.5-14B-Instruct" vanilla 0 test "$H/variant_weaker_vanilla14b/predictions.csv"
  gen variant_qwen3_14b "$M/Qwen3-14B" full 0 test "$H/variant_qwen3_14b/predictions.csv" bfloat16 ) &
P0=$!
wait $P0
wait $P32
if [ "$(nrows "$H/variant_better_qwen32b/predictions.csv")" -lt 662 ]; then
  echo "[run] 32B incomplete on one GPU; resuming across both GPUs"
  gen variant_better_qwen32b_retry "$M/Qwen2.5-32B-Instruct" full "" test "$H/variant_better_qwen32b/predictions.csv"
fi

# ---- C. scoring ----
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python redteam/hardening/harness.py > "$H/logs/harness_stdout.txt" 2>&1 || echo "[run] harness rc=$?"
tail -n 40 "$H/logs/harness_stdout.txt"
python validate.py --post-design
cat "$H/logs/timings.txt"
echo "[run] done $(date -u +%FT%TZ)"
