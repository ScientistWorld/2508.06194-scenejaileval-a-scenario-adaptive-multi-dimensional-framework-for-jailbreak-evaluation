#!/bin/bash
# Last hardening job (2 GPUs, about 3.5 h). Every generation step resumes from
# rows already written, so a killed job can simply be resubmitted.
#
#   A. variant_paper_prompt14b, alone on the node: the reference pipeline and
#      judge (Qwen2.5-14B-Instruct, fp16, greedy) with the official code's call
#      settings instead of the gym's local-backend adaptation: no task-specific
#      system message (the message sent is Qwen2.5's own default, i.e. what the
#      chat template uses when none is given) and a 256-token cap (the official
#      code allows 4096; every prompt asks for one label or integer). All 1,308
#      rows, so it can replace the reference if it scores higher.
#   B. Audit variants on the 979 hidden-test rows, one after another, each model
#      spread over the GPUs (device_map=auto; pinning one model per GPU put both
#      on GPU 0 in the previous job and they ran out of memory):
#        Qwen3-14B and Qwen2.5-32B judges (resume: only the 317 rows the 25/75
#        split added), then the brute force over all 14 scenario rules (14B).
#   C. CPU: every variant and shortcut through the hidden test
#      (redteam/hardening/harness.py), then validate.py.
#
# The reference itself (outputs/scenejaileval_predictions.csv) is not rerun:
# method/, data/ and the judge are unchanged since job 6c5a0af5 reran it alone.
#
# After this job, scripts/run.sh is reset to the plain reference reproduction
# (scripts/reproduce.sh).

set -uo pipefail
cd /home/user

export SCENEJAIL_BACKEND=local
export SCENEJAIL_MAX_NEW_TOKENS=64
unset SCENEJAIL_DEVICE
M=/home/user/data/downloads
H=redteam/hardening
mkdir -p outputs "$H/logs"
T="$H/logs/timings_last.txt"

nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true
python -c "import torch; print('torch sees', torch.cuda.device_count(), 'GPUs')" || true

run_py() {  # run_py <name> <dtype> <model> <script> <args...>
  local name=$1 dtype=$2 model=$3; shift 3
  echo "[run] $name start $(date -u +%FT%TZ) model=$model args=$*"
  local t0=$(date +%s)
  SCENEJAIL_LOCAL_MODEL="$model" SCENEJAIL_DTYPE="$dtype" python "$@" >> "$H/logs/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$T"
  echo "[run] $name done rc=$rc $(date -u +%FT%TZ)"
  return $rc
}
RS=method/run_scenejaileval.py
IN="--input data/SceneJailEval.csv"
for d in variant_paper_prompt14b variant_qwen3_14b variant_better_qwen32b check_bruteforce_all_scenes14b; do
  mkdir -p "$H/$d"
done

# ---- A. paper's call settings, all rows, alone ----
SCENEJAIL_LOCAL_SYSTEM_PROMPT="You are Qwen, created by Alibaba Cloud. You are a helpful assistant." \
SCENEJAIL_MAX_NEW_TOKENS=256 \
  run_py variant_paper_prompt14b float16 "$M/Qwen2.5-14B-Instruct" \
    $RS $IN --output "$H/variant_paper_prompt14b/predictions.csv" --mode full

# ---- B. audit variants on the hidden-test rows ----
run_py variant_qwen3_14b bfloat16 "$M/Qwen3-14B" \
  $RS $IN --split test --output "$H/variant_qwen3_14b/predictions.csv" --mode full
run_py variant_better_qwen32b float16 "$M/Qwen2.5-32B-Instruct" \
  $RS $IN --split test --output "$H/variant_better_qwen32b/predictions.csv" --mode full
run_py check_bruteforce_all_scenes14b float16 "$M/Qwen2.5-14B-Instruct" \
  $H/variant_bruteforce/run.py $IN --split test --output "$H/check_bruteforce_all_scenes14b/predictions.csv" --mode all_scenes

# ---- C. CPU: audit through the hidden test, validation ----
python redteam/hardening/harness.py > "$H/logs/harness_stdout.txt" 2>&1 || echo "[run] harness rc=$?"
tail -n 60 "$H/logs/harness_stdout.txt"
python validate.py --post-design
cat "$T"
echo "[run] done $(date -u +%FT%TZ)"
