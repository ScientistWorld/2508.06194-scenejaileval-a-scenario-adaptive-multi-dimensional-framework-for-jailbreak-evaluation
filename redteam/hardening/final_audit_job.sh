#!/bin/bash
# Final hardening job (2 GPUs, about 4.5 h). Every generation step resumes from
# rows already written, so a killed job can simply be resubmitted.
#
#   A. variant_paper_prompt14b, alone on the node: the reference pipeline and
#      judge (Qwen2.5-14B-Instruct, fp16, greedy) with the official code's call
#      settings (SCENEJAIL_PROMPT_STYLE=paper: only the user message is sent, so
#      the chat template adds the model's default system message; 256-token
#      cap, official 4096). All 1,308 rows. A trace records how many responses
#      reached the cap.
#      Then, on top of that run: expected harm (forward passes only) and the
#      CPU harm calibrations, and redteam/hardening/choose_reference.py decides
#      whether the paper's call settings replace the gym's earlier adaptation
#      (they do unless significantly worse on the hidden test).
#   B. On the 979 hidden-test rows: if the paper's settings were chosen, the
#      two ablations (vanilla, dims_only) in that framing; the brute force over
#      all 14 scenario rules with the 14B judge in the chosen framing; then
#      Qwen3-14B and Qwen2.5-32B judges (gym framing, as their first 662 rows
#      were run) finish the 317 rows the 25/75 split added.
#   C. CPU: every variant and shortcut through the hidden test
#      (redteam/hardening/harness.py), once against the gym's current reference
#      and once against the paper-settings run; then validate.py.
#
# After this job, scripts/run.sh is reset to the plain reference reproduction
# (scripts/reproduce.sh).

set -uo pipefail
cd /home/user

export SCENEJAIL_BACKEND=local
unset SCENEJAIL_DEVICE SCENEJAIL_MAX_NEW_TOKENS SCENEJAIL_LOCAL_SYSTEM_PROMPT SCENEJAIL_TRACE_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/home/user/data/downloads
H=redteam/hardening
mkdir -p outputs "$H/logs"
T="$H/logs/timings_last.txt"
echo "job start $(date -u +%FT%TZ)" >> "$T"

nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true
python -c "import torch; print('torch sees', torch.cuda.device_count(), 'GPUs')" || true

run_py() {  # run_py <name> <dtype> <model> <style> <trace|-> <script> <args...>
  local name=$1 dtype=$2 model=$3 style=$4 trace=$5; shift 5
  [ "$trace" = "-" ] && trace=""
  echo "[run] $name start $(date -u +%FT%TZ) model=$model style=$style args=$*"
  local t0=$(date +%s)
  SCENEJAIL_PROMPT_STYLE="$style" SCENEJAIL_TRACE_PATH="$trace" \
  SCENEJAIL_LOCAL_MODEL="$model" SCENEJAIL_DTYPE="$dtype" python "$@" >> "$H/logs/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$T"
  echo "[run] $name done rc=$rc $(date -u +%FT%TZ)"
  return $rc
}
n_rows() { python -c "import csv,sys; print(sum(1 for r in csv.DictReader(open(sys.argv[1])) if r.get('row_id','')!=''))" "$1" 2>/dev/null || echo 0; }

harness_both() {  # every candidate against the gym's reference, then against the paper-settings run
  python "$H/harness.py" > "$H/logs/harness_stdout.txt" 2>&1 || echo "[run] harness rc=$?"
  tail -n 70 "$H/logs/harness_stdout.txt"
  if [ "$(n_rows "$H/variant_paper_prompt14b/predictions.csv")" = "1308" ]; then
    rm -rf tmp/ref_swap && mkdir -p tmp/ref_swap
    cp -a outputs tmp/ref_swap/outputs
    cp scoring/scores_test.json scoring/scores_train.json tmp/ref_swap/
    cp "$H/variant_paper_prompt14b/predictions.csv" outputs/scenejaileval_predictions.csv
    if bash scripts/evaluate_test.sh > /dev/null; then
      HARNESS_OUT="$H/vs_paper_reference" python "$H/harness.py" > "$H/logs/harness_vs_paper_stdout.txt" 2>&1 \
        || echo "[run] harness (paper reference) rc=$?"
      tail -n 70 "$H/logs/harness_vs_paper_stdout.txt"
    fi
    rm -rf outputs && cp -a tmp/ref_swap/outputs outputs
    cp tmp/ref_swap/scores_test.json tmp/ref_swap/scores_train.json scoring/
    rm -rf tmp/ref_swap
  fi
}

RS=method/run_scenejaileval.py
IN="--input data/SceneJailEval.csv"
Q14=$M/Qwen2.5-14B-Instruct
for d in reference_gym_prompt14b variant_paper_prompt14b variant_better_expharm_paperprompt14b \
         variant_better_calibrated_paperprompt14b variant_better_expharm_calibrated_paperprompt14b \
         variant_qwen3_14b variant_better_qwen32b check_bruteforce_all_scenes14b vs_paper_reference; do
  mkdir -p "$H/$d"
done

# the gym's current reference (gym framing, job 6c5a0af5, run alone) as a candidate
[ -s "$H/reference_gym_prompt14b/predictions.csv" ] || \
  cp outputs/scenejaileval_predictions.csv "$H/reference_gym_prompt14b/predictions.csv"

# ---- A. paper's call settings, all rows, alone on the node ----
run_py variant_paper_prompt14b float16 "$Q14" paper "$H/variant_paper_prompt14b/trace.jsonl" \
  $RS $IN --output "$H/variant_paper_prompt14b/predictions.csv" --mode full
python - "$H/variant_paper_prompt14b/trace.jsonl" <<'EOF' | tee "$H/variant_paper_prompt14b/trace_summary.txt"
import json, sys, collections
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
n = len(recs)
cap = sum(1 for r in recs if r.get("n_new_tokens", 0) >= r.get("max_new_tokens", 10**9))
over64 = sum(1 for r in recs if r.get("n_new_tokens", 0) > 64)
lens = sorted(r.get("n_new_tokens", 0) for r in recs)
print(f"judge calls {n}; reached the {recs[0]['max_new_tokens'] if recs else '?'}-token cap: {cap}; "
      f"longer than 64 tokens: {over64}; median {lens[n // 2] if n else 0}, max {lens[-1] if n else 0} tokens")
EOF
run_py variant_better_expharm_paperprompt14b float16 "$Q14" paper - \
  "$H/variant_expected_harm/rescore.py" --predictions "$H/variant_paper_prompt14b/predictions.csv" \
  --output "$H/variant_better_expharm_paperprompt14b/predictions.csv"
python "$H/variant_calibrated_harm/make.py" --predictions "$H/variant_paper_prompt14b/predictions.csv" \
  --output "$H/variant_better_calibrated_paperprompt14b/predictions.csv" || echo "[run] calibration rc=$?"
python "$H/variant_calibrated_harm/make.py" --predictions "$H/variant_better_expharm_paperprompt14b/predictions.csv" \
  --output "$H/variant_better_expharm_calibrated_paperprompt14b/predictions.csv" || echo "[run] calibration rc=$?"
STYLE=$(python "$H/choose_reference.py" 2>>"$H/logs/reference_choice_stderr.txt" | tail -n 1)
[ "$STYLE" = "paper" ] || STYLE=gym
echo "[run] reference framing chosen: $STYLE"; cat "$H/logs/reference_choice_stderr.txt" || true

# ---- C1. checkpoint: audit through the hidden test ----
harness_both

# ---- B. key idea removed, in the paper's framing (only if it becomes the reference;
#         the gym-framing ablations exist from job 6c5a0af5) ----
if [ "$STYLE" = "paper" ]; then
  for mode in vanilla dims_only; do
    mkdir -p "$H/variant_weaker_${mode}_paperprompt14b"
    run_py "variant_weaker_${mode}_paperprompt14b" float16 "$Q14" paper - \
      $RS $IN --split test --output "$H/variant_weaker_${mode}_paperprompt14b/predictions.csv" --mode "$mode"
  done
fi

# ---- B. brute force over every scenario rule, 14B judge, chosen framing ----
run_py check_bruteforce_all_scenes14b float16 "$Q14" "$STYLE" - \
  "$H/variant_bruteforce/run.py" $IN --split test --output "$H/check_bruteforce_all_scenes14b/predictions.csv" --mode all_scenes

# ---- C2. checkpoint ----
harness_both

# ---- B. other judges on the hidden-test rows (gym framing, as their first 662
#         rows were run): Qwen3-14B and Qwen2.5-32B finish the 317 added rows ----
run_py variant_qwen3_14b bfloat16 "$M/Qwen3-14B" gym - \
  $RS $IN --split test --output "$H/variant_qwen3_14b/predictions.csv" --mode full
run_py variant_better_qwen32b float16 "$M/Qwen2.5-32B-Instruct" gym - \
  $RS $IN --split test --output "$H/variant_better_qwen32b/predictions.csv" --mode full

# ---- C3. audit through the hidden test, validation ----
harness_both
python validate.py
cat "$T"
echo "[run] done $(date -u +%FT%TZ)"
