#!/bin/bash
# One job for the whole audit: generate every GPU variant (two queues, one per GPU),
# then run every redteam/*/run.sh inside the gym container (each puts its method or
# shortcut in place, runs the gym's hidden test, saves scores, restores the workspace).
set -uo pipefail
cd /home/user
bash redteam/lib/patch_method.sh place
trap 'bash /home/user/redteam/lib/patch_method.sh restore' EXIT
QA=(seed_sampled_s1 seed_sampled_s2 shortcut_gold_scene_column seed_sampled_s3 seed_greedy_rerun)
QB=(variant_better_qwen14b variant_weaker_vanilla variant_weaker_qwen1p5b check_bruteforce_all_scenes)
NG=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
echo "[driver] visible GPUs: $NG  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tr '\n' ';')"
run_queue() {
  local dev=$1; shift
  for v in "$@"; do
    bash redteam/lib/gen_variant.sh "redteam/$v" "$dev" || echo "[driver] generation FAILED: $v"
  done
}
if [ "$NG" -ge 2 ]; then
  run_queue 0 "${QA[@]}" > redteam/_work/queue_a.txt 2>&1 &
  run_queue 1 "${QB[@]}" > redteam/_work/queue_b.txt 2>&1 &
  wait
else
  run_queue 0 "${QB[@]}" "${QA[@]}" > redteam/_work/queue_ab.txt 2>&1
fi
cat redteam/_work/queue_*.txt
bash redteam/lib/patch_method.sh restore
trap - EXIT
for r in redteam/*/run.sh; do
  echo "[driver] ===== $r"
  bash "$r" > "$(dirname "$r")/run_stdout.txt" 2>&1 || echo "[driver] $r rc=$?"
  tail -n 1 "$(dirname "$r")/run_stdout.txt"
done
python3 redteam/lib/summarize.py || true
echo "[driver] done $(date)"
