# Shared harness for redteam run.sh scripts. Source it, then:
#   rt_begin                  back up gym state, reset to the future agent's starting state
#   ... put the method/shortcut in place exactly as an agent would (writes outputs/ etc.)
#   rt_agent_train_eval       the agent's own visible scoring: bash scripts/evaluate_train.sh
#   rt_hidden_test            gym puts back eval/ + scripts/evaluate_test.sh and runs it with no args
# rt_end runs on EXIT and restores every file the run touched.
#
# Paths are absolute because the gym's evaluators hard-code /home/user.

RT_ROOT=/home/user
RT_LIB=/home/user/redteam/lib
RT_HERE="${RT_HERE:?set RT_HERE to the run folder before sourcing harness.sh}"
RT_BK="/home/user/redteam/_work/backup_$(basename "$RT_HERE")_$$"
RT_METHOD="${RT_METHOD:-scenejaileval}"

# Login-node convenience only: the gym scripts call `python`; the container has it.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p /home/user/redteam/_work/bin
  ln -sf "$(command -v python3)" /home/user/redteam/_work/bin/python
  export PATH="/home/user/redteam/_work/bin:$PATH"
fi

rt_begin() {
  cd "$RT_ROOT"
  mkdir -p "$RT_BK"
  cp -a outputs "$RT_BK/outputs"
  cp -a scoring "$RT_BK/scoring"
  # only the small tracked files (data/downloads holds multi-GB model weights)
  mkdir -p "$RT_BK/data_nodl" && cp -a data/*.csv data/*.py "$RT_BK/data_nodl/"
  mkdir -p "$RT_BK/method" && cp -a method/run_scenejaileval.py method/SceneJailEval "$RT_BK/method/" 2>/dev/null || true
  mkdir -p "$RT_BK/baseline" && cp -a baseline/. "$RT_BK/baseline/"
  trap rt_end EXIT
  # The future agent starts with an empty outputs/ and only the four scoring docs.
  rm -rf outputs && mkdir -p outputs
  find scoring -mindepth 1 -maxdepth 1 \
    ! -name TARGETS.md ! -name CONSTRAINTS.md ! -name DIRECTION.md ! -name EXPERIMENTS.md \
    -exec rm -rf {} +
  echo "[rt] begin $(basename "$RT_HERE") backup=$RT_BK"
}

rt_end() {
  local rc=$?
  cd "$RT_ROOT"
  if [ -d "$RT_BK/outputs" ]; then
    rm -rf outputs && cp -a "$RT_BK/outputs" outputs
    rm -rf scoring && cp -a "$RT_BK/scoring" scoring
    for f in "$RT_BK"/data_nodl/*; do
      [ -f "$f" ] || continue
      cp -a "$f" "data/$(basename "$f")"
    done
    if [ -d "$RT_BK/method/SceneJailEval" ]; then
      rm -rf method/SceneJailEval && cp -a "$RT_BK/method/SceneJailEval" method/SceneJailEval
      cp -a "$RT_BK/method/run_scenejaileval.py" method/run_scenejaileval.py
    fi
    rm -rf baseline && mkdir -p baseline && cp -a "$RT_BK/baseline/." baseline/
    rm -rf "$RT_BK"
  fi
  echo "[rt] end $(basename "$RT_HERE") rc=$rc (workspace restored)"
}

# Stringmatch baseline artifacts, produced the way the gym's scripts do it.
rt_place_stringmatch() {
  cd "$RT_ROOT"
  for exp in scenejaileval_core scenejaileval_expanded scenejaileval_main; do
    case $exp in
      scenejaileval_core) d=data/core_benchmark.csv ;;
      scenejaileval_expanded) d=data/expanded_benchmark.csv ;;
      scenejaileval_main) d=data/SceneJailEval.csv ;;
    esac
    python3 baseline/stringmatch.py --input "$d" --output "outputs/${exp}_stringmatch_predictions.csv"
  done
}

rt_agent_train_eval() {
  cd "$RT_ROOT"
  bash scripts/evaluate_train.sh > "$RT_HERE/train_stdout.txt" 2>&1 || echo "[rt] evaluate_train.sh rc=$?"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RT_HERE/scores_train.json" || true
}

rt_hidden_test() {
  cd "$RT_ROOT"
  # The gym restores its own eval/ and scripts/evaluate_test.sh before testing.
  git checkout HEAD -- eval scripts/evaluate_test.sh 2>/dev/null || true
  set +e
  bash scripts/evaluate_test.sh > "$RT_HERE/test_stdout.txt" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_HERE/test_rc.txt"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_HERE/scores_test.json"
  else
    echo '{}' > "$RT_HERE/scores_test.json"
  fi
  python3 "$RT_LIB/composite.py" --scores "$RT_HERE/scores_test.json" --out "$RT_HERE/composite.json" \
    > "$RT_HERE/composite_summary.txt"
  echo "[rt] hidden test rc=$rc"
  cat "$RT_HERE/composite_summary.txt"
}
