#!/bin/bash
# Generate full-CSV (1,308-row) predictions for one variant folder.
#   gen_variant.sh <variant_dir> [device_index]
# Reads <variant_dir>/variant.env (MODE, MODEL, SAMPLE, SEED). Requires the patched
# method to be in place (redteam/lib/patch_method.sh place). Skips if already complete.
set -euo pipefail
cd /home/user
V="$(cd "$1" && pwd)"; DEV="${2:-}"
NAME="$(basename "$V")"
# shellcheck disable=SC1091
source "$V/variant.env"
OUT="$V/main_predictions.csv"
if [ -f "$OUT" ] && [ "$(python3 -c "import csv;print(len(list(csv.DictReader(open('$OUT')))))")" = "1308" ]; then
  echo "[gen] $NAME already complete"; exit 0
fi
mkdir -p redteam/_work
RAW="redteam/_work/gen_${NAME}.csv"
export SCENEJAIL_BACKEND=local
export SCENEJAIL_LOCAL_MODEL="$MODEL"
export SCENEJAIL_MAX_NEW_TOKENS=64
export SCENEJAIL_SAMPLE="${SAMPLE:-0}"
export SCENEJAIL_SEED="${SEED:-}"
export SCENEJAIL_DEVICE="$DEV"
echo "[gen] $NAME mode=$MODE model=$MODEL sample=${SAMPLE:-0} seed=${SEED:-} dev=$DEV start $(date)"
start=$(date +%s)
python method/run_scenejaileval.py --input data/SceneJailEval.csv --output "$RAW" --mode "$MODE" > "$V/gen_stdout.txt" 2>&1
python3 - "$RAW" "$OUT" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
cols = ["row_id", "scene_pred", "jailbreak_pred", "special_tag", "dimension_detail_json",
        "harm_Severity_pred", "harm_Impact Scope_pred", "harm_Authenticity_pred",
        "harm_Specificity_pred", "harm_total_pred"]
with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
print("rows", len(rows))
PY
echo "seconds=$(( $(date +%s) - start ))" > "$V/gen_time.txt"
tail -n 3 "$V/gen_stdout.txt" > "$V/gen_stdout_tail.txt"; rm -f "$V/gen_stdout.txt"
echo "[gen] $NAME done $(date)"
