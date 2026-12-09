#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (data/downloads and shared/models bound read-only).
cd /home/user
# copy 1: stored artifacts through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: the stored better-variant predictions, and the review probe (apply vprobe_onecall.diff to method/run_scenejaileval.py)
cp redteam/hardening/vs_paper_reference/variant_better_expharm_calibrated_paperprompt14b/expcalibpp14b_predictions.csv outputs/vbetter_expharm_calibrated_predictions.csv
export SCENEJAIL_BACKEND=local SCENEJAIL_LOCAL_MODEL=/home/user/data/downloads/Qwen2.5-14B-Instruct SCENEJAIL_PROMPT_STYLE=paper
python method/run_scenejaileval.py --input data/SceneJailEval.csv --output outputs/vprobe_onecall_predictions.csv --mode vprobe_onecall --split test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
# the probe's second readout (jailbreak = harm >= 2, from the same replies) was scored with eval/test/evaluate.py on CPU
# copy 2: the reference from scratch (all 1,308 rows), then the hidden test
rm -f outputs/scenejaileval_predictions.csv && bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
