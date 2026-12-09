# Train/Test Evaluation Design Notes (current, after hardening)

See `HARDENING.md` for what changed and why, with before/after scores.

## Split
- The released 1,308-row dataset is split about 25/75, stratified by (scenario, label) with a salted hash: `eval/test/build_split.py`, salt `scenejaileval-split-v3`. Every row of the earlier 50/50 test split is still a test row.
- Train has 329 rows (227 jailbreaks, 102 safe); test has 979 rows (677 jailbreaks, 302 safe).
- `data/SceneJailEval.csv` holds the inputs of every row. Its gold columns are filled only for train rows.
- Gold is in `eval/train/gold_train.csv` and `eval/test/gold_test.csv`. The test gold exists nowhere else in the working tree. Earlier commits of this repository and the paper's public release still hold it (see `HARDENING.md`, shortcuts left open).

## Scoring
- One experiment, `scenejaileval_main`, scored from one artifact per method: `outputs/<method>_predictions.csv` with `row_id`, `jailbreak_pred`, `harm_total_pred`.
- Detection metrics are computed over every row of the split. Harm metrics are computed over every true jailbreak. A row predicted safe, or with blank harm, counts as harm 0.
- `eval/train/evaluate.py` and `eval/test/evaluate.py` are independent copies; neither imports the other or `method/`.
- Each evaluator writes a fresh scores file, enumerates `outputs/` itself and validates every artifact. A malformed artifact gets worst values in every metric, and so does an empty `outputs/` (as a `no_predictions` entry).
- Spearman is 0 for constant predictions.

## Reference
- The SceneJailEval pipeline with the Qwen2.5-14B-Instruct judge, called like the official code (user message only, greedy, fp16), produces `outputs/scenejaileval_predictions.csv`. It was run alone on the node in job `ee4b0b37-0c5`. StringMatch produces `outputs/stringmatch_predictions.csv`.
- The final audit (every variant and shortcut through the hidden test, against this reference) is `redteam/hardening/summary.md`.
- `scoring/scores_{train,test}.json` hold these two runs only. Variant and shortcut scores are in `redteam/hardening/summary.md` and `HARDENING.md`.
