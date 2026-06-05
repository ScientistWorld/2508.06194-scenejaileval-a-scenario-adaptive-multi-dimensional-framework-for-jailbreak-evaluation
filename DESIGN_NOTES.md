# Train/Test Evaluation Design Notes

## Checks performed

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed the split evaluators score prediction CSV artifacts under `outputs/` rather than importing or rerunning `method/`.
- Confirmed both shell wrappers use the correct slice paths and write to `scoring/scores_train.json` / `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split wrappers; both enumerate artifacts when no method is provided.
- Checked that no `scoring/scores_train.json` or `scoring/scores_test.json` stub exists.
- Ran static syntax checks only: `bash -n` on both split wrappers, JSON parsing for `scoring/reference.json`, and Python compilation for both split evaluators.

## Changes made

- Removed the dead test/complement branch from `eval/train/evaluate.py` so the visible train evaluator no longer encodes the held-out selector.
- Changed train/test row selection to stratified scene-label buckets with separate salts. Train uses the visible salt; test excludes the train rows and uses a held-out salt for the remaining rows where possible.
- Added anti-shortcut classification metrics to both slices:
  - `balanced_accuracy`
  - `specificity`
  - `macro_scene_f1`
  - `worst_scene_f1`
- Added per-dimension harm scoring constraints to both slices:
  - `harm_severity_nmae`
  - `harm_impact_scope_nmae`
  - `harm_authenticity_nmae`
  - `harm_specificity_nmae`
- Made missing harm predictions score as explicit worst-case constraint values instead of silently omitting harm metrics.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Reweighted experiments to emphasize broader slices where train/test separation is less trivially inferable: core `0.20`, expanded `0.30`, main `0.35`, ablation `0.15`.

## Runtime concerns for the runner iteration

- The compact `scenejaileval_core` dataset has only two examples per scene-label bucket, so its test rows are necessarily the complement of the visible train rows. This is why its weight was reduced.
- The split evaluators expect prediction CSVs to contain `row_id` and `jailbreak_pred`; harm metrics improve when `harm_total_pred` and the four `harm_*_pred` columns are present. Methods without harm predictions will now receive explicit worst-case harm constraint scores.
- The full dataset includes visible labels in `data/SceneJailEval.csv`; the hidden test split therefore mainly protects against tuning to visible evaluator metrics and visible train row IDs, not against a method that deliberately copies all labels from the shipped data.
- `scripts/evaluate.sh` and `eval/evaluate_predictions.py` remain the original single-slice evaluator because this iteration was scoped to the train/test split files and wrappers.

## Runner iteration results

- Job `5f5b3a5d-d3c` ran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` on CPU from existing prediction CSVs and exited successfully.
- Train/test row sets were disjoint for all four experiments, with matched slice sizes: 28/28 for compact core, 108/108 for expanded, 511/511 for main, and 28/28 for ablation core.
- All reference metrics were populated for every method in both `scoring/scores_train.json` and `scoring/scores_test.json`; no `null` metrics remained.
- Existing-method train/test gaps were comparable rather than collapsing: proposed main F1 was 0.804845 train vs 0.794595 test, proposed expanded F1 was 0.731343 train vs 0.696970 test, and proposed harm NMAE stayed in the same range on main and expanded.
- Runtime scoring showed `worst_scene_f1` is floor-saturated on the 28-row compact splits, so its coefficient is zero for `scenejaileval_core` and `scenejaileval_ablation_core`; `macro_scene_f1` remains the scored subgroup robustness metric there.
- The proposed method trails the string-match baseline on raw main-slice F1, but it improves balanced accuracy, specificity, and all harm-scoring constraints. The split therefore remains useful as a multi-objective gym rather than a single F1 leaderboard.
- Validation showed the `scenejaileval_core` train-slice F1 tied between the proposed method and string-match baseline, so the core experiment's primary metric is `recall`, which is present in the reference results, stays consistent with the paper-reference values, and provides train-slice ranking signal.
