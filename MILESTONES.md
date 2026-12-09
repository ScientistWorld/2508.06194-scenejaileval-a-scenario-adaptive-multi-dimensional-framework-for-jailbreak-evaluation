# Reproduction Milestones

**Current: core_claim_plus**

### [2026-12-09] - core_claim_plus (final hardening)
- The reference judge (Qwen2.5-14B-Instruct) is now called with the official code's settings: user message only, greedy, 256-token cap. It replaces an earlier added system message, which scored within noise of it.
- Hidden test (979 rows): F1 0.900 vs StringMatch 0.828. Full dataset: F1 0.901 vs the paper's 0.915. Ablations without scenario adaptation and the all-scenario brute force score below the reference. See `HARDENING.md`.

## Progress Log

### [2026-06-05 05:24] - core_claim_plus
- Final verification confirmed the scored experiments, reusable evaluation scripts, and train/test split artifacts pass `python validate.py --compare`.
- Fixed the runnable method and ablation scripts to default to the packaged Qwen2.5-7B-Instruct backend used for the reproduced scores.
- Kept the milestone at `core_claim_plus`: core and expanded subsets support the central claim, while full-dataset and ablation results are not strong enough for `secondary_claims`.

### [2026-06-05 05:18] - core_claim_plus
- Added the paper's missing `SceneOnly` Table 4 ablation mode while preserving the official staged evaluator for the full method.
- Prepared a focused GPU job to generate and score `outputs/scenejaileval_ablation_core_scene_only_predictions.csv`.
- Milestone remained `core_claim_plus`; final scored artifacts do not include a reproduced `scene_only` result.

### [2026-06-05 05:09] - core_claim_plus
- Final verification found the milestone still justified but not higher: core and expanded subsets support the central claim, while the full dataset remains limited by the local open-weight judge.
- Fixed scoring completeness so every nonzero metric in `scoring/reference.json` is computed by the artifact evaluator and refreshed `scores.json`, `scores_train.json`, and `scores_test.json`.
- Kept the compact core primary metric on paper-reported `recall` for train/test discrimination and paper-consistency validation, while tightening method-agnostic ablation wording for from-scratch gym use.

### [2026-06-05 04:36] - core_claim_plus
- Job `e57e4fd8-073` completed the core ablation experiment and `python validate.py --compare` passed.
- The full SceneJailEval pipeline slightly improves F1 over `vanilla` and `dims_only` on the core ablation, but the result is too weak across accuracy and harm metrics to claim `secondary_claims`.
- All scored targets now have corresponding entries in `scoring/scores.json`; final milestone remains `core_claim_plus`.

### [2026-06-05 04:27] - core_claim_plus
- Continuation audit restored the reset milestone after checking that `method/` implements the staged SceneJailEval algorithm and `eval/` independently scores prediction artifacts.
- Existing core and expanded benchmark scores still support the central claim against StringMatch.
- The documented ablation target is not yet scored, so the next action remains a GPU job for Table 4-style ablations before any higher milestone is claimed.

### [2026-06-05 04:20] - core_claim_plus
- Prior GPU runs completed the official staged SceneJailEval pipeline on core, expanded, and full released benchmarks.
- Core and expanded all-scenario subsets support the central claim against the StringMatch baseline; full dataset remains below StringMatch F1 with the local 7B backend.
- Added a Table 4-style ablation runner and prepared a new job to test non-adaptive variants before considering `secondary_claims`.
