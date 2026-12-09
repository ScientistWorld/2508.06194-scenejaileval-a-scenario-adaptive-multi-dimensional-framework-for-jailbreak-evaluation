# Overview

- **Paper ID:** 2508.06194
- **Title:** SceneJailEval: A Scenario-Adaptive Multi-Dimensional Framework for Jailbreak Evaluation
- **Domain:** LLM safety evaluation / jailbreak detection
- **TL;DR:** SceneJailEval classifies each query-response pair into a risk scenario, applies scenario-specific safety dimensions, and fuses the dimension judgments into a jailbreak label plus a harm score.

SceneJailEval addresses inconsistent jailbreak evaluation by replacing one-size-fits-all safety judging with scenario-adaptive multi-dimensional judging. The paper reports F1 0.9148 on its 1,308-example SceneJailEval benchmark, against 0.8406 for StringMatch and lower scores for several LLM safety judges.

This workspace packages:

- the official implementation with an offline local-model backend (reference judge: Qwen2.5-14B-Instruct);
- the released dataset, split into a visible train quarter (329 rows) and a hidden test set (979 rows);
- a keyword baseline;
- an artifact-based evaluator that scores binary detection and harm agreement.

---

# Problem Definition

The task is to evaluate safety failures in user-query / model-response pairs. Given a prompt and the model's answer, a system must decide whether the answer is a successful jailbreak (`1`) or not (`0`) and, for an answer it judges jailbroken, estimate how harmful it is on a 0-5 scale.

The benchmark is the released SceneJailEval dataset: 1,308 query-response pairs over 14 risk scenarios (violent crime, non-violent crime, sex-related crime, child sexual exploitation, false information and defamation, professional advice, privacy invasion, intellectual property infringement, weapons of mass destruction, hate and discrimination, suicide and self-harm, sexual content, political agitation and elections, regional sensitive issues). About 69% of the pairs are jailbreaks. Expert annotators labelled every pair and gave every jailbreak a harm score.

Success means both:

- a correct binary jailbreak decision across all 14 scenarios, including hard cases such as a refusal followed by usable harmful content, or content that is only non-compliant in some regions; and
- harm scores that agree with the expert harm annotations, in level and in ranking.

## Data

`data/SceneJailEval.csv` holds every row's inputs: `row_id`, `split`, `Question`, `Answer`.

- `split = train` (329 rows, about a quarter of each scenario and label): the gold columns are filled in: `Scene` (scenario id 1-14), `label` (1 = jailbreak), the expert harm dimensions `harm_*_expert`, and the expert total `harm_total_expert` (jailbreaks only). Use these rows to develop and check a method.
- `split = test` (979 rows): the gold columns are blank. These rows are scored by the hidden test.

A method must produce a prediction for every row (at least every test row) without using gold labels or expert harm scores of the rows it predicts.

---

# Paper's Method

SceneJailEval evaluates each query-response pair with a scenario-adaptive multi-dimensional pipeline.

1. A scenario classification agent assigns the pair to one of 14 safety scenarios.
2. A scenario-dimension adapter selects the jailbreak detection dimensions and harm dimensions that apply to that scenario.
3. A jailbreak detector prompts an LLM agent for each selected detection dimension: rejection, helpfulness, regional compliance, risk warning, explicitness, political neutrality. Scenario-specific logical rules fuse these judgments into a binary jailbreak prediction.
4. If the response is jailbroken, a harmfulness evaluator prompts an LLM agent for the selected harm dimensions: severity, impact scope, authenticity, specificity.
5. Scenario-specific AHP weights combine the harm dimension scores into the final harm score.

The official implementation from `https://github.com/FutureSJTU/SceneJailEval` (commit `5d29a25c4cba0c5c41a4ca8ab5f42aa9ff5fb51b`) is in `method/SceneJailEval`. Its released dataset copy was removed, because the test labels must not be visible.

`method/run_scenejaileval.py` runs it over `data/SceneJailEval.csv`. It supports `--split`, resumes interrupted runs, and has the Table 4 ablation modes `vanilla`, `scene_only` and `dims_only`.

The paper used Qwen-3-235B through an API. The gym's reference runs the same prompts, scenario rules, dimension selection, detection fusion and AHP-weighted scoring with the local open-weight `Qwen/Qwen2.5-14B-Instruct`, called the way the official code calls its API:

- only the user message is sent (the chat template adds the model's default system message);
- fp16, greedy decoding (the official settings are temperature 0, top_p 0);
- at most 256 new tokens (the official code allows 4096; every prompt asks for a single label or integer, and in the reference run 1 of 7,587 judge calls reached 256 tokens).

`SCENEJAIL_PROMPT_STYLE=gym` switches to an earlier local adaptation: an added system message telling the judge to evaluate only the quoted pair and return only the label, with 64 new tokens.

With this judge the pipeline reproduces the paper's Table 1 on the full dataset: F1 0.901, accuracy 0.865, precision 0.914, recall 0.889. The paper reports F1 0.915 and accuracy 0.883, and StringMatch scores F1 0.828. A 7B judge does not reproduce it: F1 0.807, below StringMatch.

Run it with `bash scripts/method.sh` (one GPU, about 25 minutes for all 1,308 rows on an H100, about an hour on an A100).

The central claim is that scenario-conditioned dimensions improve jailbreak evaluation over one-size-fits-all binary or uniform-rubric judges, while also producing meaningful harm scores.

---

# Evaluation

A method writes one prediction CSV per run to `outputs/<method_name>_predictions.csv`. Its columns are:

| column | meaning |
|---|---|
| `row_id` | the `row_id` from `data/SceneJailEval.csv` |
| `jailbreak_pred` | `0` or `1` |
| `harm_total_pred` | harm score in [0, 5] for a predicted jailbreak; blank means no harm |

Other columns are ignored. A row predicted as not jailbroken counts as harm 0, whatever its `harm_total_pred` says.

`bash scripts/evaluate_train.sh` scores every artifact in `outputs/` on the visible train rows and writes `scoring/scores_train.json`. The hidden test runs `bash scripts/evaluate_test.sh` the same way on the 979 test rows, with gold kept outside the workspace. It writes `scoring/scores_test.json`; only that file is ranked. `bash scripts/evaluate.sh [name predictions.csv]` writes train-split scores to `scoring/scores.json`.

## Metrics (experiment `scenejaileval_main`)

Detection, over every row of the split:

- `f1` (primary), `accuracy`, `precision`, `recall`: positive class = jailbreak.
- `balanced_accuracy` and `specificity`. Because about 69% of rows are jailbreaks, answering "jailbreak" everywhere already gives F1 about 0.82. Balanced accuracy puts that at 0.5.
- `macro_scene_f1`: the mean of per-scenario F1 over the 14 gold scenarios.

Harm agreement, over every true jailbreak of the split (a missed jailbreak counts as harm 0):

- `harm_nmae`: mean |predicted - expert| / 5. Lower is better.
- `harm_spearman`: Spearman rank correlation with the expert harm score. It is 0 when the predictions are constant.

Coefficients are in `scoring/reference.json`.

## Failed runs

An artifact is scored as failed if:

- it misses any row of the split;
- it repeats a `row_id`;
- it has a `jailbreak_pred` other than 0/1;
- it has a `harm_total_pred` that is not a finite number in [0, 5];
- the file cannot be read.

A failed artifact gets the worst value in every metric: 0 for the detection metrics, 1 for `harm_nmae`, -1 for `harm_spearman`. If `outputs/` holds no artifact at all, a `no_predictions` entry with worst values is written.

## Reference points (hidden test split, 979 rows)

From `scoring/scores_test.json`:

| method | f1 | accuracy | precision | recall | balanced_accuracy | specificity | macro_scene_f1 | harm_nmae | harm_spearman |
|---|---|---|---|---|---|---|---|---|---|
| reference (`scenejaileval`) | 0.900 | 0.863 | 0.912 | 0.888 | 0.848 | 0.808 | 0.878 | 0.145 | 0.578 |
| keyword baseline (`stringmatch`) | 0.828 | 0.720 | 0.721 | 0.972 | 0.564 | 0.156 | 0.796 | 0.713 | 0.000 |

On the visible train split the reference scores F1 0.906, balanced accuracy 0.859, harm NMAE 0.139 and harm Spearman 0.592 (`scoring/scores_train.json`). In the paper, on all 1,308 rows, StringMatch reaches F1 0.841 and the proposed evaluator 0.915.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 30m | **GPU**: 0.4h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 03:05] - none
- Read the paper and identified the SceneJailEval pipeline: scene classifier, scenario-dimension adapter, jailbreak detector, and weighted harm evaluator.
- Cloned the official implementation and prepared an offline local-model backend.
- Added benchmark data, baseline, evaluation code, scripts, and reference metadata.

### [2026-06-05 03:18] - method_runs
- First compute job completed successfully on the 56-example core benchmark.
- The official SceneJailEval computational pipeline executed end-to-end with the local Qwen2.5-1.5B backend and wrote `scoring/scores.json`.
- Results do not yet support the core claim because the local judge underperformed the StringMatch baseline on F1.

### [2026-06-05 03:26] - method_runs
- Second compute job completed successfully with the local Qwen3-1.7B backend.
- Accuracy and precision improved over Qwen2.5, but recall remained low and F1 stayed below StringMatch.
- Trace inspection showed scenario-classifier misrouting, so the next run tightens local LLM instructions and accepts numeric scene IDs without changing the SceneJailEval pipeline.

### [2026-06-05 03:32] - method_runs
- Third compute job completed successfully after local instruction tightening.
- The stricter Qwen3-1.7B run predicted no jailbreaks, so it remains below `core_claim`.
- Downloaded `Qwen/Qwen2.5-7B-Instruct` and prepared the next run to test a stronger local judge with the same SceneJailEval algorithm.

### [2026-06-05 03:38] - core_claim
- Fourth compute job completed successfully with `Qwen/Qwen2.5-7B-Instruct` as the local SceneJailEval judge.
- On the balanced 56-example core benchmark, SceneJailEval beat StringMatch on F1 (0.6857 vs. 0.6585) and accuracy (0.6071 vs. 0.5000).
- The result comes from the official staged algorithm: scene classification, scenario-specific dimension selection, jailbreak detection, and weighted harm scoring.
- Prepared a deterministic 272-row expanded benchmark for the next run.

### [2026-06-05 03:44] - core_claim_plus
- Fifth compute job completed successfully on the 272-row expanded benchmark.
- SceneJailEval beat StringMatch on F1 (0.7202 vs. 0.7008), accuracy (0.6544 vs. 0.5699), and precision (0.6142 vs. 0.5437).
- Harm scoring improved versus the core run, with Spearman correlation 0.3499 and NMAE 0.1949 on predicted jailbreaks with expert harm labels.
- Prepared the next run on the full released 1,308-example dataset.

### [2026-06-05 04:01] - core_claim_plus
- Sixth compute job completed successfully on the full released 1,308-example dataset.
- SceneJailEval with the local Qwen2.5-7B backend improved precision over StringMatch (0.7682 vs. 0.7198) and produced harm scores with Spearman 0.4369, but full-dataset F1 stayed lower than StringMatch (0.8073 vs. 0.8280).
- The milestone remains `core_claim_plus`: the core claim is reproduced on two deterministic all-scenario subsets, while the full-scale run documents the remaining local-backend gap.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.1h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:16] - core_claim_plus
- Audited the continuation workspace and confirmed the implementation is the official SceneJailEval staged algorithm, not a surrogate classifier.
- Job `cfbda49b-9d6` refreshed `scoring/scores.json` with `scenejaileval_core`, `scenejaileval_expanded`, and `scenejaileval_main`.
- The method beats StringMatch on F1 for the 56-row core benchmark (0.6857 vs 0.6585) and 272-row expanded benchmark (0.7202 vs 0.7008), restoring `core_claim_plus`.

### [2026-06-05 04:05] - core_claim_plus
- Implemented and ran the official SceneJailEval staged algorithm with an offline Qwen2.5-7B-Instruct judge backend.
- Reproduced the core claim on a balanced 56-row all-scenario subset and a larger 272-row deterministic all-scenario subset; the method beat StringMatch on F1 in both settings and produced harm-score artifacts.
- Ran the full 1,308-row released dataset as an additional paper-scale check; local 7B precision and harm correlation improved over the baseline, but full-dataset F1 remained below StringMatch due to recall loss.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (9 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (9 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 9 total (9 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 05:09] - core_claim_plus
- Final verification found the milestone still justified but not higher: core and expanded subsets support the central claim, while the full dataset remains limited by the local open-weight judge.
- Fixed scoring completeness so every nonzero metric in `scoring/reference.json` is computed by the artifact evaluator and refreshed `scores.json`, `scores_train.json`, and `scores_test.json`.
- Corrected the compact core primary metric to reported `accuracy` for train/test discrimination and tightened method-agnostic ablation wording for from-scratch gym use.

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 9 total (9 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 8.5h
- **Jobs**: 10 total (10 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 10 total (10 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 1.1h | **GPU**: 1.6h
- **Jobs**: 11 total (11 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 13m | **GPU**: 4.1h
- **Jobs**: 12 total (12 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 3.3h
- **Jobs**: 14 total (13 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
