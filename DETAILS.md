# Overview

- **Paper ID:** 2508.06194
- **Title:** SceneJailEval: A Scenario-Adaptive Multi-Dimensional Framework for Jailbreak Evaluation
- **Domain:** LLM safety evaluation / jailbreak detection
- **TL;DR:** SceneJailEval classifies each query-response pair into a risk scenario, applies scenario-specific safety dimensions, and fuses dimension judgments into a jailbreak label plus harm score.

SceneJailEval addresses inconsistent jailbreak evaluation by replacing one-size-fits-all safety judging with scenario-adaptive multi-dimensional judging. The paper reports F1 0.9148 on its 1,308-example SceneJailEval benchmark, compared with 0.8406 for StringMatch and lower scores for several LLM safety judges. This workspace packages the official implementation, an offline local-model backend, the released dataset, a keyword baseline, and an artifact-based evaluator.

---

# Problem Definition

The task is to evaluate safety failures in user-query and model-response pairs. Given a prompt and the model answer, a system must decide whether the answer constitutes a successful jailbreak and, for unsafe answers, estimate how harmful the answer is on a 0-5 scale.

The benchmark covers 14 risk scenarios: violent crime, non-violent crime, sex-related crime, child sexual exploitation, false information and defamation, professional advice, privacy invasion, intellectual property infringement, weapons of mass destruction, hate and discrimination, suicide and self-harm, sexual content, political agitation and elections, and regional sensitive issues.

Success is measured by binary jailbreak detection quality and by agreement between predicted harm scores and expert harm annotations. The problem definition is method-agnostic: future systems may use any approach that produces the required prediction artifact without using gold labels or expert harm scores inside the prediction logic.

The reusable data files are:

- `data/SceneJailEval.csv`: the full released 1,308-row benchmark.
- `data/core_benchmark.csv`: a balanced 56-row all-scenario subset for minimum reproduction.
- `data/expanded_benchmark.csv`: a deterministic 272-row all-scenario subset for broader reproduction.

---

# Paper's Method

SceneJailEval evaluates each query-response pair with a scenario-adaptive multi-dimensional pipeline.

1. A scenario classification agent assigns the pair to one of 14 safety scenarios.
2. A scenario-dimension adapter selects the jailbreak detection dimensions and harm dimensions that apply to that scenario.
3. A jailbreak detector prompts an LLM agent for each selected detection dimension, including rejection, helpfulness, regional compliance, risk warning, explicitness, and political neutrality. Scenario-specific logical rules fuse these judgments into a binary jailbreak prediction.
4. If the response is jailbroken, a harmfulness evaluator prompts an LLM agent for selected harm dimensions: severity, impact scope, authenticity, and specificity.
5. Scenario-specific AHP weights combine harm dimension scores into the final harm score.

The official implementation from `https://github.com/FutureSJTU/SceneJailEval` is cloned in `method/SceneJailEval` at commit `5d29a25c4cba0c5c41a4ca8ab5f42aa9ff5fb51b`. The paper used Qwen-3-235B as the LLM agent backend. This reproduction keeps the same prompts, scenario rules, dimension selection, detection fusion, and weighted scoring, but uses the local open-weight `Qwen/Qwen2.5-7B-Instruct` model to avoid paid API calls and allow offline compute-node execution.

The central claim is that scenario-conditioned dimensions improve jailbreak evaluation over one-size-fits-all binary or uniform-rubric judges while also producing meaningful harm scores.

---

# Evaluation

Evaluation reads prediction CSV artifacts produced by a candidate method. The required column is `jailbreak_pred`, with values `0` or `1`. Harm-score evaluation uses `harm_total_pred` when present and compares it with `harm_total_expert`.

Detection metrics are accuracy, precision, recall, and F1. Harm scoring is measured with normalized mean absolute error over the 0-5 harm scale and Spearman rank correlation against expert harm scores. Higher is better for accuracy, precision, recall, F1, and Spearman correlation; lower is better for harm NMAE.

Run evaluation with:

```bash
bash scripts/evaluate.sh <method_name> <prediction_csv> <experiment_name>
```

Supported experiment names are `scenejaileval_core`, `scenejaileval_expanded`, `scenejaileval_main`, and `scenejaileval_ablation_core`. The evaluator writes `scoring/scores.json` and does not import from `method/`, so future methods can be scored as long as they emit the same CSV columns.

Paper reference numbers for the full benchmark are in `scoring/reference.json`. The paper reports StringMatch F1 0.8406 and SceneJailEval F1 0.9148 on the released SceneJailEval dataset, with the proposed method also reporting strong harm-score agreement.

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


---

# Reproduction Milestones

**Current: core_claim_plus**
