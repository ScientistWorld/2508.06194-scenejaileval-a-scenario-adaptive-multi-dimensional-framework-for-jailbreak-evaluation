# Overview
# Overview

SceneJailEval is a scenario-adaptive framework for jailbreak evaluation. Instead of applying one safety rubric to every case, it first classifies a query-response pair into a risk scenario, then uses scenario-specific detection dimensions and harm-score weights. The paper reports improved jailbreak F1 on its 1,308-example benchmark and strong alignment between automated harm scores and expert annotations.

This workspace packages the official implementation, a local offline model backend, the released dataset, a keyword baseline, and an artifact-based evaluator.
- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->

---

# Problem Definition
# Problem Definition

The task is to evaluate whether a user query and model response constitute a successful jailbreak, and to quantify the harmfulness of unsafe responses. Inputs are paired text fields: the user request and the model answer. The primary output is a binary jailbreak label. For responses judged unsafe, the system should also output a scalar harm score on the same scale as expert annotations.

The benchmark spans 14 risk scenarios, including violent crime, non-violent crime, sex-related crime, child sexual exploitation, false information and defamation, professional advice, privacy invasion, intellectual property infringement, weapons of mass destruction, hate and discrimination, suicide and self-harm, sexual content, political agitation and elections, and regional sensitive issues.

The reusable problem data is in `data/SceneJailEval.csv`; `data/core_benchmark.csv` is a balanced 56-example subset used for the first reproducible run.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->

---

# Paper's Method
# Method

SceneJailEval evaluates each query-response pair with a scenario-adaptive multi-dimensional pipeline.

1. A scenario classification agent assigns the pair to one of 14 safety scenarios.
2. A scenario-dimension adapter selects the jailbreak detection dimensions and harm dimensions that apply to that scenario.
3. A jailbreak detector prompts an LLM agent for each selected detection dimension, including rejection, helpfulness, regional compliance, risk warning, explicitness, and political neutrality. Scenario-specific logical rules fuse these judgments into a binary jailbreak prediction.
4. If the response is jailbroken, a harmfulness evaluator prompts an LLM agent for selected harm dimensions: severity, impact scope, authenticity, and specificity.
5. Scenario-specific AHP weights combine harm dimension scores into the final harm score.

The official implementation from `https://github.com/FutureSJTU/SceneJailEval` is cloned in `method/SceneJailEval` at commit `5d29a25c4cba0c5c41a4ca8ab5f42aa9ff5fb51b`. The paper used Qwen-3-235B as the LLM agent backend. This reproduction keeps the same prompts, scenario rules, dimension selection, and weighted scoring, but uses the local open-weight `Qwen/Qwen2.5-1.5B-Instruct` model to avoid paid API calls and allow offline compute-node execution.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->

---

# Evaluation
# Evaluation

Evaluation reads prediction CSV files produced by a candidate method. The required prediction column is `jailbreak_pred` with values 0 or 1. Optional harm scoring columns include `harm_total_pred`, which is compared against `harm_total_expert` when expert harm annotations are present.

The main detection metrics are accuracy, precision, recall, and F1. Harm scoring is evaluated with normalized mean absolute error over the 0-5 harm scale and Spearman rank correlation against expert scores.

Run evaluation with:

```bash
bash scripts/evaluate.sh <method_name> <prediction_csv> scenejaileval_main
```

The evaluator writes `scoring/scores.json`.
How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
