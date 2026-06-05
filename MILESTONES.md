# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Not stopped; iterating on local LLM interface fidelity after a successful `method_runs` reproduction.
