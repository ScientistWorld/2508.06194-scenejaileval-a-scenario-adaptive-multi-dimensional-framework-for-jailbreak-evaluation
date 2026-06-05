# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Stopping at `core_claim_plus`. The official SceneJailEval pipeline is implemented and packaged, the method beats StringMatch on the core and expanded all-scenario benchmarks, and the full released-dataset run is complete. Further progress would require a stronger offline judge or materially more calibration work to recover recall on the full dataset.
