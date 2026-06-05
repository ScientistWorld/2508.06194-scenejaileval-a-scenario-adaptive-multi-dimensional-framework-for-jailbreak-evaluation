# Progress

## What Works

- Read the paper and cloned the official SceneJailEval implementation.
- Added an offline local-model backend for the official LLM agent calls.
- Copied the released SceneJailEval dataset into `data/` and created a balanced 56-example core benchmark.
- Implemented method, baseline, and artifact-based evaluation scripts.
- First GPU test job completed successfully and produced prediction and score artifacts.

## Results

- Job `d569fc69-4e9` on `data/core_benchmark.csv`:
  - StringMatch: accuracy 0.5000, precision 0.5000, recall 0.9643, F1 0.6585.
  - SceneJailEval with local Qwen2.5-1.5B: accuracy 0.5000, precision 0.5000, recall 0.2857, F1 0.3636, harm NMAE 0.3040, harm Spearman -0.0412.
- This reaches `method_runs` only. The local judge frequently classified examples as Professional Advice and over-used the Rejection dimension, causing false negatives.

## Remaining

- Run the next GPU job with Qwen3-1.7B, stricter system instruction, and raw LLM-call tracing.
- If Qwen3 still underperforms, inspect `outputs/scenejaileval_llm_trace.jsonl` and diagnose whether failures are scene classification, dimension parsing, or local-model capability.
- Expand beyond the 56-example subset if the core run is successful.

## Issues

- The paper used Qwen-3-235B through an API; paid APIs are disallowed and compute nodes have no internet, so the reproduction uses an offline open-weight Qwen model.

## Deviations from Paper

- Paper used Qwen-3-235B as the LLM agent backend. This workspace uses `Qwen/Qwen2.5-1.5B-Instruct` locally because paid/API-backed models are disallowed and jobs must run offline. The scenario classifier, dimension prompts, detection logic, dimension selection, AHP weights, and weighted harm scoring remain the official SceneJailEval algorithm.
- Paper reports on the full 1,308-example dataset. The first job uses a balanced 56-example subset to smoke-test the pipeline within the test-node budget; the full dataset remains in `data/SceneJailEval.csv`.
