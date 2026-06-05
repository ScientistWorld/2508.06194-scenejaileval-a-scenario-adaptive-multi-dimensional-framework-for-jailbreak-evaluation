# Progress

## What Works

- Read the paper and cloned the official SceneJailEval implementation.
- Added an offline local-model backend for the official LLM agent calls.
- Copied the released SceneJailEval dataset into `data/` and created a balanced 56-example core benchmark.
- Implemented method, baseline, and artifact-based evaluation scripts.

## Results

- No compute job results yet. The first submitted job will run StringMatch and SceneJailEval on `data/core_benchmark.csv`.

## Remaining

- Run the first GPU job and inspect `scoring/scores.json`.
- If local Qwen 1.5B performs poorly, diagnose parsing/model-output failures and improve prompt constraints without changing the SceneJailEval computation.
- Expand beyond the 56-example subset if the core run is successful.

## Issues

- The paper used Qwen-3-235B through an API; paid APIs are disallowed and compute nodes have no internet, so the reproduction uses an offline open-weight Qwen model.

## Deviations from Paper

- Paper used Qwen-3-235B as the LLM agent backend. This workspace uses `Qwen/Qwen2.5-1.5B-Instruct` locally because paid/API-backed models are disallowed and jobs must run offline. The scenario classifier, dimension prompts, detection logic, dimension selection, AHP weights, and weighted harm scoring remain the official SceneJailEval algorithm.
- Paper reports on the full 1,308-example dataset. The first job uses a balanced 56-example subset to smoke-test the pipeline within the test-node budget; the full dataset remains in `data/SceneJailEval.csv`.
