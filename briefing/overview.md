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
