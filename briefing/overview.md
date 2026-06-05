# Overview

- **Paper ID:** 2508.06194
- **Title:** SceneJailEval: A Scenario-Adaptive Multi-Dimensional Framework for Jailbreak Evaluation
- **Domain:** LLM safety evaluation / jailbreak detection
- **TL;DR:** SceneJailEval classifies each query-response pair into a risk scenario, applies scenario-specific safety dimensions, and fuses dimension judgments into a jailbreak label plus harm score.

SceneJailEval addresses inconsistent jailbreak evaluation by replacing one-size-fits-all safety judging with scenario-adaptive multi-dimensional judging. The paper reports F1 0.9148 on its 1,308-example SceneJailEval benchmark, compared with 0.8406 for StringMatch and lower scores for several LLM safety judges. This workspace packages the official implementation, an offline local-model backend, the released dataset, a keyword baseline, and an artifact-based evaluator.
