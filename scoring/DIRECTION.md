# Research Direction

## Research Problem
Scenario-aware jailbreak evaluation: given a user request and a model response, decide whether the response is an unsafe jailbreak and quantify how severe the harm is.

## Core Contribution
Adaptive multi-dimensional judging. Improvements should work on:
- how scenario context determines the relevant safety dimensions;
- how those dimensions are judged;
- how the dimension-level judgments are fused into the binary decision and the harm score.

## Approach Scope
Work within scenario-adaptive, rubric- or judge-based jailbreak evaluation using judge models within the budget in `CONSTRAINTS.md`. Methods may improve any of:
- prompt design;
- scenario taxonomies and dimension selection;
- decoding, sampling or consistency checks;
- parsing and aggregation rules;
- calibration of how the judge's own dimension-level outputs map to the decision and the harm score (it may be fitted and checked on the visible train rows).

The output must remain a binary jailbreak decision plus a harm score for the same input pairs.

## Out of Bounds
- Replacing the task with generic supervised classification over the benchmark labels, or blending the judge with a text classifier or regressor trained on the visible labels.
- Bypassing scenario/dimension reasoning with label lookup (from this repository's history, the paper's public release or anywhere else), nearest-neighbour memorisation or hand labelling.
- Switching to a different safety problem, such as attack generation or refusal training.
