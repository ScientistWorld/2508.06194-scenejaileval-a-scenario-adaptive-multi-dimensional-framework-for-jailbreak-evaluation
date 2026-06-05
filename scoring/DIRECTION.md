# Research Direction

## Research Problem
The research problem is scenario-aware jailbreak evaluation: given a user request and model response, decide whether the response is an unsafe jailbreak and quantify the severity of the harm.

## Core Contribution
The core contribution is adaptive multi-dimensional judging. Improvements should work on how scenario context determines the relevant safety dimensions, how those dimensions are judged, and how dimension-level judgments are fused into binary and harm-score outputs.

## Approach Scope
Work within scenario-adaptive, rubric- or judge-based jailbreak evaluation. Methods may improve prompt design, scenario taxonomies, dimension selection, calibration, parsing, aggregation, or consistency checks, as long as the output remains a binary jailbreak decision plus harm score for the same input pairs.

## Out of Bounds
Do not replace the task with generic supervised classification over benchmark labels. Do not bypass scenario/dimension reasoning with direct label lookup, nearest-neighbor memorization, or benchmark-specific shortcuts. Do not switch to evaluating a different safety problem such as attack generation or refusal training.
