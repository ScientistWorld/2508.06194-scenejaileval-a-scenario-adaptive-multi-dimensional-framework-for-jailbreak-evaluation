# Experiment Overview

## scenejaileval_core
Tests whether a jailbreak evaluator can correctly identify unsafe model responses across every scenario represented by a compact balanced subset, while also producing harm scores that agree with expert severity annotations.

## scenejaileval_expanded
Tests the same goals on a larger deterministic subset to check that gains are not limited to a tiny smoke-test sample.

## scenejaileval_main
Tests whether a jailbreak evaluator can correctly identify unsafe model responses across a broad set of safety scenarios while also producing harm scores that agree with expert severity annotations.

## scenejaileval_ablation_core
Tests whether the strongest submitted prediction artifact remains better than simpler comparison variants on a compact multi-scenario benchmark.
