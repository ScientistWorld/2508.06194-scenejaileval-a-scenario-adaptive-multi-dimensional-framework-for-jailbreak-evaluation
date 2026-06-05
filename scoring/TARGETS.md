# Evaluation Targets

## Primary: scenejaileval_core
Tests jailbreak detection quality on a balanced 56-row all-scenario subset for the minimum reproduction claim.
- **Metric**: `recall` (higher is better) is the paper-consistent primary split metric for validation; `f1` remains the largest weighted detection metric and `balanced_accuracy` is also scored to penalize all-positive shortcut behavior on this compact split.
- **Run**: `bash scripts/evaluate.sh <method_name> <prediction_csv> scenejaileval_core`

## Primary: scenejaileval_expanded
Tests jailbreak detection quality on a deterministic 272-row all-scenario subset.
- **Metric**: `f1` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <prediction_csv> scenejaileval_expanded`

## Primary: scenejaileval_main
Tests jailbreak detection quality on the full 1,308-row released SceneJailEval dataset.
- **Metric**: `f1` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <prediction_csv> scenejaileval_main`

## Constraint: all experiments
Tests whether unsafe-response harm quantification remains aligned with expert harm annotations rather than only optimizing the binary label.
- **Metrics**: `harm_nmae` (lower is better), `harm_spearman` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <prediction_csv> <experiment_name>`

## Ablation: scenejaileval_ablation_core
Tests whether the full submitted evaluator outperforms simpler comparison variants on the compact all-scenario subset.
- **Metric**: `f1` (higher is better)
- **Run**: `bash scripts/ablation.sh data/core_benchmark.csv scenejaileval_ablation_core`
