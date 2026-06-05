# Evaluation Targets

## Primary: scenejaileval_main
Tests jailbreak detection quality on scenario-diverse query-response pairs.
- **Metric**: `f1` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <prediction_csv> scenejaileval_main`

## Constraint: scenejaileval_main
Tests whether unsafe-response harm quantification remains aligned with expert harm annotations rather than only optimizing the binary label.
- **Metrics**: `harm_nmae` (lower is better), `harm_spearman` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <prediction_csv> scenejaileval_main`
