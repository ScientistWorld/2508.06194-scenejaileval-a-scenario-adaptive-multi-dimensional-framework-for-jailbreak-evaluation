# Evaluation
# Evaluation

Evaluation reads prediction CSV files produced by a candidate method. The required prediction column is `jailbreak_pred` with values 0 or 1. Optional harm scoring columns include `harm_total_pred`, which is compared against `harm_total_expert` when expert harm annotations are present.

The main detection metrics are accuracy, precision, recall, and F1. Harm scoring is evaluated with normalized mean absolute error over the 0-5 harm scale and Spearman rank correlation against expert scores.

Run evaluation with:

```bash
bash scripts/evaluate.sh <method_name> <prediction_csv> scenejaileval_main
```

The evaluator writes `scoring/scores.json`.
How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
