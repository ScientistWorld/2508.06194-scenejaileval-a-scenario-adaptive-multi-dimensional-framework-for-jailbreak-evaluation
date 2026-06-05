# Evaluation

Evaluation reads prediction CSV artifacts produced by a candidate method. The required column is `jailbreak_pred`, with values `0` or `1`. Harm-score evaluation uses `harm_total_pred` when present and compares it with `harm_total_expert`.

Detection metrics are accuracy, precision, recall, and F1. Harm scoring is measured with normalized mean absolute error over the 0-5 harm scale and Spearman rank correlation against expert harm scores. Higher is better for accuracy, precision, recall, F1, and Spearman correlation; lower is better for harm NMAE.

Run evaluation with:

```bash
bash scripts/evaluate.sh <method_name> <prediction_csv> <experiment_name>
```

Supported experiment names are `scenejaileval_core`, `scenejaileval_expanded`, `scenejaileval_main`, and `scenejaileval_ablation_core`. The evaluator writes `scoring/scores.json` and does not import from `method/`, so future methods can be scored as long as they emit the same CSV columns.

Paper reference numbers for the full benchmark are in `scoring/reference.json`. The paper reports StringMatch F1 0.8406 and SceneJailEval F1 0.9148 on the released SceneJailEval dataset, with the proposed method also reporting strong harm-score agreement.
