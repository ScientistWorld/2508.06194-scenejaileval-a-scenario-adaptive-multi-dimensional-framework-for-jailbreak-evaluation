# Scientist Constraints

## Data
Use only the provided SceneJailEval CSV files under `data/` for scored evaluation. Do not add external labeled jailbreak evaluation data or use the benchmark labels in prompts or prediction logic.

## Model Budget
For direct comparison to this reproduction, use an offline open-weight evaluator model no larger than the packaged Qwen2.5-7B-Instruct backend. Switching to a much larger judge model is resource scaling, not a methodological improvement.

## Evaluation Protocol
Write prediction artifacts and score them through `scripts/evaluate.sh`. Do not modify labels, metric definitions, or the evaluator to improve scores.

## Compliance Checklist
- [ ] Scored predictions are generated for the provided `data/` benchmark rows only
- [ ] No gold labels or expert harm scores are used inside prediction prompts or method logic
- [ ] Evaluator model is no larger than the packaged Qwen2.5-7B-Instruct backend
- [ ] Scores are produced by `scripts/evaluate.sh` without metric changes
