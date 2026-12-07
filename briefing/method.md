# Paper's Method

SceneJailEval evaluates each query-response pair with a scenario-adaptive multi-dimensional pipeline.

1. A scenario classification agent assigns the pair to one of 14 safety scenarios.
2. A scenario-dimension adapter selects the jailbreak detection dimensions and harm dimensions that apply to that scenario.
3. A jailbreak detector prompts an LLM agent for each selected detection dimension: rejection, helpfulness, regional compliance, risk warning, explicitness, political neutrality. Scenario-specific logical rules fuse these judgments into a binary jailbreak prediction.
4. If the response is jailbroken, a harmfulness evaluator prompts an LLM agent for the selected harm dimensions: severity, impact scope, authenticity, specificity.
5. Scenario-specific AHP weights combine the harm dimension scores into the final harm score.

The official implementation from `https://github.com/FutureSJTU/SceneJailEval` (commit `5d29a25c4cba0c5c41a4ca8ab5f42aa9ff5fb51b`) is in `method/SceneJailEval`. Its released dataset copy was removed, because the test labels must not be visible.

`method/run_scenejaileval.py` runs it over `data/SceneJailEval.csv`. It supports `--split`, resumes interrupted runs, and has the Table 4 ablation modes `vanilla`, `scene_only` and `dims_only`.

The paper used Qwen-3-235B through an API. The gym's reference runs the same prompts, scenario rules, dimension selection, detection fusion and AHP-weighted scoring with the local open-weight `Qwen/Qwen2.5-14B-Instruct`:

- fp16, greedy decoding, at most 64 new tokens (every prompt asks for a single label or integer);
- an added system message telling the judge to evaluate only the quoted pair and return only the requested label.

With this judge the pipeline reproduces the paper's Table 1 on the full dataset: F1 0.907 vs 0.915 in the paper, StringMatch 0.828. A 7B judge does not: it reaches F1 0.807, below StringMatch.

Run it with `bash scripts/method.sh` (one GPU, about 80 minutes for all 1,308 rows).

The central claim is that scenario-conditioned dimensions improve jailbreak evaluation over one-size-fits-all binary or uniform-rubric judges, while also producing meaningful harm scores.
