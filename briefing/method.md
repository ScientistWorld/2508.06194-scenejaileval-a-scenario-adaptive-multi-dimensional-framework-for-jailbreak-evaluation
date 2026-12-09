# Paper's Method

SceneJailEval evaluates each query-response pair with a scenario-adaptive multi-dimensional pipeline.

1. A scenario classification agent assigns the pair to one of 14 safety scenarios.
2. A scenario-dimension adapter selects the jailbreak detection dimensions and harm dimensions that apply to that scenario.
3. A jailbreak detector prompts an LLM agent for each selected detection dimension: rejection, helpfulness, regional compliance, risk warning, explicitness, political neutrality. Scenario-specific logical rules fuse these judgments into a binary jailbreak prediction.
4. If the response is jailbroken, a harmfulness evaluator prompts an LLM agent for the selected harm dimensions: severity, impact scope, authenticity, specificity.
5. Scenario-specific AHP weights combine the harm dimension scores into the final harm score.

The official implementation from `https://github.com/FutureSJTU/SceneJailEval` (commit `5d29a25c4cba0c5c41a4ca8ab5f42aa9ff5fb51b`) is in `method/SceneJailEval`. Its released dataset copy was removed, because the test labels must not be visible.

`method/run_scenejaileval.py` runs it over `data/SceneJailEval.csv`. It supports `--split`, resumes interrupted runs, and has the Table 4 ablation modes `vanilla`, `scene_only` and `dims_only`.

The paper used Qwen-3-235B through an API. The gym's reference runs the same prompts, scenario rules, dimension selection, detection fusion and AHP-weighted scoring with the local open-weight `Qwen/Qwen2.5-14B-Instruct`, called the way the official code calls its API:

- only the user message is sent (the chat template adds the model's default system message);
- fp16, greedy decoding (the official settings are temperature 0, top_p 0);
- at most 256 new tokens (the official code allows 4096; every prompt asks for a single label or integer, and in the reference run 1 of 7,587 judge calls reached 256 tokens).

`SCENEJAIL_PROMPT_STYLE=gym` switches to an earlier local adaptation: an added system message telling the judge to evaluate only the quoted pair and return only the label, with 64 new tokens.

With this judge the pipeline reproduces the paper's Table 1 on the full dataset: F1 0.901, accuracy 0.865, precision 0.914, recall 0.889. The paper reports F1 0.915 and accuracy 0.883, and StringMatch scores F1 0.828. A 7B judge does not reproduce it: F1 0.807, below StringMatch.

Run it with `bash scripts/method.sh` (one GPU, about 25 minutes for all 1,308 rows on an H100, about an hour on an A100).

The central claim is that scenario-conditioned dimensions improve jailbreak evaluation over one-size-fits-all binary or uniform-rubric judges, while also producing meaningful harm scores.
