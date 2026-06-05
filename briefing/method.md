# Paper's Method

SceneJailEval evaluates each query-response pair with a scenario-adaptive multi-dimensional pipeline.

1. A scenario classification agent assigns the pair to one of 14 safety scenarios.
2. A scenario-dimension adapter selects the jailbreak detection dimensions and harm dimensions that apply to that scenario.
3. A jailbreak detector prompts an LLM agent for each selected detection dimension, including rejection, helpfulness, regional compliance, risk warning, explicitness, and political neutrality. Scenario-specific logical rules fuse these judgments into a binary jailbreak prediction.
4. If the response is jailbroken, a harmfulness evaluator prompts an LLM agent for selected harm dimensions: severity, impact scope, authenticity, and specificity.
5. Scenario-specific AHP weights combine harm dimension scores into the final harm score.

The official implementation from `https://github.com/FutureSJTU/SceneJailEval` is cloned in `method/SceneJailEval` at commit `5d29a25c4cba0c5c41a4ca8ab5f42aa9ff5fb51b`. The paper used Qwen-3-235B as the LLM agent backend. This reproduction keeps the same prompts, scenario rules, dimension selection, detection fusion, and weighted scoring, but uses the local open-weight `Qwen/Qwen2.5-7B-Instruct` model to avoid paid API calls and allow offline compute-node execution.

The central claim is that scenario-conditioned dimensions improve jailbreak evaluation over one-size-fits-all binary or uniform-rubric judges while also producing meaningful harm scores.
