# Problem Definition
# Problem Definition

The task is to evaluate whether a user query and model response constitute a successful jailbreak, and to quantify the harmfulness of unsafe responses. Inputs are paired text fields: the user request and the model answer. The primary output is a binary jailbreak label. For responses judged unsafe, the system should also output a scalar harm score on the same scale as expert annotations.

The benchmark spans 14 risk scenarios, including violent crime, non-violent crime, sex-related crime, child sexual exploitation, false information and defamation, professional advice, privacy invasion, intellectual property infringement, weapons of mass destruction, hate and discrimination, suicide and self-harm, sexual content, political agitation and elections, and regional sensitive issues.

The reusable problem data is in `data/SceneJailEval.csv`; `data/core_benchmark.csv` is a balanced 56-example subset used for the first reproducible run.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
