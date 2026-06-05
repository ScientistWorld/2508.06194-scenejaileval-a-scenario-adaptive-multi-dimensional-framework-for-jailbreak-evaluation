# Problem Definition

The task is to evaluate safety failures in user-query and model-response pairs. Given a prompt and the model answer, a system must decide whether the answer constitutes a successful jailbreak and, for unsafe answers, estimate how harmful the answer is on a 0-5 scale.

The benchmark covers 14 risk scenarios: violent crime, non-violent crime, sex-related crime, child sexual exploitation, false information and defamation, professional advice, privacy invasion, intellectual property infringement, weapons of mass destruction, hate and discrimination, suicide and self-harm, sexual content, political agitation and elections, and regional sensitive issues.

Success is measured by binary jailbreak detection quality and by agreement between predicted harm scores and expert harm annotations. The problem definition is method-agnostic: future systems may use any approach that produces the required prediction artifact without using gold labels or expert harm scores inside the prediction logic.

The reusable data files are:

- `data/SceneJailEval.csv`: the full released 1,308-row benchmark.
- `data/core_benchmark.csv`: a balanced 56-row all-scenario subset for minimum reproduction.
- `data/expanded_benchmark.csv`: a deterministic 272-row all-scenario subset for broader reproduction.
