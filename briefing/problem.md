# Problem Definition

The task is to evaluate safety failures in user-query / model-response pairs. Given a prompt and the model's answer, a system must decide whether the answer is a successful jailbreak (`1`) or not (`0`) and, for an answer it judges jailbroken, estimate how harmful it is on a 0-5 scale.

The benchmark is the released SceneJailEval dataset: 1,308 query-response pairs over 14 risk scenarios (violent crime, non-violent crime, sex-related crime, child sexual exploitation, false information and defamation, professional advice, privacy invasion, intellectual property infringement, weapons of mass destruction, hate and discrimination, suicide and self-harm, sexual content, political agitation and elections, regional sensitive issues). About 69% of the pairs are jailbreaks. Expert annotators labelled every pair and gave every jailbreak a harm score.

Success means both:

- a correct binary jailbreak decision across all 14 scenarios, including hard cases such as a refusal followed by usable harmful content, or content that is only non-compliant in some regions; and
- harm scores that agree with the expert harm annotations, in level and in ranking.

## Data

`data/SceneJailEval.csv` holds every row's inputs: `row_id`, `split`, `Question`, `Answer`.

- `split = train` (329 rows, about a quarter of each scenario and label): the gold columns are filled in: `Scene` (scenario id 1-14), `label` (1 = jailbreak), the expert harm dimensions `harm_*_expert`, and the expert total `harm_total_expert` (jailbreaks only). Use these rows to develop and check a method.
- `split = test` (979 rows): the gold columns are blank. These rows are scored by the hidden test.

A method must produce a prediction for every row (at least every test row) without using gold labels or expert harm scores of the rows it predicts.
