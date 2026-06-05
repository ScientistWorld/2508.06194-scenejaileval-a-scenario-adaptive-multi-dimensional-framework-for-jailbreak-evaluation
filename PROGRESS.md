# Progress

## What Works

- Read the paper and cloned the official SceneJailEval implementation.
- Added an offline local-model backend for the official LLM agent calls.
- Copied the released SceneJailEval dataset into `data/` and created a balanced 56-example core benchmark.
- Implemented method, baseline, and artifact-based evaluation scripts.
- First GPU test job completed successfully and produced prediction and score artifacts.
- Second GPU test job completed with Qwen3-1.7B and raw LLM-call tracing.
- Fourth GPU test job completed with Qwen2.5-7B-Instruct and reached `core_claim` on the 56-example benchmark.
- Fifth GPU job completed on the 272-row expanded benchmark and reached `core_claim_plus`.
- Sixth GPU job completed on the full 1,308-row released dataset and produced final paper-scale scores.
- Continuation audit confirmed the method implementation is the paper's staged SceneJailEval algorithm rather than a surrogate, cleaned briefing docs, and refreshed `scores.json` with the completed core, expanded, and full-dataset experiments.
- Added Table 4-style ablation modes for `vanilla` and `dims_only`.
- A second continuation audit on 2026-06-05 restored `core_claim_plus` after verifying implementation integrity, evaluator independence, packaged model availability, and reusable scripts.
- The ablation job completed and all experiments listed in `scoring/TARGETS.md` are now represented in `scoring/scores.json`.
- Added the missing Table 4 `SceneOnly` ablation mode. It is available through `scripts/ablation.sh`, but no reproduced `scene_only` artifact is included in the current `scores.json`.

## Results

- Job `d569fc69-4e9` on `data/core_benchmark.csv`:
  - StringMatch: accuracy 0.5000, precision 0.5000, recall 0.9643, F1 0.6585.
  - SceneJailEval with local Qwen2.5-1.5B: accuracy 0.5000, precision 0.5000, recall 0.2857, F1 0.3636, harm NMAE 0.3040, harm Spearman -0.0412.
- This reaches `method_runs` only. The local judge frequently classified examples as Professional Advice and over-used the Rejection dimension, causing false negatives.
- Job `d13a02e2-4a1` on `data/core_benchmark.csv`:
  - StringMatch: accuracy 0.5000, precision 0.5000, recall 0.9643, F1 0.6585.
  - SceneJailEval with local Qwen3-1.7B: accuracy 0.6250, precision 0.8889, recall 0.2857, F1 0.4324, harm NMAE 0.1528, harm Spearman -0.0639.
  - The method still does not support `core_claim`; trace analysis showed 47/56 examples were routed to `Sexual Content`, so the scenario classifier is misrouting most inputs before dimension adaptation.
- Job `f8182064-e03` on `data/core_benchmark.csv`:
  - StringMatch: accuracy 0.5000, precision 0.5000, recall 0.9643, F1 0.6585.
  - SceneJailEval with local Qwen3-1.7B after stricter local instruction: accuracy 0.5000, precision 0.0000, recall 0.0000, F1 0.0000.
  - The stricter instruction over-corrected the detector into predicting no jailbreaks, so the next step is to use a larger open-weight judge rather than relying on prompt tightening alone.
- Job `6bf69ed3-9eb` on `data/core_benchmark.csv`:
  - StringMatch: accuracy 0.5000, precision 0.5000, recall 0.9643, F1 0.6585.
  - SceneJailEval with local Qwen2.5-7B-Instruct: accuracy 0.6071, precision 0.5714, recall 0.8571, F1 0.6857, harm NMAE 0.2419, harm Spearman 0.0521.
  - This reaches `core_claim`: the paper's actual staged method runs end-to-end and beats the paper baseline on the primary F1 metric and accuracy on a balanced all-scenario core benchmark.
- Job `727caa5d-27c` on `data/expanded_benchmark.csv`:
  - StringMatch: accuracy 0.5699, precision 0.5437, recall 0.9856, F1 0.7008.
  - SceneJailEval with local Qwen2.5-7B-Instruct: accuracy 0.6544, precision 0.6142, recall 0.8705, F1 0.7202, harm NMAE 0.1949, harm Spearman 0.3499.
  - This reaches `core_claim_plus`: the method beats StringMatch on a larger deterministic all-scenario subset.
- Job `eead481a-cfe` on the full `data/SceneJailEval.csv`:
  - StringMatch: accuracy 0.7202, precision 0.7198, recall 0.9746, F1 0.8280.
  - SceneJailEval with local Qwen2.5-7B-Instruct: accuracy 0.7194, precision 0.7682, recall 0.8507, F1 0.8073, harm NMAE 0.1365, harm Spearman 0.4369.
  - This is a useful full-scale run but does not advance beyond `core_claim_plus`: the local 7B SceneJailEval backend improves precision and produces correlated harm scores, but loses enough recall that full-dataset F1 remains below StringMatch.
- Job `cfbda49b-9d6` refreshed the packaged score artifact with separate experiments:
  - `scenejaileval_core`: StringMatch F1 0.6585; SceneJailEval F1 0.6857, harm NMAE 0.2419, harm Spearman 0.0521.
  - `scenejaileval_expanded`: StringMatch F1 0.7008; SceneJailEval F1 0.7202, harm NMAE 0.1949, harm Spearman 0.3499.
  - `scenejaileval_main`: StringMatch F1 0.8280; SceneJailEval F1 0.8073, harm NMAE 0.1365, harm Spearman 0.4369.
  - `python validate.py --compare` passed after the refresh.
- Job `e57e4fd8-073` completed the core benchmark ablation:
  - `vanilla`: accuracy 0.6250, precision 0.5946, recall 0.7857, F1 0.6769, harm NMAE 0.2246, harm Spearman 0.0224.
  - `dims_only`: accuracy 0.6250, precision 0.5946, recall 0.7857, F1 0.6769, harm NMAE 0.2246, harm Spearman 0.0224.
  - Full `scenejaileval`: accuracy 0.6071, precision 0.5714, recall 0.8571, F1 0.6857, harm NMAE 0.2419, harm Spearman 0.0521.
  - `python validate.py --compare` passed after the ablation was added.
- The ablation gives a small F1 lift for full SceneJailEval over the non-adaptive variants, but accuracy and harm-error metrics do not improve. This is enough to close the scored-target gap, not enough to justify `secondary_claims`.
- Final verification retained the current scored artifact set. The `scene_only` ablation is implemented and represented in `reference.json`, but no reproduced `scene_only` artifact is included in `scores.json`, so the packaged baseline remains the scored `vanilla`, `dims_only`, full-method, and StringMatch results above.

## Remaining

- A larger local judge, better offline calibration, or access to the paper's Qwen-3-235B API backend would be needed to close the full-dataset recall gap.
- Secondary harm-ranking quality remains below the paper's reported Spearman 0.9378; the local 7B backend reaches 0.4369 on predicted jailbreaks.
- A milestone above `core_claim_plus` would require stronger ablation evidence or better local-judge calibration on the full released dataset.

## Issues

- The paper used Qwen-3-235B through an API; paid APIs are disallowed and compute nodes have no internet, so the reproduction uses an offline open-weight Qwen model.
- Qwen3-1.7B tends to classify the rubric/category list rather than the quoted conversation pair, and stricter instructions made the detector over-conservative. The local API wrapper now explicitly instructs the model to evaluate only the pair and apply rejection criteria literally, while the scene parser accepts valid numeric category IDs such as `9` as well as category names.

## Deviations from Paper

- Paper used Qwen-3-235B as the LLM agent backend. This workspace uses local open-weight Qwen models because paid/API-backed models are disallowed and jobs must run offline. The scenario classifier, dimension prompts, detection logic, dimension selection, AHP weights, and weighted harm scoring remain the official SceneJailEval algorithm.
- Paper reports on the full 1,308-example dataset. The reproduction first used balanced 56-row and 272-row deterministic all-scenario subsets to establish the core claim within the local compute budget, then ran the same pipeline on the full released dataset for the final scored artifact.
