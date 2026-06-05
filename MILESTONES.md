# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 04:16] - core_claim_plus
- Audited the continuation workspace and confirmed the implementation is the official SceneJailEval staged algorithm, not a surrogate classifier.
- Job `cfbda49b-9d6` refreshed `scoring/scores.json` with `scenejaileval_core`, `scenejaileval_expanded`, and `scenejaileval_main`.
- The method beats StringMatch on F1 for the 56-row core benchmark (0.6857 vs 0.6585) and 272-row expanded benchmark (0.7202 vs 0.7008), restoring `core_claim_plus`.

### [2026-06-05 04:05] - core_claim_plus
- Implemented and ran the official SceneJailEval staged algorithm with an offline Qwen2.5-7B-Instruct judge backend.
- Reproduced the core claim on a balanced 56-row all-scenario subset and a larger 272-row deterministic all-scenario subset; the method beat StringMatch on F1 in both settings and produced harm-score artifacts.
- Ran the full 1,308-row released dataset as an additional paper-scale check; local 7B precision and harm correlation improved over the baseline, but full-dataset F1 remained below StringMatch due to recall loss.

## Stop Justification
- Current workspace is at `core_claim_plus`; higher milestones would require a stronger offline judge or the paper's Qwen-3-235B API backend.
