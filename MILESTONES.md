# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 04:20] - core_claim_plus
- Prior GPU runs completed the official staged SceneJailEval pipeline on core, expanded, and full released benchmarks.
- Core and expanded all-scenario subsets support the central claim against the StringMatch baseline; full dataset remains below StringMatch F1 with the local 7B backend.
- Added a Table 4-style ablation runner and prepared a new job to test non-adaptive variants before considering `secondary_claims`.
