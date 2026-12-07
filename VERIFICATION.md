> **Superseded (hardening iteration, 2026-12-07):** this report describes the earlier gym: 7B judge, 28/108/511-row splits, labels visible in `data/`. The current design and its checks are in `HARDENING.md` and `DESIGN_NOTES.md`.

# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus`. That milestone is justified: the paper's staged SceneJailEval evaluator runs end-to-end, is implemented in `method/`, and improves over the StringMatch baseline on the compact core benchmark and the larger deterministic expanded subset. The full released dataset run is useful but does not justify a higher milestone because the local open-weight judge loses enough recall that full-dataset F1 remains below StringMatch.

## Issues Found
- **Minor fixed**: Some runnable entrypoints still defaulted to the smaller local Qwen2.5-1.5B model even though the reproduced `core_claim_plus` scores were generated with Qwen2.5-7B-Instruct.
- **Minor fixed**: Progress notes still described a pending `scene_only` ablation job. The implementation and paper reference entry exist, but no reproduced `scene_only` artifact is present in `scores.json`.
- **Minor noted**: The repository has unrelated pre-existing dirty system files (`README.md`, `manifest.json`, and deleted `trajectory/` JSONL files). They are outside the gym contract and were left untouched.

No critical issues were found in method/problem separation, reusable evaluation, scoring coefficients, train/test split wiring, or download portability.

## Fixes Applied
- Set the local-model default in the method API wrapper and method/ablation scripts to `/home/user/data/downloads/Qwen2.5-7B-Instruct`.
- Cleaned generated Python `__pycache__` directories outside the shared cache.
- Updated `PROGRESS.md` and `MILESTONES.md` to reflect the final scored artifact set and verification outcome.
- Verified that `scripts/download.sh` is `shared/`-free and that all Hugging Face model repos referenced by it return HTTP 200.
- Re-ran `python validate.py --compare` and shell syntax checks for the scripts.

## Final Judgment
The workspace is ready to serve as a research gym in both improve and from-scratch modes. Method-agnostic docs describe the task and metrics without leaking the implementation, `eval/` scores prediction artifacts without importing from `method/`, and scored metrics include both jailbreak-detection quality and harm-alignment constraints.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: the reproduction uses a local open-weight judge instead of the paper's much larger API judge, so full-dataset binary F1 does not beat the simple baseline even though core and expanded claims are supported.
