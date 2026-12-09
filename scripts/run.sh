#!/bin/bash
# Reproduce the gym's reference end to end (one GPU): StringMatch baseline and
# the SceneJailEval pipeline with the Qwen2.5-14B-Instruct judge (the official
# code's call settings, greedy) on all 1,308 rows, then train-split and
# hidden-test scoring. See scripts/reproduce.sh.
#
# The hardening audit that chose and checked this reference is
# redteam/hardening/final_audit_job.sh (variants and shortcuts through the
# hidden test, summary in redteam/hardening/summary.md).

set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
