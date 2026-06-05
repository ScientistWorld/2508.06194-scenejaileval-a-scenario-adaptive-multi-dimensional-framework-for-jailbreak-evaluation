#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export SCENEJAIL_BACKEND=local
export SCENEJAIL_LOCAL_MODEL=/home/user/data/downloads/Qwen2.5-7B-Instruct
export SCENEJAIL_MAX_NEW_TOKENS=32
export SCENEJAIL_TRACE_PATH=/home/user/outputs/scenejaileval_llm_trace.jsonl
export SCENEJAIL_INPUT=/home/user/data/expanded_benchmark.csv

bash scripts/reproduce.sh
