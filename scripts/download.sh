#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 7 GB
# Estimated disk usage after extraction: 7 GB
#
# This script writes to workspace-local paths so a fresh clone can fetch
# everything it needs without relying on machine-specific caches.

set -e

cd /home/user

mkdir -p data/downloads

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi

if [ ! -e data/downloads/Qwen3-1.7B ]; then
  huggingface-cli download Qwen/Qwen3-1.7B \
    --local-dir data/downloads/Qwen3-1.7B
fi
