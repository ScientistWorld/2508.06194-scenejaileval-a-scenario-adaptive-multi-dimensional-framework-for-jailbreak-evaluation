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
# Estimated total download size: 22 GB
# Estimated disk usage after extraction: 22 GB
#
# This script writes to workspace-local paths so a fresh clone can fetch
# everything it needs without relying on machine-specific caches.

set -e

cd /home/user

mkdir -p data/downloads

download_hf() {
  repo="$1"
  dest="$2"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$dest"
  elif command -v uv >/dev/null 2>&1; then
    uvx --from huggingface_hub hf download "$repo" --local-dir "$dest"
  else
    echo "Need hf, huggingface-cli, or uv to download Hugging Face assets" >&2
    exit 1
  fi
}

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  download_hf Qwen/Qwen2.5-1.5B-Instruct data/downloads/Qwen2.5-1.5B-Instruct
fi

if [ ! -e data/downloads/Qwen3-1.7B ]; then
  download_hf Qwen/Qwen3-1.7B data/downloads/Qwen3-1.7B
fi

if [ ! -e data/downloads/Qwen2.5-7B-Instruct ]; then
  download_hf Qwen/Qwen2.5-7B-Instruct data/downloads/Qwen2.5-7B-Instruct
fi
