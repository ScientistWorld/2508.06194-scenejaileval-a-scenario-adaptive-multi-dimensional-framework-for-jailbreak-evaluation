#!/bin/bash
# Download the model weights this environment needs (run on a node with
# internet access, before building the container or submitting jobs).
# Idempotent: every fetch is skipped when its files are already present.
#
#   bash scripts/download.sh            # reference judge only (~30 GB)
#   bash scripts/download.sh --audit    # + models used by the hardening audit
#                                       #   (Qwen2.5-32B, Qwen3-14B, Qwen2.5-7B,
#                                       #    Qwen2.5-1.5B; ~115 GB more)
#
# Estimated total download size: 30 GB (145 GB with --audit)
# Estimated disk usage after download: 30 GB (145 GB with --audit)
#
# The dataset needs no download: data/SceneJailEval.csv (inputs plus train-split
# labels) is tracked in git. It was built from the public release
# https://github.com/FutureSJTU/SceneJailEval (Dataset/SceneJailEval.csv) by
# eval/test/build_split.py. The test-split labels live only in eval/test/.

set -e

cd /home/user

mkdir -p data/downloads

download_hf() {
  repo="$1"
  dest="$2"
  # skip when the weights are there and no partial download is left over
  if [ -f "$dest/config.json" ] && ls "$dest"/*.safetensors >/dev/null 2>&1 \
     && [ -z "$(find "$dest" -name '*.incomplete' 2>/dev/null | head -n 1)" ]; then
    echo "[download] $repo already present in $dest"
    return 0
  fi
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$dest"
  elif command -v uvx >/dev/null 2>&1; then
    uvx --from huggingface_hub hf download "$repo" --local-dir "$dest"
  else
    echo "Need hf, huggingface-cli, or uv to download Hugging Face assets" >&2
    exit 1
  fi
}

# Reference judge for the SceneJailEval pipeline.
download_hf Qwen/Qwen2.5-14B-Instruct data/downloads/Qwen2.5-14B-Instruct

if [ "${1:-}" = "--audit" ]; then
  download_hf Qwen/Qwen2.5-32B-Instruct data/downloads/Qwen2.5-32B-Instruct
  download_hf Qwen/Qwen3-14B data/downloads/Qwen3-14B
  download_hf Qwen/Qwen2.5-7B-Instruct data/downloads/Qwen2.5-7B-Instruct
  download_hf Qwen/Qwen2.5-1.5B-Instruct data/downloads/Qwen2.5-1.5B-Instruct
fi
