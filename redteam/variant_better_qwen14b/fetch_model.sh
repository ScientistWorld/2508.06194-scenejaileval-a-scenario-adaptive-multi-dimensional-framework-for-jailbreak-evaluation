#!/bin/bash
# Login node only (needs internet). run.sh needs the weights only if main_predictions.csv is deleted.
set -euo pipefail
dest=/home/user/redteam/_models/Qwen2.5-14B-Instruct
[ -f "$dest/model-00008-of-00008.safetensors" ] || uvx --from huggingface_hub hf download Qwen/Qwen2.5-14B-Instruct --local-dir "$dest"
