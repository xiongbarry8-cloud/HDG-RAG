#!/usr/bin/env bash
# 通过 ModelScope 下载 Qwen2.5-7B-Instruct 到 /root/autodl-tmp/models

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen2.5-7B-Instruct}"
mkdir -p "$MODEL_DIR"

python - <<PY
from modelscope import snapshot_download

path = snapshot_download(
    "Qwen/Qwen2.5-7B-Instruct",
    cache_dir="${MODELSCOPE_CACHE}",
    local_dir="${MODEL_DIR}",
)
print("下载完成:", path)
PY

echo "模型目录: $MODEL_DIR"
ls -lh "$MODEL_DIR"/*.safetensors
