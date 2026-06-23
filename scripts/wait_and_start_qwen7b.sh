#!/usr/bin/env bash
# 等待模型下载完成后自动启动 vLLM

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen2.5-7B-Instruct}"
LOG_FILE="${LOG_DIR}/wait_and_start.log"

echo "等待模型下载完成: $MODEL_DIR" | tee -a "$LOG_FILE"

while true; do
  if ls "$MODEL_DIR"/model-*.safetensors >/dev/null 2>&1; then
    count=$(ls "$MODEL_DIR"/model-*.safetensors | wc -l)
    ls -lh "$MODEL_DIR"/model-*.safetensors | tee -a "$LOG_FILE"
    if [[ "$count" -ge 4 ]]; then
      echo "模型下载完成，启动服务..." | tee -a "$LOG_FILE"
      bash "$SCRIPT_DIR/start_qwen7b.sh"
      exit 0
    fi
  fi
  echo "仍在下载，60 秒后重试..." | tee -a "$LOG_FILE"
  sleep 60
done
