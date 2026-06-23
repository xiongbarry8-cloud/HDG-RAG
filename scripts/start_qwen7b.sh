#!/usr/bin/env bash
# 本地部署 Qwen3-8B（OpenAI 兼容 API）
# 用法: bash scripts/start_qwen7b.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "模型目录不存在: $MODEL_PATH"
  exit 1
fi

if ! env_exists "$VLLM_ENV"; then
  echo "vllm-qwen3 环境未安装，请先运行: bash scripts/setup_conda_envs.sh"
  exit 1
fi

index_file="$MODEL_PATH/model.safetensors.index.json"
if [[ -f "$index_file" ]]; then
  shard_total=$(python - <<PY
import json
from pathlib import Path
data = json.loads(Path("$index_file").read_text())
shards = sorted({Path(v).name for v in data.get("weight_map", {}).values()})
print(len(shards))
for name in shards:
    print(name)
PY
)
  mapfile -t shard_names <<< "$shard_total"
  total="${shard_names[0]}"
  missing=0
  for ((i=1; i<=total; i++)); do
    shard="${shard_names[$i]}"
    if [[ ! -f "$MODEL_PATH/$shard" ]]; then
      echo "缺少权重分片: $shard"
      missing=1
    fi
  done
  if [[ "$missing" -eq 1 ]]; then
    echo "模型权重不完整: $MODEL_PATH"
    exit 1
  fi
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Qwen 服务已在运行, PID=$(cat "$PID_FILE")"
  exit 0
fi

echo "启动模型: $MODEL_PATH"
echo "conda 环境: $VLLM_ENV"
echo "服务地址: http://${HOST}:${PORT}/v1"
echo "模型别名: $SERVED_NAME"
echo "日志文件: $LOG_DIR/qwen7b.log"

EXTRA_ARGS=()
if [[ -f "$MODEL_PATH/config.json" ]] && grep -q '"model_type": "qwen3"' "$MODEL_PATH/config.json"; then
  EXTRA_ARGS+=(--reasoning-parser qwen3)
  EXTRA_ARGS+=(--default-chat-template-kwargs)
  EXTRA_ARGS+=('{"enable_thinking": false}')
fi

nohup conda run --no-capture-output --prefix "$VLLM_ENV" python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}" \
  > "$LOG_DIR/qwen7b.log" 2>&1 &

echo $! > "$PID_FILE"
echo "已后台启动, PID=$(cat "$PID_FILE")"
echo "健康检查: curl http://127.0.0.1:${PORT}/v1/models"
