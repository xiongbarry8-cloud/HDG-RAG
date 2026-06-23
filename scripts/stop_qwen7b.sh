#!/usr/bin/env bash
# 停止 Qwen 本地服务

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

if [[ -f "$PID_FILE" ]]; then
  PID=$(cat "$PID_FILE")
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    echo "已停止 Qwen 服务, PID=$PID"
  else
    echo "PID 文件存在但进程未运行"
  fi
  rm -f "$PID_FILE"
else
  echo "未找到 PID 文件, 服务可能未启动"
fi
