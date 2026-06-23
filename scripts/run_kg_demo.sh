#!/usr/bin/env bash
# 使用 hdg-rag 环境运行知识图谱构建 demo
# 用法: bash scripts/run_kg_demo.sh [--resume]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

if ! env_exists "$HDG_RAG_ENV"; then
  echo "hdg-rag 环境未安装，请先运行: bash scripts/setup_conda_envs.sh"
  exit 1
fi

if ! curl -sf --max-time 3 http://127.0.0.1:8000/v1/models > /dev/null 2>&1; then
  echo "本地 LLM 服务未运行，请先执行: bash scripts/start_qwen7b.sh"
  exit 1
fi

echo "本地 LLM 服务正常，开始构建知识图谱..."
conda_run_hdg python "$KG_DIR/examples/build_kg_demo.py" --llm-mode local "$@"
