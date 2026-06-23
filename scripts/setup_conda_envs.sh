#!/usr/bin/env bash
# 在 /root/autodl-tmp 下创建 conda 虚拟环境
#   hdg-rag    — 知识图谱构建
#   vllm-qwen3 — Qwen3-8B 本地推理（vLLM >= 0.9）
#
# 用法: bash scripts/setup_conda_envs.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

OLD_HDG="/root/miniconda3/envs/hdg-rag"
OLD_VLLM="/root/miniconda3/envs/vllm-qwen3"

echo "安装根目录: $AUTODL_TMP"
echo "conda 环境:   $CONDA_ENVS_DIR"
echo "pip 缓存:     $PIP_CACHE_DIR"
echo ""

echo "=== 1/2 创建 hdg-rag 环境 ==="
if env_exists "$HDG_RAG_ENV"; then
  echo "已存在: $HDG_RAG_ENV"
elif env_exists "$OLD_HDG"; then
  echo "从旧路径克隆: $OLD_HDG -> $HDG_RAG_ENV"
  conda create --prefix "$HDG_RAG_ENV" --clone "$OLD_HDG" -y
else
  conda create --prefix "$HDG_RAG_ENV" python=3.10 -y
  conda_run_hdg pip install -r "$KG_DIR/requirements.txt" -q
fi
conda_run_hdg python -c "import pydantic, openai; print('hdg-rag OK @', '$HDG_RAG_ENV')"

echo ""
echo "=== 2/2 创建 vllm-qwen3 环境 ==="
if env_exists "$VLLM_ENV"; then
  echo "已存在: $VLLM_ENV"
else
  conda create --prefix "$VLLM_ENV" python=3.10 -y
  echo "正在安装 vLLM（缓存目录: $PIP_CACHE_DIR）..."
  conda_run_vllm pip install "vllm>=0.9.0" "transformers>=4.51.0,<5"
fi
conda_run_vllm python -c "import vllm, transformers; print('vllm', vllm.__version__, '| transformers', transformers.__version__)"

echo ""
echo "=== 清理旧环境（/root/miniconda3/envs）==="
for old_name in hdg-rag vllm-qwen3; do
  if conda env list | awk '{print $1}' | grep -qx "$old_name"; then
    conda env remove -n "$old_name" -y
    echo "已删除旧环境: $old_name"
  fi
done

echo ""
echo "=== 环境就绪 ==="
echo "  hdg-rag:    $HDG_RAG_ENV"
echo "  vllm-qwen3: $VLLM_ENV"
echo ""
echo "下一步:"
echo "  bash scripts/start_qwen7b.sh"
echo "  bash scripts/run_kg_demo.sh"
