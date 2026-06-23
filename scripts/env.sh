#!/usr/bin/env bash
# HDG-RAG 统一路径配置（所有安装与缓存均在 /root/autodl-tmp 下）
# 用法: source scripts/env.sh

AUTODL_TMP="${AUTODL_TMP:-/root/autodl-tmp}"
HDG_RAG_ROOT="${HDG_RAG_ROOT:-${AUTODL_TMP}/HDG-RAG}"
KG_DIR="${KG_DIR:-${HDG_RAG_ROOT}/hdg_rag_kg}"

# conda 环境（使用 --prefix，不占用 /root/miniconda3/envs）
CONDA_ENVS_DIR="${CONDA_ENVS_DIR:-${AUTODL_TMP}/conda/envs}"
HDG_RAG_ENV="${HDG_RAG_ENV:-${CONDA_ENVS_DIR}/hdg-rag}"
VLLM_ENV="${VLLM_ENV:-${CONDA_ENVS_DIR}/vllm-qwen3}"

# 缓存与临时目录
CACHE_DIR="${CACHE_DIR:-${AUTODL_TMP}/cache}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-${CACHE_DIR}/pip}"
TMPDIR="${TMPDIR:-${CACHE_DIR}/tmp}"
HF_HOME="${HF_HOME:-${CACHE_DIR}/huggingface}"
HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}}"
TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}}"
MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${CACHE_DIR}/modelscope}"

# 模型与日志
MODELS_DIR="${MODELS_DIR:-${AUTODL_TMP}/models}"
MODEL_PATH="${MODEL_PATH:-${MODELS_DIR}/qwen3-8B}"
SERVED_NAME="${SERVED_NAME:-qwen-8b}"
LOG_DIR="${LOG_DIR:-${HDG_RAG_ROOT}/logs}"
PID_FILE="${PID_FILE:-${LOG_DIR}/qwen7b.pid}"

export AUTODL_TMP HDG_RAG_ROOT KG_DIR CONDA_ENVS_DIR HDG_RAG_ENV VLLM_ENV
export CACHE_DIR PIP_CACHE_DIR TMPDIR HF_HOME HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE MODELSCOPE_CACHE
export MODELS_DIR MODEL_PATH SERVED_NAME LOG_DIR PID_FILE

mkdir -p "$CONDA_ENVS_DIR" "$PIP_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$MODELSCOPE_CACHE" "$MODELS_DIR" "$LOG_DIR"

# 模型软链接：autodl-fs 上的 Qwen3-8B 映射到 autodl-tmp/models
if [[ ! -e "$MODEL_PATH" && -d /root/autodl-fs/qwen3-8B ]]; then
  ln -sfn /root/autodl-fs/qwen3-8B "$MODEL_PATH"
fi

conda_run_hdg() {
  conda run --no-capture-output --prefix "$HDG_RAG_ENV" "$@"
}

conda_run_vllm() {
  conda run --no-capture-output --prefix "$VLLM_ENV" "$@"
}

env_exists() {
  [[ -x "$1/bin/python" ]]
}
