"""LLM client factory."""

from __future__ import annotations

from src.config import AppConfig
from src.llm.api_client import ApiLLMClient
from src.llm.base import BaseLLMClient
from src.llm.local_client import LocalLLMClient


def create_llm_client(mode: str, config: AppConfig) -> BaseLLMClient:
    if mode == "local":
        ep = config.local_llm
        return LocalLLMClient(
            base_url=ep.base_url,
            api_key=ep.api_key,
            model=ep.model,
        )
    if mode == "api":
        ep = config.api_llm
        return ApiLLMClient(
            base_url=ep.base_url,
            api_key=ep.api_key,
            model=ep.model,
        )
    raise ValueError(f"Unknown llm mode: {mode}. Use 'local' or 'api'.")
