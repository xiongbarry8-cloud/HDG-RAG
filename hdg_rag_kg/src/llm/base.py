"""Base LLM client interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        pass

    @abstractmethod
    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        *,
        failed_output_dir: str | None = None,
        context_id: str | None = None,
    ) -> dict | list:
        pass
