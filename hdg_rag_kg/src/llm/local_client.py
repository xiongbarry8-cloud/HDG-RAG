"""OpenAI-compatible local LLM client."""

from __future__ import annotations

from openai import OpenAI

from .base import BaseLLMClient
from .json_utils import JSONParseError, extract_json, save_failed_output


class LocalLLMClient(BaseLLMClient):
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        *,
        failed_output_dir: str | None = None,
        context_id: str | None = None,
    ) -> dict | list:
        raw = self.generate(prompt, temperature=temperature, max_tokens=max_tokens)
        try:
            return extract_json(raw)
        except JSONParseError:
            save_failed_output(raw, failed_output_dir, context_id)
            raise
