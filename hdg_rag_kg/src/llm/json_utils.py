"""Robust JSON extraction from LLM outputs."""

from __future__ import annotations

import json
import re
from pathlib import Path


class JSONParseError(ValueError):
    pass


def extract_json(text: str) -> dict | list:
    text = text.strip()
    if not text:
        raise JSONParseError("Empty LLM output")

    # 1. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Markdown code block
    code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if code_block:
        try:
            return json.loads(code_block.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. Outermost array
    arr_match = re.search(r"(\[[\s\S]*\])", text)
    if arr_match:
        try:
            return json.loads(arr_match.group(1))
        except json.JSONDecodeError:
            pass

    # 4. Outermost object
    obj_match = re.search(r"(\{[\s\S]*\})", text)
    if obj_match:
        try:
            return json.loads(obj_match.group(1))
        except json.JSONDecodeError:
            pass

    raise JSONParseError("Failed to parse JSON from LLM output")


def save_failed_output(
    text: str,
    failed_output_dir: str | None,
    context_id: str | None,
) -> None:
    if not failed_output_dir:
        return
    out_dir = Path(failed_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = context_id or "unknown"
    path = out_dir / f"{suffix}.txt"
    path.write_text(text, encoding="utf-8")
