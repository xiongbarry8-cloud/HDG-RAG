"""Text processing helpers."""

from __future__ import annotations

import re


def normalize_whitespace(text: str) -> str:
  return re.sub(r"\s+", " ", text).strip()


def split_paragraphs(text: str) -> list[str]:
  """Split text by blank lines into non-empty paragraphs."""
  parts = re.split(r"\n\s*\n", text.strip())
  paragraphs = [p.strip() for p in parts if p.strip()]
  if not paragraphs and text.strip():
    paragraphs = [text.strip()]
  return paragraphs
