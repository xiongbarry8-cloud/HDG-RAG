from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str
    title: str | None = None
    text: str
    source_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
