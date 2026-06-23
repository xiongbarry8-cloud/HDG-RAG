from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    position: dict[str, Any] = Field(default_factory=dict)
    linked_entities: list[str] = Field(default_factory=list)
    linked_relations: list[str] = Field(default_factory=list)
