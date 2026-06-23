from __future__ import annotations

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    evidence_id: str
    chunk_id: str
    text: str
    linked_entities: list[str] = Field(default_factory=list)
    linked_relations: list[str] = Field(default_factory=list)
