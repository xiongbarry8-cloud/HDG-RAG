from __future__ import annotations

from pydantic import BaseModel, Field


class RelationCandidate(BaseModel):
    chunk_id: str
    subject: str
    predicate: str
    object: str
    description: str = ""
    evidence: str = ""
    confidence: float = 0.0


class Relation(BaseModel):
    edge_id: str
    source: str
    predicate: str
    target: str
    description: str = ""
    evidence: str = ""
    confidence: float = 0.0
    source_chunks: list[str] = Field(default_factory=list)
    community_ids: list[str] = Field(default_factory=list)
