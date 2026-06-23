from __future__ import annotations

from pydantic import BaseModel, Field


class Community(BaseModel):
    community_id: str
    level: int
    title: str = ""
    summary: str = ""
    entity_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)
    parent: str | None = None
    children: list[str] = Field(default_factory=list)
    neighbor_communities: list[str] = Field(default_factory=list)
    is_leaf: bool = False
    size: int = 0
    internal_edge_count: int = 0
    boundary_edge_ids: list[str] = Field(default_factory=list)
    predicates: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class DirectoryCard(BaseModel):
    community_id: str
    level: int
    title: str = ""
    summary: str = ""
    representative_entities: list[str] = Field(default_factory=list)
    representative_relations: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    useful_for: list[str] = Field(default_factory=list)
    parent: str | None = None
    children: list[str] = Field(default_factory=list)
    neighbor_communities: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)
    predicates: list[str] = Field(default_factory=list)
    source_chunks: list[str] = Field(default_factory=list)
    is_leaf: bool = False
    embedding: list[float] | None = None
