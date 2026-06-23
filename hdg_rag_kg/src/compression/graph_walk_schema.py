"""Pydantic schemas for graph-walk compression."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    question: str = ""
    question_type: str = "unknown"
    seed_entity_mentions: list[str] = Field(default_factory=list)
    required_relations: list[str] = Field(default_factory=list)
    target_type: str = ""
    expected_hops: int = 2


class SeedEntity(BaseModel):
    entity_id: str
    name: str
    match_type: str
    score: float = 0.0


class GraphTriple(BaseModel):
    edge_id: str
    source: str
    source_name: str
    predicate: str
    target: str
    target_name: str
    score: float = 0.0
    evidence_ids: list[str] = Field(default_factory=list)
    source_chunks: list[str] = Field(default_factory=list)
    community_ids: list[str] = Field(default_factory=list)


class ReasoningPath(BaseModel):
    path_id: str
    triples: list[GraphTriple] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    score: float = 0.0
    selected: bool = False
    score_breakdown: dict = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    evidence_id: str
    chunk_id: str
    text: str
    linked_entities: list[str] = Field(default_factory=list)
    linked_relations: list[str] = Field(default_factory=list)


class CompressedContext(BaseModel):
    question: str
    query_plan: QueryPlan
    candidate_communities: list[str] = Field(default_factory=list)
    seed_entities: list[SeedEntity] = Field(default_factory=list)
    reasoning_triples: list[GraphTriple] = Field(default_factory=list)
    key_entities: list[dict] = Field(default_factory=list)
    evidence_chunks: list[EvidenceItem] = Field(default_factory=list)
    candidate_paths: list[ReasoningPath] = Field(default_factory=list)
    token_budget: int = 4000
    estimated_tokens: int = 0
    fallback_used: bool = False


class GraphWalkTrace(BaseModel):
    question: str
    query_plan: QueryPlan
    candidate_communities: list[str] = Field(default_factory=list)
    candidate_subgraph: dict = Field(default_factory=dict)
    seed_entities: list[SeedEntity] = Field(default_factory=list)
    bfs: dict = Field(default_factory=dict)
    scored_paths: list[dict] = Field(default_factory=list)
    selected_paths: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    errors: list[str] = Field(default_factory=list)
