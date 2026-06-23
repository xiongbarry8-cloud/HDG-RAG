"""Pydantic schemas for directory navigation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class NavigationCandidate(BaseModel):
    community_id: str
    level: int
    title: str = ""
    summary: str = ""
    keywords: list[str] = Field(default_factory=list)
    useful_for: list[str] = Field(default_factory=list)
    representative_entities: list[str] = Field(default_factory=list)
    representative_relations: list[str] = Field(default_factory=list)
    parent: str | None = None
    children: list[str] = Field(default_factory=list)
    neighbor_communities: list[str] = Field(default_factory=list)
    is_leaf: bool = False


class LLMSelection(BaseModel):
    community_id: str
    reason: str
    confidence: float = 0.0


class NavigationDecision(BaseModel):
    selected_communities: list[LLMSelection] = Field(default_factory=list)
    expand_next: bool = True
    missing_information: list[str] = Field(default_factory=list)
    reasoning_summary: str = ""


class NavigationStep(BaseModel):
    step_id: int
    level: int
    current_frontier: list[str]
    available_candidates: list[dict] = Field(default_factory=list)
    llm_selected: list[LLMSelection] = Field(default_factory=list)
    fallback_selected: list[LLMSelection] = Field(default_factory=list)
    fallback_used: bool = False
    next_frontier: list[str] = Field(default_factory=list)


class NavigationTrace(BaseModel):
    question: str
    start_community: str = "COMM_ROOT"
    max_depth: int = 3
    beam_size: int = 3
    steps: list[NavigationStep] = Field(default_factory=list)
    final_candidate_communities: list[str] = Field(default_factory=list)


class CandidateCommunity(BaseModel):
    community_id: str
    level: int
    title: str = ""
    score: float = 0.0
    selection_reason: str = ""
    source_step: int = 0
    is_leaf: bool = False


class CandidateCommunitiesResult(BaseModel):
    question: str
    candidate_communities: list[CandidateCommunity] = Field(default_factory=list)
