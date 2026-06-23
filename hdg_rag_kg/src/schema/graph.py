from __future__ import annotations

from pydantic import BaseModel, Field


class PipelineReport(BaseModel):
    num_documents: int = 0
    num_chunks: int = 0
    num_raw_entities: int = 0
    num_entities_after_resolution: int = 0
    num_raw_relations: int = 0
    num_relations_after_resolution: int = 0
    num_evidences: int = 0
    num_communities: int = 0
    num_directory_cards: int = 0
    num_communities_total: int = 0
    num_communities_by_level: dict[str, int] = Field(default_factory=dict)
    num_leaf_communities: int = 0
    max_community_depth: int = 0
    community_algorithm: str = ""
    llm_mode: str = ""
    errors: list[dict] = Field(default_factory=list)
