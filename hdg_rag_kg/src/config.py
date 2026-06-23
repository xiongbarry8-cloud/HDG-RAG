"""Configuration loading with environment variable substitution."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ChunkingConfig(BaseModel):
    chunk_size: int = 800
    overlap: int = 100


class LLMConfig(BaseModel):
    mode: str = "local"
    temperature: float = 0.0
    max_tokens: int = 2048


class LLMEndpointConfig(BaseModel):
    base_url: str
    api_key: str
    model: str


class EntityExtractionConfig(BaseModel):
    batch_size: int = 1
    save_every: int = 1


class RelationExtractionConfig(BaseModel):
    batch_size: int = 1
    save_every: int = 1


class EntityResolutionConfig(BaseModel):
    enable_llm_resolution: bool = False
    fuzzy_threshold: float = 0.9


class CommunityConfig(BaseModel):
    algorithm: str = "recursive_greedy_modularity"
    max_depth: int = 3
    min_community_size: int = 5
    min_split_size: int = 10
    min_modularity_gain: float = 0.01
    include_root: bool = True
    assign_singletons_to_parent: bool = True
    predicate_neighbor_threshold: float = 0.2


class DirectoryIndexConfig(BaseModel):
    entity_overlap_threshold: float = 0.3
    predicate_overlap_threshold: float = 0.2
    keyword_overlap_threshold: float = 0.2
    embedding_similarity_threshold: float = 0.5
    add_cross_community_edges: bool = True
    add_sibling_edges: bool = True


class NavigationConfig(BaseModel):
    start_community: str = "COMM_ROOT"
    max_depth: int = 3
    beam_size: int = 3
    max_candidates_per_step: int = 20
    min_confidence: float = 0.3
    include_neighbors: bool = True
    neighbor_top_k: int = 5
    fallback_enabled: bool = True
    fallback_method: str = "keyword_tfidf"
    save_trace: bool = True
    stop_when_leaf: bool = True
    allow_intermediate_candidates: bool = True
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048


class CompressionGraphWalkConfig(BaseModel):
    max_depth: int = 3
    max_fanout: int = 10
    top_k_paths: int = 20
    min_path_score: float = 0.2
    token_budget: int = 4000
    include_distractor_paths: bool = False
    max_distractor_paths: int = 3
    include_neighbor_communities: bool = True
    neighbor_top_k: int = 5
    cooccurrence_expansion_enabled: bool = True
    max_cooccurrence_entities: int = 20
    min_cooccurrence_score: float = 0.3
    fallback_to_community_context: bool = True


class CompressionQueryAnalysisConfig(BaseModel):
    use_llm: bool = True
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    default_expected_hops: int = 2


class CompressionScoringConfig(BaseModel):
    relation_match_weight: float = 0.35
    node_relevance_weight: float = 0.20
    evidence_relevance_weight: float = 0.20
    community_relevance_weight: float = 0.10
    target_type_match_weight: float = 0.10
    path_length_penalty_weight: float = 0.05
    hub_penalty_weight: float = 0.05


class CompressionConfig(BaseModel):
    graph_walk: CompressionGraphWalkConfig = Field(default_factory=CompressionGraphWalkConfig)
    query_analysis: CompressionQueryAnalysisConfig = Field(
        default_factory=CompressionQueryAnalysisConfig
    )
    scoring: CompressionScoringConfig = Field(default_factory=CompressionScoringConfig)


class DirectoryCardConfig(BaseModel):
    top_k_entities: int = 10
    top_k_relations: int = 10
    max_evidence_snippets: int = 10


class StorageConfig(BaseModel):
    save_intermediate: bool = True


class AppConfig(BaseModel):
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    local_llm: LLMEndpointConfig = Field(
        default_factory=lambda: LLMEndpointConfig(
            base_url="http://localhost:8000/v1",
            api_key="EMPTY",
            model="qwen-8b",
        )
    )
    api_llm: LLMEndpointConfig = Field(
        default_factory=lambda: LLMEndpointConfig(
            base_url="https://api.openai.com/v1",
            api_key="",
            model="gpt-4o-mini",
        )
    )
    entity_extraction: EntityExtractionConfig = Field(default_factory=EntityExtractionConfig)
    relation_extraction: RelationExtractionConfig = Field(default_factory=RelationExtractionConfig)
    entity_resolution: EntityResolutionConfig = Field(default_factory=EntityResolutionConfig)
    community: CommunityConfig = Field(default_factory=CommunityConfig)
    directory_card: DirectoryCardConfig = Field(default_factory=DirectoryCardConfig)
    directory_index: DirectoryIndexConfig = Field(default_factory=DirectoryIndexConfig)
    navigation: NavigationConfig = Field(default_factory=NavigationConfig)
    compression: CompressionConfig = Field(default_factory=CompressionConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _substitute_env(value: Any) -> Any:
    if isinstance(value, str):
        def replacer(match: re.Match[str]) -> str:
            return os.getenv(match.group(1), "")

        return _ENV_PATTERN.sub(replacer, value)
    if isinstance(value, dict):
        return {k: _substitute_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env(v) for v in value]
    return value


def load_config(config_path: str | Path | None = None) -> AppConfig:
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")

    if config_path is None:
        config_path = project_root / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    raw = _substitute_env(raw or {})
    return AppConfig.model_validate(raw)
