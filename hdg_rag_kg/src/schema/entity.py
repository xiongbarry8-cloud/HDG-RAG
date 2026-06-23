from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    PERSON = "Person"
    ORGANIZATION = "Organization"
    LOCATION = "Location"
    EVENT = "Event"
    PAPER = "Paper"
    METHOD = "Method"
    MODEL = "Model"
    DATASET = "Dataset"
    METRIC = "Metric"
    TASK = "Task"
    CONCEPT = "Concept"
    SYSTEM = "System"
    TOOL = "Tool"
    ALGORITHM = "Algorithm"
    DOMAIN_SPECIFIC = "DomainSpecificEntity"
    OTHER = "Other"


class EntityCandidate(BaseModel):
    chunk_id: str
    name: str
    type: str
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    evidence: str = ""
    confidence: float = 0.0


class Entity(BaseModel):
    entity_id: str
    name: str
    type: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    source_chunks: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    community_ids: list[str] = Field(default_factory=list)
