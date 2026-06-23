"""Prompt templates."""

from .community_card_generation import build_community_card_prompt
from .entity_extraction import build_entity_extraction_prompt
from .entity_resolution import build_entity_resolution_prompt
from .relation_extraction import build_relation_extraction_prompt

__all__ = [
    "build_entity_extraction_prompt",
    "build_relation_extraction_prompt",
    "build_entity_resolution_prompt",
    "build_community_card_prompt",
]
