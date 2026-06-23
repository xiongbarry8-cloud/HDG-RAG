"""Tests for seed entity identification."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.compression.graph_walk_schema import QueryPlan
from src.compression.seed_identifier import SeedIdentifier


def _entities() -> dict[str, dict]:
    return {
        "E_FILM": {"entity_id": "E_FILM", "name": "Inception", "aliases": [], "type": "film"},
        "E_DIR": {
            "entity_id": "E_DIR",
            "name": "Christopher Nolan",
            "aliases": ["Chris Nolan"],
            "type": "person",
        },
        "E_CITY": {"entity_id": "E_CITY", "name": "London", "aliases": [], "type": "location"},
    }


def test_exact_match():
    identifier = SeedIdentifier(_entities())
    plan = QueryPlan(seed_entity_mentions=["Inception"])
    seeds = identifier.identify("Inception 的导演?", plan)
    assert len(seeds) == 1
    assert seeds[0].entity_id == "E_FILM"
    assert seeds[0].match_type == "exact"


def test_case_insensitive_match():
    identifier = SeedIdentifier(_entities())
    plan = QueryPlan(seed_entity_mentions=["inception"])
    seeds = identifier.identify("inception director", plan)
    assert seeds
    assert seeds[0].entity_id == "E_FILM"
    assert seeds[0].match_type == "case_insensitive"


def test_alias_match():
    identifier = SeedIdentifier(_entities())
    plan = QueryPlan(seed_entity_mentions=["Chris Nolan"])
    seeds = identifier.identify("Chris Nolan birthplace", plan)
    assert seeds
    assert seeds[0].entity_id == "E_DIR"
    assert seeds[0].match_type == "alias"


def test_fuzzy_match():
    identifier = SeedIdentifier(_entities())
    plan = QueryPlan(seed_entity_mentions=["Incepton"])
    seeds = identifier.identify("Incepton film", plan)
    assert seeds
    assert seeds[0].entity_id == "E_FILM"
    assert seeds[0].match_type == "fuzzy"


def test_candidate_entity_restriction_prefers_subgraph_then_global():
    identifier = SeedIdentifier(_entities())
    plan = QueryPlan(seed_entity_mentions=["Inception"])
    seeds = identifier.identify(
        "Inception",
        plan,
        candidate_entity_ids={"E_CITY"},
    )
    assert seeds
    assert seeds[0].entity_id == "E_FILM"


def test_no_seed_returns_empty():
    identifier = SeedIdentifier(_entities())
    plan = QueryPlan(seed_entity_mentions=["UnknownEntityXYZ"])
    seeds = identifier.identify("UnknownEntityXYZ question", plan)
    assert seeds == []
