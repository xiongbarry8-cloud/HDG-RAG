"""Tests for path scoring."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.compression.graph_walk_schema import GraphTriple, QueryPlan, ReasoningPath
from src.compression.path_scorer import PathScorer


def _entities() -> dict[str, dict]:
    return {
        "E_FILM": {"name": "Inception", "type": "film", "description": "film"},
        "E_DIR": {"name": "Christopher Nolan", "type": "person", "description": "director"},
        "E_ACTOR": {"name": "Leonardo DiCaprio", "type": "person", "description": "actor"},
        "E_CITY1": {"name": "London", "type": "location", "description": "city"},
        "E_CITY2": {"name": "Los Angeles", "type": "location", "description": "city"},
    }


def _path_director_birthplace() -> ReasoningPath:
    return ReasoningPath(
        path_id="P1",
        triples=[
            GraphTriple(
                edge_id="R1",
                source="E_FILM",
                source_name="Inception",
                predicate="directedBy",
                target="E_DIR",
                target_name="Christopher Nolan",
            ),
            GraphTriple(
                edge_id="R2",
                source="E_DIR",
                source_name="Christopher Nolan",
                predicate="bornIn",
                target="E_CITY1",
                target_name="London",
            ),
        ],
        entity_ids=["E_FILM", "E_DIR", "E_CITY1"],
    )


def _path_actor_birthplace() -> ReasoningPath:
    return ReasoningPath(
        path_id="P2",
        triples=[
            GraphTriple(
                edge_id="R3",
                source="E_FILM",
                source_name="Inception",
                predicate="starredIn",
                target="E_ACTOR",
                target_name="Leonardo DiCaprio",
            ),
            GraphTriple(
                edge_id="R4",
                source="E_ACTOR",
                source_name="Leonardo DiCaprio",
                predicate="bornIn",
                target="E_CITY2",
                target_name="Los Angeles",
            ),
        ],
        entity_ids=["E_FILM", "E_ACTOR", "E_CITY2"],
    )


def _scorer() -> PathScorer:
    plan = QueryPlan(
        question="Where was the director of Inception born?",
        seed_entity_mentions=["Inception"],
        required_relations=["directedBy", "bornIn"],
        target_type="Location",
        expected_hops=2,
    )
    return PathScorer(plan, _entities(), {}, {})


def test_director_path_scores_higher_than_actor_path():
    scorer = _scorer()
    scored = scorer.score_paths([_path_actor_birthplace(), _path_director_birthplace()])
    assert scored[0].path_id == "P1"
    assert scored[0].score > scored[1].score


def test_target_type_location_bonus():
    scorer = _scorer()
    scored = scorer.score_paths([_path_director_birthplace()])
    assert scored[0].score_breakdown["target_type_match"] > 0


def test_relation_synonym_match():
    plan = QueryPlan(
        question="director of Inception",
        required_relations=["director"],
        target_type="Person",
    )
    scorer = PathScorer(plan, _entities(), {}, {})
    path = ReasoningPath(
        path_id="P3",
        triples=[
            GraphTriple(
                edge_id="R1",
                source="E_FILM",
                source_name="Inception",
                predicate="directedBy",
                target="E_DIR",
                target_name="Christopher Nolan",
            )
        ],
        entity_ids=["E_FILM", "E_DIR"],
    )
    scored = scorer.score_paths([path])
    assert scored[0].score_breakdown["relation_match"] > 0


def test_longer_path_penalty_exists():
    scorer = _scorer()
    short_path = ReasoningPath(
        path_id="PS",
        triples=[
            GraphTriple(
                edge_id="R1",
                source="E_FILM",
                source_name="Inception",
                predicate="directedBy",
                target="E_DIR",
                target_name="Christopher Nolan",
            )
        ],
        entity_ids=["E_FILM", "E_DIR"],
    )
    scored = scorer.score_paths([_path_director_birthplace(), short_path])
    long_path = next(p for p in scored if p.path_id == "P1")
    assert "path_length_penalty" in long_path.score_breakdown


def test_score_breakdown_exists():
    scorer = _scorer()
    scored = scorer.score_paths([_path_director_birthplace()])
    assert scored[0].score_breakdown
    assert "relation_match" in scored[0].score_breakdown
