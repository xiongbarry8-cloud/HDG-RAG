"""Tests for compressed context assembly."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.compression.context_assembler import ContextAssembler
from src.compression.graph_walk_schema import (
    GraphTriple,
    QueryPlan,
    ReasoningPath,
    SeedEntity,
)


def _config(token_budget: int = 4000) -> dict:
    return {
        "graph_walk": {
            "token_budget": token_budget,
            "min_path_score": 0.2,
            "top_k_paths": 5,
            "include_distractor_paths": False,
        }
    }


def _entities() -> dict[str, dict]:
    return {
        "E1": {"name": "Inception", "type": "film", "description": "film"},
        "E2": {"name": "Christopher Nolan", "type": "person", "description": "director"},
        "E3": {"name": "London", "type": "location", "description": "city"},
    }


def _scored_paths() -> list[ReasoningPath]:
    return [
        ReasoningPath(
            path_id="P1",
            score=0.9,
            triples=[
                GraphTriple(
                    edge_id="R1",
                    source="E1",
                    source_name="Inception",
                    predicate="directedBy",
                    target="E2",
                    target_name="Christopher Nolan",
                    evidence_ids=["EV1"],
                ),
                GraphTriple(
                    edge_id="R2",
                    source="E2",
                    source_name="Christopher Nolan",
                    predicate="bornIn",
                    target="E3",
                    target_name="London",
                    evidence_ids=["EV2"],
                ),
            ],
            entity_ids=["E1", "E2", "E3"],
        )
    ]


def test_selected_paths_generate_reasoning_triples():
    assembler = ContextAssembler(_entities(), {}, {}, _config())
    result = assembler.assemble(
        "question",
        QueryPlan(question="question"),
        ["COMM1"],
        [SeedEntity(entity_id="E1", name="Inception", match_type="exact", score=1.0)],
        _scored_paths(),
    )
    assert len(result.reasoning_triples) == 2
    assert {t.edge_id for t in result.reasoning_triples} == {"R1", "R2"}


def test_key_entities_deduped():
    assembler = ContextAssembler(_entities(), {}, {}, _config())
    result = assembler.assemble(
        "question",
        QueryPlan(question="question"),
        ["COMM1"],
        [],
        _scored_paths(),
    )
    ids = [e["entity_id"] for e in result.key_entities]
    assert len(ids) == len(set(ids))


def test_evidence_chunks_deduped():
    evidences = {
        "EV1": {
            "evidence_id": "EV1",
            "chunk_id": "CH1",
            "text": "Inception directed by Nolan",
            "linked_relations": ["R1"],
        },
        "EV2": {
            "evidence_id": "EV2",
            "chunk_id": "CH2",
            "text": "Nolan born in London",
            "linked_relations": ["R2"],
        },
    }
    assembler = ContextAssembler(_entities(), evidences, {}, _config())
    result = assembler.assemble(
        "question",
        QueryPlan(question="question"),
        ["COMM1"],
        [],
        _scored_paths(),
    )
    assert len(result.evidence_chunks) == 2
    assert len({e.evidence_id for e in result.evidence_chunks}) == 2


def test_token_budget_truncation():
    evidences = {
        "EV1": {
            "evidence_id": "EV1",
            "chunk_id": "CH1",
            "text": "x" * 1000,
            "linked_relations": ["R1"],
        }
    }
    assembler = ContextAssembler(_entities(), evidences, {}, _config(token_budget=50))
    result = assembler.assemble(
        "question",
        QueryPlan(question="question"),
        ["COMM1"],
        [],
        _scored_paths(),
    )
    assert result.estimated_tokens <= 50


def test_fallback_context_generation():
    directory_cards = {
        "COMM1": {
            "community_id": "COMM1",
            "entity_ids": ["E1"],
            "edge_ids": ["R1"],
        }
    }
    relations = {
        "R1": {
            "edge_id": "R1",
            "source": "E1",
            "target": "E2",
            "predicate": "directedBy",
            "source_chunks": ["CH1"],
        }
    }
    assembler = ContextAssembler(_entities(), {}, {}, _config())
    result = assembler.assemble(
        "question",
        QueryPlan(question="question"),
        ["COMM1"],
        [],
        [],
        directory_cards=directory_cards,
        relations=relations,
        fallback_used=True,
    )
    assert result.fallback_used is True
    assert result.reasoning_triples
