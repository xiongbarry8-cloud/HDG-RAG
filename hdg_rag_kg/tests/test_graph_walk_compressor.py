"""Integration tests for graph-walk compressor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.compression.graph_walk_compressor import GraphWalkCompressor


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_minimal_input(tmp_path: Path, *, with_seed: bool = True) -> None:
    entities = [
        {"entity_id": "E_FILM", "name": "Inception", "type": "film", "aliases": [], "description": "film"},
        {"entity_id": "E_DIR", "name": "Christopher Nolan", "type": "person", "aliases": [], "description": "director"},
        {"entity_id": "E_ACTOR", "name": "Leonardo DiCaprio", "type": "person", "aliases": [], "description": "actor"},
        {"entity_id": "E_CITY1", "name": "London", "type": "location", "aliases": [], "description": "city"},
        {"entity_id": "E_CITY2", "name": "Los Angeles", "type": "location", "aliases": [], "description": "city"},
    ]
    relations = [
        {
            "edge_id": "R1",
            "source": "E_FILM",
            "predicate": "directedBy",
            "target": "E_DIR",
            "source_chunks": ["CH1"],
            "community_ids": ["COMM1"],
        },
        {
            "edge_id": "R2",
            "source": "E_DIR",
            "predicate": "bornIn",
            "target": "E_CITY1",
            "source_chunks": ["CH2"],
            "community_ids": ["COMM2"],
        },
        {
            "edge_id": "R3",
            "source": "E_FILM",
            "predicate": "starredIn",
            "target": "E_ACTOR",
            "source_chunks": ["CH1"],
            "community_ids": ["COMM1"],
        },
        {
            "edge_id": "R4",
            "source": "E_ACTOR",
            "predicate": "bornIn",
            "target": "E_CITY2",
            "source_chunks": ["CH3"],
            "community_ids": ["COMM1"],
        },
    ]
    evidences = [
        {
            "evidence_id": "EV1",
            "chunk_id": "CH1",
            "text": "Inception directed by Christopher Nolan",
            "linked_entities": ["E_FILM", "E_DIR"],
            "linked_relations": ["R1"],
        },
        {
            "evidence_id": "EV2",
            "chunk_id": "CH2",
            "text": "Christopher Nolan was born in London",
            "linked_entities": ["E_DIR", "E_CITY1"],
            "linked_relations": ["R2"],
        },
    ]
    chunks = [
        {"chunk_id": "CH1", "doc_id": "D1", "text": "Inception directed by Christopher Nolan"},
        {"chunk_id": "CH2", "doc_id": "D1", "text": "Christopher Nolan was born in London"},
        {"chunk_id": "CH3", "doc_id": "D1", "text": "Leonardo DiCaprio born in Los Angeles"},
    ]
    communities = [
        {
            "community_id": "COMM1",
            "level": 1,
            "entity_ids": ["E_FILM", "E_DIR", "E_ACTOR", "E_CITY2"],
            "edge_ids": ["R1", "R3", "R4"],
            "neighbor_communities": ["COMM2"],
        },
        {
            "community_id": "COMM2",
            "level": 1,
            "entity_ids": ["E_DIR", "E_CITY1"],
            "edge_ids": ["R2"],
            "neighbor_communities": ["COMM1"],
        },
    ]
    directory_cards = [
        {
            "community_id": "COMM1",
            "title": "Films",
            "entity_ids": ["E_FILM", "E_DIR", "E_ACTOR"],
            "edge_ids": ["R1", "R3"],
        },
        {
            "community_id": "COMM2",
            "title": "Birthplaces",
            "entity_ids": ["E_DIR", "E_CITY1"],
            "edge_ids": ["R2"],
        },
    ]

    _write_jsonl(tmp_path / "entities.jsonl", entities)
    _write_jsonl(tmp_path / "relations.jsonl", relations)
    _write_jsonl(tmp_path / "evidences.jsonl", evidences)
    _write_jsonl(tmp_path / "chunks.jsonl", chunks)
    (tmp_path / "communities.json").write_text(
        json.dumps(communities, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (tmp_path / "directory_cards.json").write_text(
        json.dumps(directory_cards, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    question = "Where was the director of Inception born?"
    mentions = ["Inception"] if with_seed else []
    (tmp_path / "candidate_communities.json").write_text(
        json.dumps(
            {
                "question": question,
                "candidate_communities": [
                    {"community_id": "COMM1", "level": 1, "title": "Films", "score": 0.9, "source_step": 0},
                    {"community_id": "COMM2", "level": 1, "title": "Birthplaces", "score": 0.8, "source_step": 0},
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _compression_config() -> dict:
    return {
        "graph_walk": {
            "max_depth": 3,
            "max_fanout": 10,
            "top_k_paths": 10,
            "min_path_score": 0.1,
            "token_budget": 4000,
            "fallback_to_community_context": True,
            "include_neighbor_communities": True,
            "neighbor_top_k": 5,
        },
        "query_analysis": {"use_llm": False, "default_expected_hops": 2},
        "scoring": {},
    }


def test_run_outputs_compressed_context(tmp_path):
    _build_minimal_input(tmp_path)
    compressor = GraphWalkCompressor(None, _compression_config())
    compressed, trace = compressor.run(
        "Where was the director of Inception born?",
        str(tmp_path),
        str(tmp_path),
    )
    assert compressed.question
    assert compressed.reasoning_triples
    assert compressed.key_entities
    assert trace.scored_paths


def test_run_saves_output_files(tmp_path):
    _build_minimal_input(tmp_path)
    compressor = GraphWalkCompressor(None, _compression_config())
    compressor.run("Where was the director of Inception born?", str(tmp_path), str(tmp_path))
    assert (tmp_path / "compressed_context.json").exists()
    assert (tmp_path / "graph_walk_trace.json").exists()


def test_director_path_preferred(tmp_path):
    _build_minimal_input(tmp_path)
    compressor = GraphWalkCompressor(None, _compression_config())
    compressed, trace = compressor.run(
        "Where was the director of Inception born?",
        str(tmp_path),
        str(tmp_path),
    )
    assert trace.scored_paths
    assert trace.scored_paths[0]["path_text"].count("bornIn") >= 1
    top = trace.scored_paths[0]["path_text"]
    assert "Christopher Nolan" in top
    assert "London" in top


def test_no_seed_fallback(tmp_path):
    _build_minimal_input(tmp_path, with_seed=False)
    (tmp_path / "candidate_communities.json").write_text(
        json.dumps(
            {
                "question": "Unknown question without entities",
                "candidate_communities": [
                    {"community_id": "COMM1", "level": 1, "title": "Films", "score": 0.5, "source_step": 0}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    compressor = GraphWalkCompressor(None, _compression_config())
    compressed, trace = compressor.run(
        "Unknown question without entities",
        str(tmp_path),
        str(tmp_path),
    )
    assert trace.fallback_used
    assert compressed.reasoning_triples or compressed.key_entities


def test_missing_optional_fields_do_not_crash(tmp_path):
    _build_minimal_input(tmp_path)
    relations = []
    with (tmp_path / "relations.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rel = json.loads(line)
            rel.pop("source_chunks", None)
            rel.pop("community_ids", None)
            relations.append(rel)
    _write_jsonl(tmp_path / "relations.jsonl", relations)

    compressor = GraphWalkCompressor(None, _compression_config())
    compressed, _ = compressor.run(
        "Where was the director of Inception born?",
        str(tmp_path),
        str(tmp_path),
    )
    assert compressed is not None
