"""Tests for BFS path finder."""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.compression.graph_walk_schema import SeedEntity
from src.compression.path_finder import PathFinder


def _inception_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    nodes = {
        "E_FILM": {"name": "Inception"},
        "E_DIR": {"name": "Christopher Nolan"},
        "E_ACTOR": {"name": "Leonardo DiCaprio"},
        "E_CITY1": {"name": "London"},
        "E_CITY2": {"name": "Los Angeles"},
    }
    for nid, attrs in nodes.items():
        graph.add_node(nid, **attrs)

    edges = [
        ("E_FILM", "E_DIR", "R1", "directedBy"),
        ("E_DIR", "E_CITY1", "R2", "bornIn"),
        ("E_FILM", "E_ACTOR", "R3", "starredIn"),
        ("E_ACTOR", "E_CITY2", "R4", "bornIn"),
    ]
    for source, target, edge_id, predicate in edges:
        graph.add_edge(
            source,
            target,
            key=edge_id,
            edge_id=edge_id,
            predicate=predicate,
            evidence_ids=[],
            source_chunks=[],
            community_ids=[],
        )
    return graph


def test_find_one_and_two_hop_paths():
    finder = PathFinder(_inception_graph(), {"max_depth": 3, "max_fanout": 10})
    seeds = [SeedEntity(entity_id="E_FILM", name="Inception", match_type="exact", score=1.0)]
    paths = finder.find_paths(seeds)
    hop_counts = {len(p.triples) for p in paths}
    assert 1 in hop_counts
    assert 2 in hop_counts


def test_no_cycles_in_paths():
    graph = _inception_graph()
    graph.add_edge("E_DIR", "E_FILM", key="R5", edge_id="R5", predicate="directed")
    finder = PathFinder(graph, {"max_depth": 4, "max_fanout": 10})
    seeds = [SeedEntity(entity_id="E_FILM", name="Inception", match_type="exact", score=1.0)]
    paths = finder.find_paths(seeds)
    for path in paths:
        assert len(path.entity_ids) == len(set(path.entity_ids))


def test_max_depth_effective():
    finder = PathFinder(_inception_graph(), {"max_depth": 1, "max_fanout": 10})
    seeds = [SeedEntity(entity_id="E_FILM", name="Inception", match_type="exact", score=1.0)]
    paths = finder.find_paths(seeds)
    assert paths
    assert all(len(p.triples) <= 1 for p in paths)


def test_max_fanout_effective():
    graph = nx.MultiDiGraph()
    graph.add_node("E0", name="Root")
    for i in range(5):
        nid = f"E{i + 1}"
        graph.add_node(nid, name=nid)
        graph.add_edge(
            "E0",
            nid,
            key=f"R{i}",
            edge_id=f"R{i}",
            predicate="rel",
            evidence_ids=[],
            source_chunks=[],
            community_ids=[],
        )
    finder = PathFinder(graph, {"max_depth": 1, "max_fanout": 2})
    seeds = [SeedEntity(entity_id="E0", name="Root", match_type="exact", score=1.0)]
    paths = finder.find_paths(seeds)
    assert len(paths) <= 2


def test_multidigraph_multi_edge_support():
    graph = nx.MultiDiGraph()
    graph.add_node("A", name="A")
    graph.add_node("B", name="B")
    graph.add_edge("A", "B", key="R1", edge_id="R1", predicate="p1", evidence_ids=[], source_chunks=[], community_ids=[])
    graph.add_edge("A", "B", key="R2", edge_id="R2", predicate="p2", evidence_ids=[], source_chunks=[], community_ids=[])
    finder = PathFinder(graph, {"max_depth": 1, "max_fanout": 10})
    seeds = [SeedEntity(entity_id="A", name="A", match_type="exact", score=1.0)]
    paths = finder.find_paths(seeds)
    predicates = {p.triples[0].predicate for p in paths if len(p.triples) == 1}
    assert predicates == {"p1", "p2"}
