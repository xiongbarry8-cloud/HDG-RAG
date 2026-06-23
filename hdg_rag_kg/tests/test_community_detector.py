"""Tests for community detection."""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CommunityConfig
from src.pipeline.community_detector import ROOT_ID, CommunityDetector
from src.schema.entity import Entity
from src.schema.relation import Relation


def _build_chain_graph() -> tuple[nx.MultiDiGraph, list[Entity], list[Relation]]:
    """A1-A2-A3, B1-B2-B3, C1-C2-C3 with bridges A3-B1 and B3-C1."""
    graph = nx.MultiDiGraph()
    entities: list[Entity] = []
    relations: list[Relation] = []
    names = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"]

    for i, name in enumerate(names, start=1):
        eid = f"E_{i:03d}"
        entities.append(Entity(entity_id=eid, name=name, type="Node"))
        graph.add_node(eid, name=name)

    pairs = [(1, 2), (2, 3), (4, 5), (5, 6), (7, 8), (8, 9), (3, 4), (6, 7)]
    for idx, (s, t) in enumerate(pairs, start=1):
        sid, tid = f"E_{s:03d}", f"E_{t:03d}"
        edge_id = f"EDGE_{idx:03d}"
        relations.append(
            Relation(
                edge_id=edge_id,
                source=sid,
                predicate="connected",
                target=tid,
                evidence=f"{names[s-1]} connected to {names[t-1]}",
                source_chunks=["CH_000001"],
            )
        )
        graph.add_edge(sid, tid, key=edge_id, predicate="connected")

    return graph, entities, relations


def test_recursive_community_hierarchy():
    graph, entities, relations = _build_chain_graph()
    config = CommunityConfig(
        algorithm="recursive_greedy_modularity",
        max_depth=3,
        min_community_size=3,
        min_split_size=6,
        min_modularity_gain=0.01,
        include_root=True,
        assign_singletons_to_parent=True,
    )
    detector = CommunityDetector(config)
    communities, entities_out, _ = detector.detect(graph, entities, relations)

    comm_map = {c.community_id: c for c in communities}
    assert ROOT_ID in comm_map
    assert comm_map[ROOT_ID].level == 0
    assert len(comm_map[ROOT_ID].entity_ids) == 9

    level1 = [c for c in communities if c.level == 1]
    assert len(level1) >= 1

    for comm in communities:
        assert comm.size == len(comm.entity_ids)
        assert comm.entity_ids
        if comm.parent:
            assert comm.parent in comm_map
            assert comm.community_id in comm_map[comm.parent].children
        if comm.is_leaf:
            assert comm.children == []

    assert any(e.community_ids for e in entities_out)


def test_greedy_modularity_baseline_still_works():
    graph, entities, relations = _build_chain_graph()
    config = CommunityConfig(
        algorithm="greedy_modularity",
        min_community_size=3,
        include_root=True,
    )
    detector = CommunityDetector(config)
    communities, _, _ = detector.detect(graph, entities, relations)

    assert any(c.community_id == ROOT_ID for c in communities)
    assert any(c.level == 1 for c in communities)
    for comm in communities:
        assert comm.size >= 0
        assert "algorithm" in comm.metadata or comm.community_id == ROOT_ID


def test_neighbor_rules_include_sibling_and_cross_edge():
    graph, entities, relations = _build_chain_graph()
    config = CommunityConfig(
        algorithm="recursive_greedy_modularity",
        max_depth=2,
        min_community_size=3,
        min_split_size=6,
        min_modularity_gain=0.01,
    )
    detector = CommunityDetector(config)
    communities, _, _ = detector.detect(graph, entities, relations)

    level1 = [c for c in communities if c.level == 1]
    if len(level1) >= 2:
        c1, c2 = level1[0], level1[1]
        assert c2.community_id in c1.neighbor_communities or c1.community_id in c2.neighbor_communities

    for comm in communities:
        assert comm.predicates is not None
        assert comm.internal_edge_count == len(comm.edge_ids)
