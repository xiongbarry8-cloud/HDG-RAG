"""Tests for directory index graph builder."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DirectoryIndexConfig
from src.pipeline.directory_index_builder import DirectoryIndexBuilder
from src.schema.community import Community, DirectoryCard
from src.schema.relation import Relation


def _sample_cards_and_communities() -> tuple[list[DirectoryCard], list[Community], list[Relation]]:
    comm_c1 = Community(
        community_id="COMM_L1_0001",
        level=1,
        title="C1",
        entity_ids=["E_001", "E_002"],
        edge_ids=["EDGE_001"],
        predicates=["methodUses"],
        parent="COMM_ROOT",
        is_leaf=True,
    )
    comm_c2 = Community(
        community_id="COMM_L1_0002",
        level=1,
        title="C2",
        entity_ids=["E_003", "E_004"],
        edge_ids=["EDGE_002"],
        predicates=["methodUses", "evaluates"],
        parent="COMM_ROOT",
        is_leaf=True,
    )
    comm_root = Community(
        community_id="COMM_ROOT",
        level=0,
        title="Root",
        entity_ids=["E_001", "E_002", "E_003", "E_004"],
        edge_ids=["EDGE_001", "EDGE_002"],
        predicates=["methodUses", "evaluates"],
        children=["COMM_L1_0001", "COMM_L1_0002"],
        is_leaf=False,
    )
    communities = [comm_root, comm_c1, comm_c2]

    cards = [
        DirectoryCard(
            community_id=c.community_id,
            level=c.level,
            title=c.title,
            parent=c.parent,
            children=list(c.children),
            entity_ids=list(c.entity_ids),
            edge_ids=list(c.edge_ids),
            predicates=list(c.predicates),
            keywords=list(c.predicates),
            is_leaf=c.is_leaf,
            embedding=[1.0, 0.0] if c.community_id == "COMM_L1_0001" else [0.0, 1.0],
        )
        for c in communities
    ]

    relations = [
        Relation(
            edge_id="EDGE_X",
            source="E_002",
            predicate="links",
            target="E_003",
            evidence="cross",
            source_chunks=["CH_1"],
        ),
        Relation(
            edge_id="EDGE_001",
            source="E_001",
            predicate="methodUses",
            target="E_002",
            evidence="internal1",
            source_chunks=["CH_1"],
        ),
        Relation(
            edge_id="EDGE_002",
            source="E_003",
            predicate="evaluates",
            target="E_004",
            evidence="internal2",
            source_chunks=["CH_2"],
        ),
    ]
    return cards, communities, relations


def _edge_types(graph) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _, _, data in graph.edges(data=True):
        et = data.get("edge_type", "unknown")
        counts[et] = counts.get(et, 0) + 1
    return counts


def test_cross_community_edge_present():
    cards, communities, relations = _sample_cards_and_communities()
    builder = DirectoryIndexBuilder(DirectoryIndexConfig(add_cross_community_edges=True))
    graph = builder.build(cards, communities, relations)
    types = _edge_types(graph)
    assert types.get("cross_community_edge", 0) > 0
    for _, _, data in graph.edges(data=True):
        if data.get("edge_type") == "cross_community_edge":
            assert data.get("weight", 0) > 0


def test_predicate_overlap_edge_present():
    cards, communities, relations = _sample_cards_and_communities()
    builder = DirectoryIndexBuilder(
        DirectoryIndexConfig(predicate_overlap_threshold=0.2, add_cross_community_edges=False)
    )
    graph = builder.build(cards, communities, relations)
    types = _edge_types(graph)
    assert types.get("predicate_overlap", 0) > 0


def test_directory_card_hierarchy_fields():
    cards, communities, relations = _sample_cards_and_communities()
    comm_map = {c.community_id: c for c in communities}
    builder = DirectoryIndexBuilder()
    graph = builder.build(cards, communities, relations)

    assert graph.has_node("COMM_ROOT")
    root_card = next(c for c in cards if c.community_id == "COMM_ROOT")
    assert root_card.children == comm_map["COMM_ROOT"].children
    leaf = next(c for c in cards if c.community_id == "COMM_L1_0001")
    assert leaf.is_leaf is True
    assert leaf.children == []

    types = _edge_types(graph)
    assert types.get("parent_child", 0) >= 2
