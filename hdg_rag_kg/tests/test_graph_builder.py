"""Tests for graph builder."""

import sys
from pathlib import Path

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.graph_builder import GraphBuilder
from src.schema.entity import Entity
from src.schema.relation import Relation


def test_graph_builder_nodes_and_edges():
    entities = [
        Entity(entity_id="E_000001", name="Alice", type="Person"),
        Entity(entity_id="E_000002", name="Bob", type="Person"),
    ]
    relations = [
        Relation(
            edge_id="EDGE_000001",
            source="E_000001",
            predicate="knows",
            target="E_000002",
            evidence="Alice knows Bob",
            source_chunks=["CH_000001"],
        )
    ]
    builder = GraphBuilder()
    graph = builder.build(entities, relations)
    assert isinstance(graph, nx.MultiDiGraph)
    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 1
    assert graph.nodes["E_000001"]["name"] == "Alice"
    edges = list(graph.edges(data=True, keys=True))
    assert edges[0][3]["predicate"] == "knows"
