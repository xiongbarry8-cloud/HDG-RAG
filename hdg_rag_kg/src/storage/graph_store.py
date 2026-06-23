"""NetworkX graph serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph


def _serialize_attrs(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    g = graph.copy()
    for _, attrs in g.nodes(data=True):
        for k, v in list(attrs.items()):
            if v is None:
                attrs[k] = ""
            elif isinstance(v, (list, dict)):
                attrs[k] = json.dumps(v, ensure_ascii=False)
            elif not isinstance(v, (str, int, float, bool)):
                attrs[k] = str(v)
    for _, _, attrs in g.edges(data=True):
        for k, v in list(attrs.items()):
            if v is None:
                attrs[k] = ""
            elif isinstance(v, (list, dict)):
                attrs[k] = json.dumps(v, ensure_ascii=False)
            elif not isinstance(v, (str, int, float, bool)):
                attrs[k] = str(v)
    return g


def save_graph_json(graph: nx.MultiDiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json_graph.node_link_data(graph, edges="links")
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_graph_json(path: Path) -> nx.MultiDiGraph:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return json_graph.node_link_graph(data, edges="links", directed=True, multigraph=True)


def save_graph_graphml(graph: nx.MultiDiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(_serialize_attrs(graph), path)


def build_directory_index_json(graph: nx.MultiDiGraph) -> dict[str, Any]:
    nodes = []
    for node_id, attrs in graph.nodes(data=True):
        node = {"community_id": node_id}
        node.update(attrs)
        nodes.append(node)

    edges = []
    for source, target, _key, attrs in graph.edges(keys=True, data=True):
        edge = {"source": source, "target": target}
        edge.update(attrs)
        edges.append(edge)

    return {"nodes": nodes, "edges": edges}
