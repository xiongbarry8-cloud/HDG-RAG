"""Load KG artifacts for graph-walk compression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from src.storage.graph_store import load_graph_json
from src.storage.jsonl_store import read_jsonl


def _keyed(records: list[dict[str, Any]], id_field: str) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        key = record.get(id_field)
        if key:
            result[str(key)] = record
    return result


def load_entities(path: str | Path) -> dict[str, dict]:
    return _keyed(read_jsonl(Path(path)), "entity_id")


def load_relations(path: str | Path) -> dict[str, dict]:
    return _keyed(read_jsonl(Path(path)), "edge_id")


def load_evidences(path: str | Path) -> dict[str, dict]:
    return _keyed(read_jsonl(Path(path)), "evidence_id")


def load_chunks(path: str | Path) -> dict[str, dict]:
    return _keyed(read_jsonl(Path(path)), "chunk_id")


def load_communities(path: str | Path) -> dict[str, dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        items = data.get("communities", [])
    else:
        items = data
    keyed: dict[str, dict] = {}
    for item in items or []:
        if isinstance(item, dict) and item.get("community_id"):
            keyed[str(item["community_id"])] = item
    return keyed


def load_directory_cards(path: str | Path) -> dict[str, dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    keyed: dict[str, dict] = {}
    for item in data or []:
        if isinstance(item, dict) and item.get("community_id"):
            keyed[str(item["community_id"])] = item
    return keyed


def load_candidate_communities(path: str | Path) -> tuple[str, list[str]]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    question = str(data.get("question", ""))
    ids: list[str] = []
    for item in data.get("candidate_communities", []):
        if isinstance(item, dict) and item.get("community_id"):
            ids.append(str(item["community_id"]))
        elif isinstance(item, str):
            ids.append(item)
    return question, ids


def _list_field(record: dict, field: str) -> list:
    value = record.get(field, [])
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            return [value]
    if isinstance(value, list):
        return value
    return []


def build_networkx_graph(
    entities: dict[str, dict],
    relations: dict[str, dict],
) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for entity_id, entity in entities.items():
        graph.add_node(
            entity_id,
            name=entity.get("name", entity_id),
            type=entity.get("type", ""),
            description=entity.get("description", ""),
            aliases=_list_field(entity, "aliases"),
            source_chunks=_list_field(entity, "source_chunks"),
            confidence=entity.get("confidence", 0.0),
            community_ids=_list_field(entity, "community_ids"),
        )

    for edge_id, relation in relations.items():
        source = relation.get("source")
        target = relation.get("target")
        if not source or not target:
            continue
        if source not in graph:
            graph.add_node(source, name=source)
        if target not in graph:
            graph.add_node(target, name=target)
        graph.add_edge(
            source,
            target,
            key=edge_id,
            edge_id=edge_id,
            predicate=relation.get("predicate", ""),
            description=relation.get("description", ""),
            evidence=relation.get("evidence", ""),
            confidence=relation.get("confidence", 0.0),
            source_chunks=_list_field(relation, "source_chunks"),
            community_ids=_list_field(relation, "community_ids"),
            evidence_ids=_list_field(relation, "evidence_ids"),
        )
    return graph


def load_kg_graph(kg_path: str | Path) -> nx.MultiDiGraph:
    return load_graph_json(Path(kg_path))
