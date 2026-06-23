"""Build NetworkX knowledge graph and export artifacts."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from src.schema.chunk import Chunk
from src.schema.entity import Entity
from src.schema.evidence import Evidence
from src.schema.relation import Relation
from src.storage.graph_store import save_graph_graphml, save_graph_json
from src.storage.jsonl_store import write_jsonl


class GraphBuilder:
    def build(
        self,
        entities: list[Entity],
        relations: list[Relation],
    ) -> nx.MultiDiGraph:
        graph = nx.MultiDiGraph()
        for entity in entities:
            graph.add_node(
                entity.entity_id,
                name=entity.name,
                type=entity.type,
                description=entity.description,
                source_chunks=entity.source_chunks,
                aliases=entity.aliases,
                confidence=entity.confidence,
                community_ids=entity.community_ids,
            )
        for rel in relations:
            if rel.source not in graph or rel.target not in graph:
                continue
            graph.add_edge(
                rel.source,
                rel.target,
                key=rel.edge_id,
                edge_id=rel.edge_id,
                predicate=rel.predicate,
                description=rel.description,
                evidence=rel.evidence,
                confidence=rel.confidence,
                source_chunks=rel.source_chunks,
                community_ids=rel.community_ids,
            )
        return graph

    def export(
        self,
        graph: nx.MultiDiGraph,
        entities: list[Entity],
        relations: list[Relation],
        evidences: list[Evidence],
        chunks: list[Chunk],
        output_dir: Path,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_graph_json(graph, output_dir / "kg.json")
        save_graph_graphml(graph, output_dir / "kg.graphml")
        write_jsonl(output_dir / "entities.jsonl", [e.model_dump() for e in entities])
        write_jsonl(output_dir / "relations.jsonl", [r.model_dump() for r in relations])
        write_jsonl(output_dir / "evidences.jsonl", [ev.model_dump() for ev in evidences])
        write_jsonl(output_dir / "chunks.jsonl", [c.model_dump() for c in chunks])
