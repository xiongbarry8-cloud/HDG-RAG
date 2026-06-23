"""Bind evidence to entities and relations."""

from __future__ import annotations

from src.schema.chunk import Chunk
from src.schema.entity import Entity
from src.schema.evidence import Evidence
from src.schema.relation import Relation
from src.utils.ids import IdGenerator


class EvidenceBinder:
    def bind(
        self,
        chunks: list[Chunk],
        entities: list[Entity],
        relations: list[Relation],
    ) -> tuple[list[Evidence], list[Chunk]]:
        id_gen = IdGenerator("EV")
        evidences: list[Evidence] = []
        seen: set[tuple[str, str]] = set()

        chunk_map = {c.chunk_id: c for c in chunks}
        entity_chunks: dict[str, list[str]] = {e.entity_id: list(e.source_chunks) for e in entities}

        for rel in relations:
            key = (rel.source_chunks[0] if rel.source_chunks else "", rel.evidence)
            if key in seen:
                continue
            seen.add(key)

            chunk_id = rel.source_chunks[0] if rel.source_chunks else ""
            evidence = Evidence(
                evidence_id=id_gen.next_id(),
                chunk_id=chunk_id,
                text=rel.evidence or rel.description,
                linked_entities=[rel.source, rel.target],
                linked_relations=[rel.edge_id],
            )
            evidences.append(evidence)

            if chunk_id in chunk_map:
                chunk = chunk_map[chunk_id]
                for eid in evidence.linked_entities:
                    if eid not in chunk.linked_entities:
                        chunk.linked_entities.append(eid)
                if rel.edge_id not in chunk.linked_relations:
                    chunk.linked_relations.append(rel.edge_id)

        # also bind entity-only evidence from source chunks
        for entity in entities:
            for chunk_id in entity.source_chunks:
                if chunk_id not in chunk_map:
                    continue
                chunk = chunk_map[chunk_id]
                if entity.entity_id not in chunk.linked_entities:
                    chunk.linked_entities.append(entity.entity_id)

        return evidences, list(chunk_map.values())
