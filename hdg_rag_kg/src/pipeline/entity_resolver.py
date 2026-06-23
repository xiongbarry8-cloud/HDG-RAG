"""Rule-based entity resolution with optional LLM interface."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher

from src.config import EntityResolutionConfig
from src.llm.base import BaseLLMClient
from src.schema.entity import Entity, EntityCandidate
from src.schema.relation import Relation, RelationCandidate
from src.utils.ids import IdGenerator


class LLMEntityResolver:
    """Reserved for LLM-based entity resolution."""

    def __init__(self, llm_client: BaseLLMClient) -> None:
        self.llm = llm_client

    def resolve(self, entities: list[Entity]) -> list[Entity]:
        raise NotImplementedError("LLM entity resolution is not enabled in MVP")


class EntityResolver:
    def __init__(self, config: EntityResolutionConfig, llm_client: BaseLLMClient | None = None) -> None:
        self.config = config
        self.llm_resolver = LLMEntityResolver(llm_client) if llm_client else None

    def _similar(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    def _should_merge(self, e1: EntityCandidate, e2: EntityCandidate) -> bool:
        n1, n2 = e1.name.strip(), e2.name.strip()
        if n1 == n2:
            return True
        if n1.lower() == n2.lower():
            return True
        aliases1 = {a.lower() for a in e1.aliases} | {n1.lower()}
        aliases2 = {a.lower() for a in e2.aliases} | {n2.lower()}
        if aliases1 & aliases2:
            return True
        if e1.type == e2.type and self._similar(n1, n2) >= self.config.fuzzy_threshold:
            return True
        return False

    def resolve_entities(self, candidates: list[EntityCandidate]) -> tuple[list[Entity], dict[str, str]]:
        if self.config.enable_llm_resolution and self.llm_resolver:
            raise NotImplementedError("LLM entity resolution is reserved for future use")

        clusters: list[list[EntityCandidate]] = []
        for cand in candidates:
            merged = False
            for cluster in clusters:
                if any(self._should_merge(cand, existing) for existing in cluster):
                    cluster.append(cand)
                    merged = True
                    break
            if not merged:
                clusters.append([cand])

        id_gen = IdGenerator("E")
        entities: list[Entity] = []
        name_to_id: dict[str, str] = {}

        for cluster in clusters:
            # pick canonical name: highest confidence, then longest
            cluster.sort(key=lambda c: (c.confidence, len(c.name)), reverse=True)
            canonical = cluster[0]
            entity_id = id_gen.next_id()
            aliases = set()
            source_chunks = set()
            descriptions = []
            confidences = []

            for c in cluster:
                aliases.add(c.name)
                aliases.update(c.aliases)
                source_chunks.add(c.chunk_id)
                if c.description:
                    descriptions.append(c.description)
                confidences.append(c.confidence)

            aliases.discard(canonical.name)
            entity = Entity(
                entity_id=entity_id,
                name=canonical.name,
                type=canonical.type,
                aliases=sorted(aliases),
                description=descriptions[0] if descriptions else "",
                source_chunks=sorted(source_chunks),
                confidence=max(confidences) if confidences else 0.0,
            )
            entities.append(entity)
            name_to_id[canonical.name.lower()] = entity_id
            for alias in entity.aliases:
                name_to_id[alias.lower()] = entity_id

        return entities, name_to_id

    def map_relations(
        self,
        candidates: list[RelationCandidate],
        name_to_id: dict[str, str],
    ) -> list[Relation]:
        id_gen = IdGenerator("EDGE")
        relations: list[Relation] = []
        seen: set[tuple[str, str, str]] = set()

        for cand in candidates:
            src = name_to_id.get(cand.subject.lower())
            tgt = name_to_id.get(cand.object.lower())
            if not src or not tgt:
                continue
            key = (src, cand.predicate, tgt)
            if key in seen:
                # merge source_chunks into existing relation
                for rel in relations:
                    if rel.source == src and rel.target == tgt and rel.predicate == cand.predicate:
                        if cand.chunk_id not in rel.source_chunks:
                            rel.source_chunks.append(cand.chunk_id)
                        rel.confidence = max(rel.confidence, cand.confidence)
                        break
                continue
            seen.add(key)
            relations.append(
                Relation(
                    edge_id=id_gen.next_id(),
                    source=src,
                    predicate=cand.predicate,
                    target=tgt,
                    description=cand.description,
                    evidence=cand.evidence,
                    confidence=cand.confidence,
                    source_chunks=[cand.chunk_id],
                )
            )
        return relations
