"""Assemble compressed context from scored paths."""

from __future__ import annotations

from src.compression.evidence_selector import EvidenceSelector
from src.compression.graph_walk_schema import (
    CompressedContext,
    GraphTriple,
    QueryPlan,
    ReasoningPath,
    SeedEntity,
)


def _estimate_tokens(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _path_text(path: ReasoningPath) -> str:
    parts = [
        f"{t.source_name} -- {t.predicate} --> {t.target_name}" for t in path.triples
    ]
    return " | ".join(parts)


class ContextAssembler:
    def __init__(self, entities: dict, evidences: dict, chunks: dict, config: dict) -> None:
        self.entities = entities
        self.evidences = evidences
        self.chunks = chunks
        self.config = config
        self.evidence_selector = EvidenceSelector(evidences, chunks)

    def assemble(
        self,
        question: str,
        query_plan: QueryPlan,
        candidate_communities: list[str],
        seed_entities: list[SeedEntity],
        scored_paths: list[ReasoningPath],
        *,
        directory_cards: dict[str, dict] | None = None,
        relations: dict[str, dict] | None = None,
        fallback_used: bool = False,
    ) -> CompressedContext:
        graph_walk_cfg = self.config.get("graph_walk", self.config)
        token_budget = int(graph_walk_cfg.get("token_budget", 4000))
        min_path_score = float(graph_walk_cfg.get("min_path_score", 0.2))
        top_k_paths = int(graph_walk_cfg.get("top_k_paths", 20))
        include_distractors = bool(graph_walk_cfg.get("include_distractor_paths", False))
        max_distractors = int(graph_walk_cfg.get("max_distractor_paths", 3))

        selected_paths = self._select_paths(scored_paths, min_path_score, top_k_paths)
        for path in selected_paths:
            path.selected = True

        distractor_paths: list[ReasoningPath] = []
        if include_distractors:
            selected_ids = {p.path_id for p in selected_paths}
            distractor_paths = [
                p for p in scored_paths if p.path_id not in selected_ids
            ][:max_distractors]

        reasoning_triples = self._collect_triples(selected_paths)
        key_entities = self._collect_entities(reasoning_triples)
        evidence_chunks = self.evidence_selector.select_for_paths(selected_paths)

        if fallback_used and directory_cards:
            self._append_fallback_context(
                candidate_communities,
                directory_cards,
                relations or {},
                reasoning_triples,
                key_entities,
                evidence_chunks,
            )

        candidate_paths = selected_paths + distractor_paths
        estimated_tokens = self._estimate_context_tokens(
            reasoning_triples, key_entities, evidence_chunks
        )

        if estimated_tokens > token_budget:
            reasoning_triples, key_entities, evidence_chunks, estimated_tokens = (
                self._truncate_to_budget(
                    reasoning_triples,
                    key_entities,
                    evidence_chunks,
                    token_budget,
                )
            )

        return CompressedContext(
            question=question,
            query_plan=query_plan,
            candidate_communities=candidate_communities,
            seed_entities=seed_entities,
            reasoning_triples=reasoning_triples,
            key_entities=key_entities,
            evidence_chunks=evidence_chunks,
            candidate_paths=candidate_paths,
            token_budget=token_budget,
            estimated_tokens=estimated_tokens,
            fallback_used=fallback_used,
        )

    def _select_paths(
        self,
        scored_paths: list[ReasoningPath],
        min_path_score: float,
        top_k: int,
    ) -> list[ReasoningPath]:
        if not scored_paths:
            return []
        qualified = [p for p in scored_paths if p.score >= min_path_score]
        if qualified:
            return qualified[:top_k]
        return scored_paths[:1]

    def _collect_triples(self, paths: list[ReasoningPath]) -> list[GraphTriple]:
        seen: set[str] = set()
        triples: list[GraphTriple] = []
        for path in paths:
            for triple in path.triples:
                if triple.edge_id in seen:
                    continue
                seen.add(triple.edge_id)
                triple.score = path.score
                triples.append(triple)
        return triples

    def _collect_entities(self, triples: list[GraphTriple]) -> list[dict]:
        seen: set[str] = set()
        entities: list[dict] = []
        for triple in triples:
            for eid, name in (
                (triple.source, triple.source_name),
                (triple.target, triple.target_name),
            ):
                if eid in seen:
                    continue
                seen.add(eid)
                entity = self.entities.get(eid, {})
                entities.append(
                    {
                        "entity_id": eid,
                        "name": name or entity.get("name", eid),
                        "type": entity.get("type", ""),
                        "description": entity.get("description", ""),
                    }
                )
        return entities

    def _append_fallback_context(
        self,
        candidate_communities: list[str],
        directory_cards: dict[str, dict],
        relations: dict[str, dict],
        reasoning_triples: list[GraphTriple],
        key_entities: list[dict],
        evidence_chunks: list,
    ) -> None:
        seen_edges = {t.edge_id for t in reasoning_triples}
        seen_entities = {e["entity_id"] for e in key_entities}

        for comm_id in candidate_communities:
            card = directory_cards.get(comm_id, {})
            for edge_id in card.get("edge_ids") or []:
                if edge_id in seen_edges:
                    continue
                rel = relations.get(edge_id)
                if not rel:
                    continue
                source = rel.get("source", "")
                target = rel.get("target", "")
                source_name = self.entities.get(source, {}).get("name", source)
                target_name = self.entities.get(target, {}).get("name", target)
                reasoning_triples.append(
                    GraphTriple(
                        edge_id=edge_id,
                        source=source,
                        source_name=source_name,
                        predicate=str(rel.get("predicate", "")),
                        target=target,
                        target_name=target_name,
                        source_chunks=list(rel.get("source_chunks") or []),
                        community_ids=list(rel.get("community_ids") or []),
                    )
                )
                seen_edges.add(edge_id)

            for eid in card.get("entity_ids") or []:
                if eid in seen_entities:
                    continue
                entity = self.entities.get(eid)
                if not entity:
                    continue
                key_entities.append(
                    {
                        "entity_id": eid,
                        "name": entity.get("name", eid),
                        "type": entity.get("type", ""),
                        "description": entity.get("description", ""),
                    }
                )
                seen_entities.add(eid)

    def _estimate_context_tokens(
        self,
        triples: list[GraphTriple],
        entities: list[dict],
        evidences: list,
    ) -> int:
        parts: list[str] = []
        for t in triples:
            parts.append(f"{t.source_name} {t.predicate} {t.target_name}")
        for e in entities:
            parts.append(f"{e.get('name', '')} {e.get('description', '')}")
        for ev in evidences:
            parts.append(ev.text)
        return _estimate_tokens("\n".join(parts))

    def _truncate_to_budget(
        self,
        triples: list[GraphTriple],
        entities: list[dict],
        evidences: list,
        token_budget: int,
    ) -> tuple[list[GraphTriple], list[dict], list, int]:
        kept_triples: list[GraphTriple] = []
        kept_entities: list[dict] = []
        kept_evidences: list = []
        total = 0

        for triple in sorted(triples, key=lambda t: t.score, reverse=True):
            text = f"{triple.source_name} {triple.predicate} {triple.target_name}"
            cost = _estimate_tokens(text)
            if total + cost > token_budget:
                break
            kept_triples.append(triple)
            total += cost

        entity_ids = {t.source for t in kept_triples} | {t.target for t in kept_triples}
        for entity in entities:
            if entity["entity_id"] not in entity_ids:
                continue
            text = f"{entity.get('name', '')} {entity.get('description', '')}"
            cost = _estimate_tokens(text)
            if total + cost > token_budget:
                break
            kept_entities.append(entity)
            total += cost

        edge_ids = {t.edge_id for t in kept_triples}
        for ev in evidences:
            if not any(rid in edge_ids for rid in ev.linked_relations):
                continue
            cost = _estimate_tokens(ev.text)
            if total + cost > token_budget:
                break
            kept_evidences.append(ev)
            total += cost

        return kept_triples, kept_entities, kept_evidences, total
