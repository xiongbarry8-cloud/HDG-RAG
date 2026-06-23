"""Generate directory cards for communities via LLM."""

from __future__ import annotations

from collections import Counter

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import AppConfig
from src.llm.base import BaseLLMClient
from src.prompts.community_card_generation import build_community_card_prompt
from src.schema.community import Community, DirectoryCard
from src.schema.entity import Entity
from src.schema.evidence import Evidence
from src.schema.relation import Relation
from src.utils.logging import get_logger

logger = get_logger(__name__)

ROOT_ID = "COMM_ROOT"

ROOT_CARD_FIELDS = {
    "title": "Global Knowledge Directory",
    "summary": (
        "The root directory containing all extracted entities, relations, "
        "and evidence from the document collection."
    ),
    "keywords": ["global", "knowledge graph", "entities", "relations"],
    "useful_for": [
        "browsing the entire knowledge graph",
        "starting hierarchical directory navigation",
    ],
}


class DirectoryCardGenerator:
    def __init__(self, config: AppConfig, llm_client: BaseLLMClient) -> None:
        self.config = config
        self.llm = llm_client
        self.failed_dir: str | None = None

    def set_failed_output_dir(self, path: str) -> None:
        self.failed_dir = path

    def _top_entities(
        self,
        community: Community,
        entities: list[Entity],
        graph: nx.MultiDiGraph,
    ) -> list[str]:
        entity_map = {e.entity_id: e for e in entities}
        scores: list[tuple[float, str]] = []
        for eid in community.entity_ids:
            entity = entity_map.get(eid)
            if not entity:
                continue
            degree = graph.degree(eid) if eid in graph else 0
            freq = len(entity.source_chunks)
            score = degree + freq + entity.confidence
            scores.append((score, entity.name))
        scores.sort(reverse=True)
        k = self.config.directory_card.top_k_entities
        return [name for _, name in scores[:k]]

    def _top_relations(
        self,
        community: Community,
        relations: list[Relation],
        entities: list[Entity],
    ) -> list[str]:
        rel_map = {r.edge_id: r for r in relations}
        entity_map = {e.entity_id: e for e in entities}
        triplets: list[str] = []
        for eid in community.edge_ids:
            rel = rel_map.get(eid)
            if not rel:
                continue
            src = entity_map.get(rel.source)
            tgt = entity_map.get(rel.target)
            if src and tgt:
                triplets.append(f"{src.name} -{rel.predicate}-> {tgt.name}")
            else:
                triplets.append(f"{rel.source} -{rel.predicate}-> {rel.target}")
        counter = Counter(triplets)
        k = self.config.directory_card.top_k_relations
        return [t for t, _ in counter.most_common(k)]

    def _predicate_stats(self, community: Community, relations: list[Relation]) -> list[str]:
        rel_map = {r.edge_id: r for r in relations}
        preds = []
        for eid in community.edge_ids:
            rel = rel_map.get(eid)
            if rel and rel.predicate:
                preds.append(rel.predicate)
        return [p for p, _ in Counter(preds).most_common()]

    def _collect_source_chunks(
        self,
        community: Community,
        entities: list[Entity],
        relations: list[Relation],
    ) -> list[str]:
        chunks: set[str] = set()
        entity_map = {e.entity_id: e for e in entities}
        for eid in community.entity_ids:
            ent = entity_map.get(eid)
            if ent:
                chunks.update(ent.source_chunks)
        rel_map = {r.edge_id: r for r in relations}
        for rid in community.edge_ids:
            rel = rel_map.get(rid)
            if rel:
                chunks.update(rel.source_chunks)
        return sorted(chunks)

    def _evidence_snippets(
        self,
        community: Community,
        evidences: list[Evidence],
        entities: list[Entity],
        relations: list[Relation],
    ) -> str:
        chunk_ids = set(self._collect_source_chunks(community, entities, relations))
        snippets = []
        for ev in evidences:
            if ev.chunk_id in chunk_ids and ev.text:
                snippets.append(ev.text)
        max_n = self.config.directory_card.max_evidence_snippets
        return "\n".join(f"- {s}" for s in snippets[:max_n])

    def _llm_card_fields(
        self,
        community: Community,
        entities: list[Entity],
        relations: list[Relation],
        evidences: list[Evidence],
    ) -> dict:
        entity_map = {e.entity_id: e for e in entities}
        ent_lines = [
            f"- {entity_map[eid].name} ({entity_map[eid].type})"
            for eid in community.entity_ids
            if eid in entity_map
        ]
        rel_map = {r.edge_id: r for r in relations}
        rel_lines = []
        for rid in community.edge_ids:
            rel = rel_map.get(rid)
            if rel:
                src = entity_map.get(rel.source)
                tgt = entity_map.get(rel.target)
                if src and tgt:
                    rel_lines.append(f"- {src.name} -{rel.predicate}-> {tgt.name}")

        prompt = build_community_card_prompt(
            entities="\n".join(ent_lines) or "(none)",
            relations="\n".join(rel_lines) or "(none)",
            evidence_snippets=self._evidence_snippets(community, evidences, entities, relations) or "(none)",
        )
        try:
            result = self.llm.generate_json(
                prompt,
                temperature=self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens,
                failed_output_dir=self.failed_dir,
                context_id=f"card_{community.community_id}",
            )
            if isinstance(result, dict):
                return result
        except Exception as exc:
            logger.warning("Directory card LLM failed for %s: %s", community.community_id, exc)
        return {
            "title": community.title or f"Community {community.community_id}",
            "summary": community.summary or "",
            "keywords": list(community.predicates)[:5],
            "useful_for": [],
        }

    def generate_all(
        self,
        communities: list[Community],
        entities: list[Entity],
        relations: list[Relation],
        evidences: list[Evidence],
        graph: nx.MultiDiGraph,
    ) -> list[DirectoryCard]:
        cards: list[DirectoryCard] = []
        for community in communities:
            if community.community_id == ROOT_ID:
                llm_fields = dict(ROOT_CARD_FIELDS)
            else:
                llm_fields = self._llm_card_fields(community, entities, relations, evidences)

            card = DirectoryCard(
                community_id=community.community_id,
                level=community.level,
                title=str(llm_fields.get("title", community.title)),
                summary=str(llm_fields.get("summary", "")),
                representative_entities=self._top_entities(community, entities, graph),
                representative_relations=self._top_relations(community, relations, entities),
                keywords=[str(k) for k in llm_fields.get("keywords", [])],
                useful_for=[str(u) for u in llm_fields.get("useful_for", [])],
                parent=community.parent,
                children=list(community.children),
                neighbor_communities=list(community.neighbor_communities),
                entity_ids=list(community.entity_ids),
                edge_ids=list(community.edge_ids),
                predicates=list(community.predicates) or self._predicate_stats(community, relations),
                source_chunks=self._collect_source_chunks(community, entities, relations),
                is_leaf=community.is_leaf,
                embedding=None,
            )
            cards.append(card)

        self._compute_embeddings(cards)
        return cards

    def _compute_embeddings(self, cards: list[DirectoryCard]) -> None:
        texts = [" ".join([c.title, c.summary] + c.keywords) for c in cards]
        if not texts:
            return
        try:
            vectorizer = TfidfVectorizer()
            matrix = vectorizer.fit_transform(texts)
            for i, card in enumerate(cards):
                row = matrix[i].toarray().flatten()
                card.embedding = row.tolist()
        except Exception as exc:
            logger.warning("TF-IDF embedding failed: %s", exc)
