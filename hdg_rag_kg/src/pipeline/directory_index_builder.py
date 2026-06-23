"""Build directory index graph from directory cards."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.config import DirectoryIndexConfig
from src.schema.community import Community, DirectoryCard
from src.schema.relation import Relation
from src.storage.graph_store import build_directory_index_json, save_graph_graphml
from src.storage.jsonl_store import write_json


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


class DirectoryIndexBuilder:
    def __init__(self, config: DirectoryIndexConfig | None = None) -> None:
        self.config = config or DirectoryIndexConfig()

    def build(
        self,
        cards: list[DirectoryCard],
        communities: list[Community],
        relations: list[Relation],
    ) -> nx.MultiDiGraph:
        graph = nx.MultiDiGraph()
        card_map = {c.community_id: c for c in cards}
        comm_map = {c.community_id: c for c in communities}

        for card in cards:
            comm = comm_map.get(card.community_id)
            graph.add_node(
                card.community_id,
                community_id=card.community_id,
                level=card.level,
                title=card.title,
                summary=card.summary,
                keywords=card.keywords,
                useful_for=card.useful_for,
                representative_entities=card.representative_entities,
                representative_relations=card.representative_relations,
                entity_count=len(card.entity_ids),
                edge_count=len(card.edge_ids),
                parent=card.parent,
                children=card.children,
                is_leaf=card.is_leaf,
                predicates=card.predicates,
            )

        for card in cards:
            if card.parent and card.parent in card_map:
                graph.add_edge(
                    card.parent,
                    card.community_id,
                    key=f"parent_child_{card.community_id}",
                    edge_type="parent_child",
                    weight=1.0,
                )

        if self.config.add_sibling_edges:
            by_parent: dict[str | None, list[DirectoryCard]] = defaultdict(list)
            for card in cards:
                by_parent[card.parent].append(card)
            for siblings in by_parent.values():
                for i, c1 in enumerate(siblings):
                    for c2 in siblings[i + 1 :]:
                        graph.add_edge(
                            c1.community_id,
                            c2.community_id,
                            key=f"sibling_{c1.community_id}_{c2.community_id}",
                            edge_type="sibling",
                            weight=0.5,
                        )
                        graph.add_edge(
                            c2.community_id,
                            c1.community_id,
                            key=f"sibling_{c2.community_id}_{c1.community_id}",
                            edge_type="sibling",
                            weight=0.5,
                        )

        if self.config.add_cross_community_edges:
            cross_counts: dict[tuple[str, str], int] = defaultdict(int)
            for rel in relations:
                src_comms = [c.community_id for c in communities if rel.source in c.entity_ids]
                tgt_comms = [c.community_id for c in communities if rel.target in c.entity_ids]
                for s in src_comms:
                    for t in tgt_comms:
                        if s != t:
                            cross_counts[(s, t)] += 1
            for (s, t), count in cross_counts.items():
                if s in card_map and t in card_map:
                    graph.add_edge(
                        s,
                        t,
                        key=f"cross_community_edge_{s}_{t}",
                        edge_type="cross_community_edge",
                        weight=float(count),
                    )

        for i, c1 in enumerate(cards):
            for c2 in cards[i + 1 :]:
                ej = _jaccard(set(c1.entity_ids), set(c2.entity_ids))
                if ej > self.config.entity_overlap_threshold:
                    graph.add_edge(
                        c1.community_id,
                        c2.community_id,
                        key=f"entity_overlap_{c1.community_id}_{c2.community_id}",
                        edge_type="entity_overlap",
                        weight=ej,
                    )

                pj = _jaccard(set(c1.predicates), set(c2.predicates))
                if pj > self.config.predicate_overlap_threshold:
                    graph.add_edge(
                        c1.community_id,
                        c2.community_id,
                        key=f"predicate_overlap_{c1.community_id}_{c2.community_id}",
                        edge_type="predicate_overlap",
                        weight=pj,
                    )

                kj = _jaccard(set(c1.keywords), set(c2.keywords))
                if kj > self.config.keyword_overlap_threshold:
                    graph.add_edge(
                        c1.community_id,
                        c2.community_id,
                        key=f"keyword_overlap_{c1.community_id}_{c2.community_id}",
                        edge_type="keyword_overlap",
                        weight=kj,
                    )

        embeddings = [c.embedding for c in cards if c.embedding]
        if len(embeddings) == len(cards) and len(cards) > 1:
            mat = np.array(embeddings)
            sim = cosine_similarity(mat)
            for i in range(len(cards)):
                for j in range(i + 1, len(cards)):
                    if sim[i, j] > self.config.embedding_similarity_threshold:
                        graph.add_edge(
                            cards[i].community_id,
                            cards[j].community_id,
                            key=f"semantic_neighbor_{cards[i].community_id}_{cards[j].community_id}",
                            edge_type="semantic_neighbor",
                            weight=float(sim[i, j]),
                        )

        return graph

    def export(self, graph: nx.MultiDiGraph, cards: list[DirectoryCard], output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            output_dir / "directory_cards.json",
            [c.model_dump() for c in cards],
        )
        write_json(
            output_dir / "directory_index_graph.json",
            build_directory_index_json(graph),
        )
        save_graph_graphml(graph, output_dir / "directory_index.graphml")
