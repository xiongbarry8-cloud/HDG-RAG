"""Graph-walk compression orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx

from src.compression.context_assembler import ContextAssembler, _path_text
from src.compression.graph_loader import (
    build_networkx_graph,
    load_candidate_communities,
    load_chunks,
    load_communities,
    load_directory_cards,
    load_entities,
    load_evidences,
    load_kg_graph,
    load_relations,
)
from src.compression.graph_walk_schema import CompressedContext, GraphWalkTrace, QueryPlan
from src.compression.graph_walk_trace import save_graph_walk_outputs
from src.compression.path_finder import PathFinder
from src.compression.path_scorer import PathScorer
from src.compression.query_analyzer import QueryAnalyzer
from src.compression.seed_identifier import SeedIdentifier
from src.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)


def build_candidate_subgraph(
    candidate_community_ids: list[str],
    communities: dict[str, dict],
    graph: nx.MultiDiGraph,
    relations: dict[str, dict],
    *,
    include_neighbors: bool = True,
    neighbor_top_k: int = 5,
) -> nx.MultiDiGraph:
    community_ids = list(candidate_community_ids)
    if include_neighbors:
        for comm_id in list(community_ids):
            comm = communities.get(comm_id, {})
            neighbors = list(comm.get("neighbor_communities") or [])[:neighbor_top_k]
            for nb in neighbors:
                if nb not in community_ids:
                    community_ids.append(nb)

    entity_ids: set[str] = set()
    edge_ids: set[str] = set()
    for comm_id in community_ids:
        comm = communities.get(comm_id, {})
        entity_ids.update(comm.get("entity_ids") or [])
        edge_ids.update(comm.get("edge_ids") or [])

    if not entity_ids and not edge_ids:
        return nx.MultiDiGraph()

    subgraph = nx.MultiDiGraph()
    for eid in entity_ids:
        if eid in graph:
            subgraph.add_node(eid, **dict(graph.nodes[eid]))

    for edge_id in edge_ids:
        rel = relations.get(edge_id)
        if not rel:
            continue
        source = rel.get("source")
        target = rel.get("target")
        if not source or not target:
            continue
        if source not in subgraph:
            attrs = dict(graph.nodes.get(source, {"name": source}))
            subgraph.add_node(source, **attrs)
        if target not in subgraph:
            attrs = dict(graph.nodes.get(target, {"name": target}))
            subgraph.add_node(target, **attrs)
        attrs = rel.copy()
        attrs["edge_id"] = edge_id
        subgraph.add_edge(source, target, key=edge_id, **attrs)

    if subgraph.number_of_edges() == 0 and entity_ids:
        for source, target, key, data in graph.edges(keys=True, data=True):
            if source in entity_ids and target in entity_ids:
                subgraph.add_edge(source, target, key=key, **data)
                if source not in subgraph:
                    subgraph.add_node(source, **dict(graph.nodes.get(source, {})))
                if target not in subgraph:
                    subgraph.add_node(target, **dict(graph.nodes.get(target, {})))

    return subgraph


class GraphWalkCompressor:
    def __init__(self, llm_client: BaseLLMClient | None, config: dict) -> None:
        self.llm_client = llm_client
        self.config = config

    def run(
        self,
        question: str,
        input_dir: str,
        output_dir: str | None = None,
    ) -> tuple[CompressedContext, GraphWalkTrace]:
        input_path = Path(input_dir)
        out_path = Path(output_dir) if output_dir else input_path
        errors: list[str] = []
        fallback_used = False

        entities = load_entities(input_path / "entities.jsonl")
        relations = load_relations(input_path / "relations.jsonl")
        evidences = load_evidences(input_path / "evidences.jsonl")
        chunks = load_chunks(input_path / "chunks.jsonl")
        communities = load_communities(input_path / "communities.json")
        directory_cards = load_directory_cards(input_path / "directory_cards.json")

        candidate_path = input_path / "candidate_communities.json"
        if candidate_path.exists():
            file_question, candidate_community_ids = load_candidate_communities(candidate_path)
            if not question:
                question = file_question
        else:
            candidate_community_ids = list(communities.keys())
            errors.append("candidate_communities.json not found; using all communities")

        kg_path = input_path / "kg.json"
        graph = load_kg_graph(kg_path) if kg_path.exists() else build_networkx_graph(entities, relations)

        self._enrich_evidence_ids(relations, evidences)

        query_cfg = self.config.get("query_analysis", {})
        analyzer = QueryAnalyzer(self.llm_client, query_cfg)
        query_plan = analyzer.analyze(question)

        graph_walk_cfg = self.config.get("graph_walk", {})
        subgraph = build_candidate_subgraph(
            candidate_community_ids,
            communities,
            graph,
            relations,
            include_neighbors=bool(graph_walk_cfg.get("include_neighbor_communities", True)),
            neighbor_top_k=int(graph_walk_cfg.get("neighbor_top_k", 5)),
        )

        candidate_entity_ids = set(subgraph.nodes())
        seed_identifier = SeedIdentifier(entities)
        seed_entities = seed_identifier.identify(
            question,
            query_plan,
            candidate_entity_ids=candidate_entity_ids or None,
        )

        if not seed_entities and graph_walk_cfg.get("fallback_to_community_context", True):
            fallback_used = True
            errors.append("No seed entities found; using community context fallback")

        paths = []
        if seed_entities and subgraph.number_of_nodes() > 0:
            finder = PathFinder(subgraph, graph_walk_cfg)
            paths = finder.find_paths(seed_entities)

        if not paths and graph_walk_cfg.get("fallback_to_community_context", True):
            fallback_used = True
            if "No paths found" not in " ".join(errors):
                errors.append("No paths found; using community context fallback")
            paths = self._fallback_paths(candidate_community_ids, communities, relations, entities)

        scoring_cfg = self.config.get("scoring", {})
        scorer = PathScorer(query_plan, entities, evidences, scoring_cfg)
        scored_paths = scorer.score_paths(paths)

        assembler = ContextAssembler(entities, evidences, chunks, self.config)
        compressed = assembler.assemble(
            question,
            query_plan,
            candidate_community_ids,
            seed_entities,
            scored_paths,
            directory_cards=directory_cards,
            relations=relations,
            fallback_used=fallback_used,
        )

        selected_path_ids = [p.path_id for p in compressed.candidate_paths if p.selected]
        trace = GraphWalkTrace(
            question=question,
            query_plan=query_plan,
            candidate_communities=candidate_community_ids,
            candidate_subgraph={
                "num_entities": subgraph.number_of_nodes(),
                "num_relations": subgraph.number_of_edges(),
            },
            seed_entities=seed_entities,
            bfs={
                "max_depth": graph_walk_cfg.get("max_depth", 3),
                "max_fanout": graph_walk_cfg.get("max_fanout", 10),
                "num_paths_found": len(paths),
            },
            scored_paths=[
                {
                    "path_id": p.path_id,
                    "score": p.score,
                    "path_text": _path_text(p),
                    "selected": p.path_id in selected_path_ids,
                    "score_breakdown": p.score_breakdown,
                }
                for p in scored_paths
            ],
            selected_paths=selected_path_ids,
            fallback_used=fallback_used,
            errors=errors,
        )

        save_graph_walk_outputs(compressed, trace, out_path)
        return compressed, trace

    def _enrich_evidence_ids(
        self,
        relations: dict[str, dict],
        evidences: dict[str, dict],
    ) -> None:
        edge_to_ev: dict[str, list[str]] = {}
        for ev_id, ev in evidences.items():
            for rel_id in ev.get("linked_relations") or []:
                edge_to_ev.setdefault(str(rel_id), []).append(ev_id)
        for edge_id, relation in relations.items():
            if not relation.get("evidence_ids"):
                relation["evidence_ids"] = edge_to_ev.get(edge_id, [])

    def _fallback_paths(
        self,
        candidate_community_ids: list[str],
        communities: dict[str, dict],
        relations: dict[str, dict],
        entities: dict[str, dict],
    ) -> list:
        from src.compression.graph_walk_schema import GraphTriple, ReasoningPath

        paths: list[ReasoningPath] = []
        path_counter = 0
        for comm_id in candidate_community_ids:
            comm = communities.get(comm_id, {})
            for edge_id in comm.get("edge_ids") or []:
                rel = relations.get(edge_id)
                if not rel:
                    continue
                source = rel.get("source", "")
                target = rel.get("target", "")
                path_counter += 1
                triple = GraphTriple(
                    edge_id=edge_id,
                    source=source,
                    source_name=entities.get(source, {}).get("name", source),
                    predicate=str(rel.get("predicate", "")),
                    target=target,
                    target_name=entities.get(target, {}).get("name", target),
                    evidence_ids=list(rel.get("evidence_ids") or []),
                    source_chunks=list(rel.get("source_chunks") or []),
                    community_ids=list(rel.get("community_ids") or []),
                )
                paths.append(
                    ReasoningPath(
                        path_id=f"P_{path_counter:06d}",
                        triples=[triple],
                        entity_ids=[source, target],
                    )
                )
        return paths
