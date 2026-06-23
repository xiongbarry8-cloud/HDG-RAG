"""BFS path finding over candidate subgraphs."""

from __future__ import annotations

from collections import deque

import networkx as nx

from src.compression.graph_walk_schema import GraphTriple, ReasoningPath, SeedEntity


class PathFinder:
    def __init__(self, graph: nx.MultiDiGraph, config: dict) -> None:
        self.graph = graph
        self.config = config
        self.max_depth = int(config.get("max_depth", 3))
        self.max_fanout = int(config.get("max_fanout", 10))
        self._path_counter = 0

    def find_paths(self, seeds: list[SeedEntity]) -> list[ReasoningPath]:
        if not seeds:
            return []

        paths: list[ReasoningPath] = []
        seen_signatures: set[tuple] = set()

        for seed in seeds:
            if seed.entity_id not in self.graph:
                continue
            seed_paths = self._bfs_from_seed(seed.entity_id)
            for path in seed_paths:
                signature = tuple(t.edge_id for t in path.triples)
                if signature and signature not in seen_signatures:
                    seen_signatures.add(signature)
                    paths.append(path)

        return paths

    def _bfs_from_seed(self, start_id: str) -> list[ReasoningPath]:
        results: list[ReasoningPath] = []
        queue: deque[tuple[str, list[GraphTriple], list[str]]] = deque()
        queue.append((start_id, [], [start_id]))

        while queue:
            node_id, triples, entity_ids = queue.popleft()
            if len(triples) >= self.max_depth:
                if triples:
                    results.append(self._make_path(triples, entity_ids))
                continue

            expanded = 0
            for neighbor_id, triple, direction in self._expand_edges(node_id):
                if neighbor_id in entity_ids:
                    continue
                new_triples = triples + [triple]
                new_entity_ids = entity_ids + [neighbor_id]
                if len(new_triples) >= 1:
                    results.append(self._make_path(new_triples, new_entity_ids))
                if len(new_triples) < self.max_depth:
                    queue.append((neighbor_id, new_triples, new_entity_ids))
                expanded += 1
                if expanded >= self.max_fanout:
                    break

        return results

    def _expand_edges(self, node_id: str) -> list[tuple[str, GraphTriple, str]]:
        expanded: list[tuple[str, GraphTriple, str]] = []

        if self.graph.is_directed():
            for _, target, key, data in self.graph.out_edges(node_id, keys=True, data=True):
                triple = self._edge_to_triple(node_id, target, key, data)
                expanded.append((target, triple, "out"))
            for source, _, key, data in self.graph.in_edges(node_id, keys=True, data=True):
                triple = self._edge_to_triple(source, node_id, key, data)
                expanded.append((source, triple, "in"))
        else:
            for neighbor in self.graph.neighbors(node_id):
                for key, data in self.graph.get_edge_data(node_id, neighbor, default={}).items():
                    triple = self._edge_to_triple(node_id, neighbor, key, data)
                    expanded.append((neighbor, triple, "out"))

        return expanded

    def _edge_to_triple(
        self,
        source: str,
        target: str,
        key: str | int,
        data: dict,
    ) -> GraphTriple:
        source_attrs = self.graph.nodes.get(source, {})
        target_attrs = self.graph.nodes.get(target, {})
        edge_id = str(data.get("edge_id", key))
        evidence_ids = data.get("evidence_ids") or []
        if isinstance(evidence_ids, str):
            evidence_ids = [evidence_ids]
        source_chunks = data.get("source_chunks") or []
        if isinstance(source_chunks, str):
            source_chunks = [source_chunks]
        community_ids = data.get("community_ids") or []
        if isinstance(community_ids, str):
            community_ids = [community_ids]

        return GraphTriple(
            edge_id=edge_id,
            source=source,
            source_name=str(source_attrs.get("name", source)),
            predicate=str(data.get("predicate", "")),
            target=target,
            target_name=str(target_attrs.get("name", target)),
            evidence_ids=list(evidence_ids),
            source_chunks=list(source_chunks),
            community_ids=list(community_ids),
        )

    def _make_path(self, triples: list[GraphTriple], entity_ids: list[str]) -> ReasoningPath:
        self._path_counter += 1
        return ReasoningPath(
            path_id=f"P_{self._path_counter:06d}",
            triples=triples,
            entity_ids=entity_ids,
        )
