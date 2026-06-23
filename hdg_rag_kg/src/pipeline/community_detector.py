"""Community detection on knowledge graph."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities, modularity

from src.config import CommunityConfig
from src.schema.community import Community
from src.schema.entity import Entity
from src.schema.relation import Relation


ROOT_ID = "COMM_ROOT"


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


class CommunityDetector:
    def __init__(self, config: CommunityConfig) -> None:
        self.config = config
        self._level_counters: dict[int, int] = defaultdict(int)

    def detect(
        self,
        graph: nx.MultiDiGraph,
        entities: list[Entity],
        relations: list[Relation],
        algorithm: str | None = None,
    ) -> tuple[list[Community], list[Entity], list[Relation]]:
        algo = algorithm or self.config.algorithm
        if algo == "greedy_modularity":
            return self._detect_greedy_modularity(graph, entities, relations)
        if algo == "recursive_greedy_modularity":
            return self._detect_recursive_greedy_modularity(graph, entities, relations)
        raise ValueError(f"Unsupported community algorithm: {algo}")

    # ------------------------------------------------------------------ baseline
    def _detect_greedy_modularity(
        self,
        graph: nx.MultiDiGraph,
        entities: list[Entity],
        relations: list[Relation],
    ) -> tuple[list[Community], list[Entity], list[Relation]]:
        entity_ids = [e.entity_id for e in entities]
        entity_set = set(entity_ids)

        if graph.number_of_nodes() < self.config.min_community_size or graph.number_of_edges() == 0:
            root = self._build_community(
                community_id=ROOT_ID,
                level=0,
                entity_ids=entity_set,
                graph=graph,
                relations=relations,
                parent=None,
                title="Root Community",
                summary="All entities in a single community",
                is_leaf=True,
                metadata={"algorithm": "greedy_modularity"},
            )
            communities = [root] if self.config.include_root else []
            self._compute_all_neighbors(communities, relations)
            self._assign_community_ids(entities, relations, communities)
            return communities, entities, relations

        root_stats = self._compute_edge_stats(graph, relations, entity_set)
        root = Community(
            community_id=ROOT_ID,
            level=0,
            title="Root Community",
            summary="Top-level community container",
            entity_ids=sorted(entity_set),
            parent=None,
            children=[],
            neighbor_communities=[],
            is_leaf=False,
            metadata={"algorithm": "greedy_modularity"},
            **root_stats,
        )
        communities: list[Community] = [root] if self.config.include_root else []
        undirected = graph.to_undirected()
        raw_comms = list(greedy_modularity_communities(undirected))

        comm_index = 0
        for comm_nodes in raw_comms:
            comm_entity_ids = {n for n in comm_nodes if n in graph.nodes}
            if len(comm_entity_ids) < self.config.min_community_size:
                continue
            comm_index += 1
            comm_id = f"COMM_L1_{comm_index:04d}"
            stats = self._compute_edge_stats(graph, relations, comm_entity_ids)
            community = Community(
                community_id=comm_id,
                level=1,
                title=f"Community {comm_index}",
                summary="",
                entity_ids=sorted(comm_entity_ids),
                parent=ROOT_ID,
                children=[],
                neighbor_communities=[],
                is_leaf=True,
                metadata={"algorithm": "greedy_modularity"},
                **stats,
            )
            communities.append(community)
            root.children.append(comm_id)

        if len(root.children) == 0:
            root.is_leaf = True

        self._compute_all_neighbors(communities, relations)
        self._assign_community_ids(entities, relations, communities)
        return communities, entities, relations

    # ---------------------------------------------------------- recursive algorithm
    def _detect_recursive_greedy_modularity(
        self,
        graph: nx.MultiDiGraph,
        entities: list[Entity],
        relations: list[Relation],
    ) -> tuple[list[Community], list[Entity], list[Relation]]:
        self._level_counters = defaultdict(int)
        entity_ids = {e.entity_id for e in entities}

        root_stats = self._compute_edge_stats(graph, relations, entity_ids)
        root = Community(
            community_id=ROOT_ID,
            level=0,
            title="Root Community",
            summary="Top-level community container",
            entity_ids=sorted(entity_ids),
            parent=None,
            children=[],
            neighbor_communities=[],
            is_leaf=False,
            metadata={"algorithm": "recursive_greedy_modularity"},
            **root_stats,
        )
        communities: list[Community] = []
        if self.config.include_root:
            communities.append(root)

        if len(entity_ids) < self.config.min_community_size or graph.number_of_edges() == 0:
            root.is_leaf = True
            self._compute_all_neighbors(communities, relations)
            self._assign_community_ids(entities, relations, communities)
            return communities, entities, relations

        subgraph = graph.subgraph(entity_ids).copy()
        self._recursive_split(root, subgraph, 0, communities, graph, relations)

        if not root.children:
            root.is_leaf = True

        self._compute_all_neighbors(communities, relations)
        self._assign_community_ids(entities, relations, communities)
        if not self.config.include_root:
            communities = [c for c in communities if c.community_id != ROOT_ID]
        return communities, entities, relations

    def _recursive_split(
        self,
        parent: Community,
        subgraph: nx.MultiDiGraph,
        level: int,
        communities: list[Community],
        graph: nx.MultiDiGraph,
        relations: list[Relation],
    ) -> None:
        if level >= self.config.max_depth:
            parent.is_leaf = True
            return

        if subgraph.number_of_nodes() < self.config.min_split_size:
            parent.is_leaf = True
            return

        if subgraph.number_of_edges() == 0:
            parent.is_leaf = True
            return

        undirected = subgraph.to_undirected()
        raw = list(greedy_modularity_communities(undirected))
        if len(raw) <= 1:
            parent.is_leaf = True
            return

        mod_score = modularity(undirected, raw)
        parent.metadata["modularity"] = mod_score
        if mod_score < self.config.min_modularity_gain:
            parent.is_leaf = True
            return

        child_sets: list[set[str]] = []
        for node_set in raw:
            nodes = {n for n in node_set if n in subgraph}
            if len(nodes) >= self.config.min_community_size:
                child_sets.append(nodes)
            elif not self.config.assign_singletons_to_parent and nodes:
                child_sets.append(nodes)

        if len(child_sets) <= 1:
            parent.is_leaf = True
            return

        parent.is_leaf = False
        for node_set in child_sets:
            child_level = level + 1
            child_id = self._next_comm_id(child_level)
            stats = self._compute_edge_stats(graph, relations, node_set)
            child = Community(
                community_id=child_id,
                level=child_level,
                title=f"Community {child_id}",
                summary="",
                entity_ids=sorted(node_set),
                parent=parent.community_id,
                children=[],
                neighbor_communities=[],
                is_leaf=False,
                metadata={
                    "algorithm": "recursive_greedy_modularity",
                    "parent_modularity": mod_score,
                },
                **stats,
            )
            parent.children.append(child_id)
            communities.append(child)
            child_subgraph = subgraph.subgraph(node_set).copy()
            self._recursive_split(child, child_subgraph, child_level, communities, graph, relations)

    def _next_comm_id(self, level: int) -> str:
        self._level_counters[level] += 1
        return f"COMM_L{level}_{self._level_counters[level]:04d}"

    # ------------------------------------------------------------------ statistics
    def _compute_edge_stats(
        self,
        graph: nx.MultiDiGraph,
        relations: list[Relation],
        entity_ids: set[str],
    ) -> dict:
        rel_map = {r.edge_id: r for r in relations}
        internal: list[str] = []
        boundary: list[str] = []
        predicates: set[str] = set()

        for u, v, key, data in graph.edges(keys=True, data=True):
            edge_id = str(key)
            in_u = u in entity_ids
            in_v = v in entity_ids
            predicate = data.get("predicate")
            if not predicate and edge_id in rel_map:
                predicate = rel_map[edge_id].predicate
            if in_u and in_v:
                internal.append(edge_id)
                if predicate:
                    predicates.add(str(predicate))
            elif in_u or in_v:
                boundary.append(edge_id)

        return {
            "edge_ids": internal,
            "boundary_edge_ids": boundary,
            "predicates": sorted(predicates),
            "size": len(entity_ids),
            "internal_edge_count": len(internal),
        }

    def _build_community(
        self,
        *,
        community_id: str,
        level: int,
        entity_ids: set[str],
        graph: nx.MultiDiGraph,
        relations: list[Relation],
        parent: str | None,
        title: str,
        summary: str,
        is_leaf: bool,
        metadata: dict,
    ) -> Community:
        stats = self._compute_edge_stats(graph, relations, entity_ids)
        return Community(
            community_id=community_id,
            level=level,
            title=title,
            summary=summary,
            parent=parent,
            children=[],
            neighbor_communities=[],
            is_leaf=is_leaf,
            metadata=metadata,
            entity_ids=sorted(entity_ids),
            **stats,
        )

    # ------------------------------------------------------------------- neighbors
    def _compute_all_neighbors(
        self,
        communities: list[Community],
        relations: list[Relation],
    ) -> None:
        comm_map = {c.community_id: c for c in communities}
        for c in communities:
            c.neighbor_communities = []

        def add_neighbor(a: str, b: str) -> None:
            if a == b or a not in comm_map or b not in comm_map:
                return
            if b not in comm_map[a].neighbor_communities:
                comm_map[a].neighbor_communities.append(b)

        for c in communities:
            if c.parent and c.parent in comm_map:
                add_neighbor(c.community_id, c.parent)
                add_neighbor(c.parent, c.community_id)

        for c in communities:
            if not c.parent or c.parent not in comm_map:
                continue
            parent = comm_map[c.parent]
            for sib_id in parent.children:
                if sib_id != c.community_id:
                    add_neighbor(c.community_id, sib_id)

        for rel in relations:
            for c1 in communities:
                if rel.source not in c1.entity_ids:
                    continue
                for c2 in communities:
                    if rel.target not in c2.entity_ids:
                        continue
                    if c1.community_id != c2.community_id:
                        add_neighbor(c1.community_id, c2.community_id)

        threshold = self.config.predicate_neighbor_threshold
        for i, c1 in enumerate(communities):
            p1 = set(c1.predicates)
            for c2 in communities[i + 1 :]:
                if _jaccard(p1, set(c2.predicates)) >= threshold:
                    add_neighbor(c1.community_id, c2.community_id)
                    add_neighbor(c2.community_id, c1.community_id)

    # -------------------------------------------------------- community id assignment
    def _assign_community_ids(
        self,
        entities: list[Entity],
        relations: list[Relation],
        communities: list[Community],
    ) -> None:
        entity_to_comm: dict[str, list[str]] = defaultdict(list)
        edge_to_comm: dict[str, list[str]] = defaultdict(list)
        comm_ids = {c.community_id for c in communities}

        for comm in communities:
            for eid in comm.entity_ids:
                if comm.community_id not in entity_to_comm[eid]:
                    entity_to_comm[eid].append(comm.community_id)
            for eid in comm.edge_ids:
                if comm.community_id not in edge_to_comm[eid]:
                    edge_to_comm[eid].append(comm.community_id)

        for entity in entities:
            ids = entity_to_comm.get(entity.entity_id, [])
            if not ids and ROOT_ID in comm_ids:
                ids = [ROOT_ID]
            entity.community_ids = ids

        for rel in relations:
            ids = edge_to_comm.get(rel.edge_id, [])
            if not ids and ROOT_ID in comm_ids:
                ids = [ROOT_ID]
            rel.community_ids = ids
