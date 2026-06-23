"""Relation-aware path scoring for graph-walk compression."""

from __future__ import annotations

import re

from src.compression.graph_walk_schema import QueryPlan, ReasoningPath

RELATION_SYNONYMS: dict[str, list[str]] = {
    "director": ["directedBy", "directorOf", "directed"],
    "directedBy": ["director", "directed", "film director"],
    "bornIn": ["birthplace", "born", "placeOfBirth", "birthPlace"],
    "authorOf": ["author", "writtenBy", "wrote"],
    "writtenBy": ["author", "writer", "wrote"],
    "evaluatedOn": ["dataset", "benchmark", "evaluated"],
    "methodUses": ["uses", "use", "adopts", "employs"],
    "partOf": ["belongsTo", "contains", "componentOf"],
    "locatedIn": ["location", "located", "place"],
    "stars": ["starredIn", "starred", "starring"],
}

TYPE_SYNONYMS: dict[str, set[str]] = {
    "Location": {"location", "city", "place", "地点", "城市"},
    "Person": {"person", "author", "director", "人物", "人"},
    "Dataset": {"dataset", "benchmark", "数据集"},
    "Method": {"method", "model", "algorithm", "方法", "概念", "concept"},
    "Concept": {"concept", "方法", "model", "algorithm"},
    "Organization": {"organization", "org", "机构", "公司"},
}


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text) if len(t) > 1}


def _overlap_score(query_tokens: set[str], text: str) -> float:
    if not query_tokens or not text:
        return 0.0
    doc_tokens = _tokenize(text)
    if not doc_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens | doc_tokens)


def _relation_matches(predicate: str, required: list[str]) -> float:
    if not required:
        return 0.5
    pred_lower = predicate.lower()
    best = 0.0
    for req in required:
        req_lower = req.lower()
        if pred_lower == req_lower:
            best = max(best, 1.0)
            continue
        if req_lower in pred_lower or pred_lower in req_lower:
            best = max(best, 0.8)
            continue
        synonyms = RELATION_SYNONYMS.get(req, []) + RELATION_SYNONYMS.get(req_lower, [])
        if any(s.lower() in pred_lower or pred_lower in s.lower() for s in synonyms):
            best = max(best, 0.75)
    return best


def _normalize_type(entity_type: str) -> str:
    t = entity_type.lower()
    for canonical, aliases in TYPE_SYNONYMS.items():
        if t in aliases or t == canonical.lower():
            return canonical
    return entity_type


class PathScorer:
    def __init__(
        self,
        query_plan: QueryPlan,
        entities: dict,
        evidences: dict,
        config: dict,
    ) -> None:
        self.query_plan = query_plan
        self.entities = entities
        self.evidences = evidences
        self.config = config
        self.relation_match_weight = float(config.get("relation_match_weight", 0.35))
        self.node_relevance_weight = float(config.get("node_relevance_weight", 0.20))
        self.evidence_relevance_weight = float(config.get("evidence_relevance_weight", 0.20))
        self.community_relevance_weight = float(config.get("community_relevance_weight", 0.10))
        self.target_type_match_weight = float(config.get("target_type_match_weight", 0.10))
        self.path_length_penalty_weight = float(config.get("path_length_penalty_weight", 0.05))
        self.hub_penalty_weight = float(config.get("hub_penalty_weight", 0.05))
        self._query_tokens = _tokenize(query_plan.question)

    def score_paths(self, paths: list[ReasoningPath]) -> list[ReasoningPath]:
        if not paths:
            return []

        degrees = self._compute_degrees(paths)
        scored: list[ReasoningPath] = []
        for path in paths:
            breakdown = self._score_path(path, degrees)
            total = sum(breakdown.values())
            path.score = max(0.0, min(1.0, total))
            path.score_breakdown = breakdown
            scored.append(path)

        scored.sort(key=lambda p: p.score, reverse=True)
        return scored

    def _compute_degrees(self, paths: list[ReasoningPath]) -> dict[str, int]:
        degrees: dict[str, int] = {}
        for path in paths:
            for eid in path.entity_ids:
                degrees[eid] = degrees.get(eid, 0) + 1
        return degrees

    def _score_path(self, path: ReasoningPath, degrees: dict[str, int]) -> dict[str, float]:
        relation_match = self._relation_match(path)
        node_relevance = self._node_relevance(path)
        evidence_relevance = self._evidence_relevance(path)
        community_relevance = 0.5
        target_type_match = self._target_type_match(path)
        path_length_penalty = abs(len(path.triples) - self.query_plan.expected_hops) / max(
            self.query_plan.expected_hops, 1
        )
        hub_penalty = self._hub_penalty(path, degrees)

        return {
            "relation_match": self.relation_match_weight * relation_match,
            "node_relevance": self.node_relevance_weight * node_relevance,
            "evidence_relevance": self.evidence_relevance_weight * evidence_relevance,
            "community_relevance": self.community_relevance_weight * community_relevance,
            "target_type_match": self.target_type_match_weight * target_type_match,
            "path_length_penalty": -self.path_length_penalty_weight * path_length_penalty,
            "hub_penalty": -self.hub_penalty_weight * hub_penalty,
        }

    def _relation_match(self, path: ReasoningPath) -> float:
        if not path.triples:
            return 0.0
        required = self.query_plan.required_relations
        if not required:
            return 0.5

        triple_scores = [
            _relation_matches(t.predicate, required) for t in path.triples
        ]
        matched_required: set[str] = set()
        for req in required:
            if any(_relation_matches(t.predicate, [req]) >= 0.75 for t in path.triples):
                matched_required.add(req)

        coverage = len(matched_required) / len(required)
        avg_triple = sum(triple_scores) / len(triple_scores)
        return 0.6 * coverage + 0.4 * avg_triple

    def _node_relevance(self, path: ReasoningPath) -> float:
        texts: list[str] = []
        for eid in path.entity_ids:
            entity = self.entities.get(eid, {})
            texts.append(
                f"{entity.get('name', '')} {entity.get('description', '')} "
                f"{' '.join(entity.get('aliases') or [])}"
            )
        mentions = " ".join(self.query_plan.seed_entity_mentions)
        combined = " ".join(texts) + " " + mentions
        return _overlap_score(self._query_tokens, combined)

    def _evidence_relevance(self, path: ReasoningPath) -> float:
        texts: list[str] = []
        for triple in path.triples:
            for ev_id in triple.evidence_ids:
                ev = self.evidences.get(ev_id, {})
                if ev.get("text"):
                    texts.append(str(ev["text"]))
        if not texts:
            return 0.3
        return _overlap_score(self._query_tokens, " ".join(texts))

    def _target_type_match(self, path: ReasoningPath) -> float:
        target_type = self.query_plan.target_type
        if not target_type or target_type == "Unknown":
            return 0.5
        if not path.entity_ids:
            return 0.0
        last_id = path.entity_ids[-1]
        entity = self.entities.get(last_id, {})
        entity_type = _normalize_type(str(entity.get("type", "")))
        target_norm = _normalize_type(target_type)
        if entity_type.lower() == target_norm.lower():
            return 1.0
        aliases = TYPE_SYNONYMS.get(target_norm, set())
        if entity_type.lower() in aliases:
            return 0.9
        return 0.2

    def _hub_penalty(self, path: ReasoningPath, degrees: dict[str, int]) -> float:
        if not path.entity_ids:
            return 0.0
        max_degree = max(degrees.get(eid, 1) for eid in path.entity_ids)
        if max_degree <= 2:
            return 0.0
        return min(1.0, (max_degree - 2) / 10.0)
