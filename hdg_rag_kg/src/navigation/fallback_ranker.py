"""Rule-based fallback ranking for directory navigation."""

from __future__ import annotations

import re
from collections import Counter

from src.navigation.navigation_schema import LLMSelection, NavigationCandidate


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", text) if len(t) > 1}


def _overlap_score(query_tokens: set[str], text: str) -> float:
    if not query_tokens or not text:
        return 0.0
    doc_tokens = _tokenize(text)
    if not doc_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens | doc_tokens)


def _keyword_overlap(question: str, keywords: list[str]) -> float:
    return _overlap_score(_tokenize(question), " ".join(keywords))


def _text_overlap(question: str, title: str, summary: str) -> float:
    return _overlap_score(_tokenize(question), f"{title} {summary}")


def _useful_for_overlap(question: str, useful_for: list[str]) -> float:
    return _overlap_score(_tokenize(question), " ".join(useful_for))


def _entity_overlap(question: str, entities: list[str]) -> float:
    q = question.lower()
    if not entities:
        return 0.0
    hits = sum(1 for e in entities if e.lower() in q)
    return hits / len(entities)


class FallbackRanker:
    def __init__(self, method: str = "keyword_tfidf") -> None:
        self.method = method

    def rank(
        self,
        question: str,
        candidates: list[NavigationCandidate],
        top_k: int,
    ) -> list[LLMSelection]:
        if not candidates or top_k <= 0:
            return []

        scored: list[tuple[float, NavigationCandidate]] = []
        for card in candidates:
            score = (
                0.4 * _keyword_overlap(question, card.keywords)
                + 0.3 * _text_overlap(question, card.title, card.summary)
                + 0.2 * _useful_for_overlap(question, card.useful_for)
                + 0.1 * _entity_overlap(question, card.representative_entities)
            )
            scored.append((score, card))

        scored.sort(key=lambda x: x[0], reverse=True)
        selections: list[LLMSelection] = []
        for score, card in scored[:top_k]:
            if score <= 0:
                continue
            selections.append(
                LLMSelection(
                    community_id=card.community_id,
                    reason="Selected by fallback keyword ranker.",
                    confidence=min(max(score, 0.0), 1.0),
                )
            )
        return selections

    def trim_candidates(
        self,
        question: str,
        candidates: list[NavigationCandidate],
        max_candidates: int,
    ) -> list[NavigationCandidate]:
        if len(candidates) <= max_candidates:
            return candidates
        ranked = self.rank(
            question,
            candidates,
            top_k=max_candidates,
        )
        keep_ids = {s.community_id for s in ranked}
        ordered = [c for c in candidates if c.community_id in keep_ids]
        if len(ordered) < max_candidates:
            for c in candidates:
                if c.community_id not in keep_ids:
                    ordered.append(c)
                if len(ordered) >= max_candidates:
                    break
        return ordered[:max_candidates]
