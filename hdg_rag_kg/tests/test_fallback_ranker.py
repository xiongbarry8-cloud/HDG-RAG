"""Tests for fallback ranker."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.navigation.fallback_ranker import FallbackRanker
from src.navigation.navigation_schema import NavigationCandidate


def _cards() -> list[NavigationCandidate]:
    return [
        NavigationCandidate(
            community_id="COMM_FILM",
            level=1,
            title="Film Knowledge",
            summary="Films directors actors",
            keywords=["film", "director", "Inception"],
            useful_for=["finding who directed a film"],
            representative_entities=["Inception", "Christopher Nolan"],
        ),
        NavigationCandidate(
            community_id="COMM_BIO",
            level=1,
            title="Biography",
            summary="Birthplaces education",
            keywords=["birthplace", "London"],
            useful_for=["finding where someone was born"],
            representative_entities=["London"],
        ),
        NavigationCandidate(
            community_id="COMM_TECH",
            level=1,
            title="Graph Algorithms",
            summary="NetworkX graph analysis",
            keywords=["networkx", "graph"],
        ),
    ]


def test_fallback_ranker_prefers_relevant_card():
    ranker = FallbackRanker()
    results = ranker.rank("Inception director film", _cards(), top_k=2)
    assert results
    assert results[0].community_id == "COMM_FILM"
    assert results[0].confidence > 0


def test_fallback_ranker_empty_candidates():
    ranker = FallbackRanker()
    assert ranker.rank("question", [], top_k=3) == []


def test_fallback_ranker_top_k():
    ranker = FallbackRanker()
    results = ranker.rank("Inception director film birthplace London", _cards(), top_k=1)
    assert len(results) == 1


def test_trim_candidates():
    ranker = FallbackRanker()
    cards = _cards() + [
        NavigationCandidate(
            community_id=f"COMM_X{i}",
            level=1,
            title=f"Other {i}",
            keywords=[f"topic{i}"],
        )
        for i in range(10)
    ]
    trimmed = ranker.trim_candidates("Inception film", cards, max_candidates=3)
    assert len(trimmed) == 3
