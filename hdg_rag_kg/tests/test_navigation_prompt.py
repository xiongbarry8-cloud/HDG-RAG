"""Tests for navigation prompt."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.navigation.navigation_prompt import build_navigation_prompt
from src.navigation.navigation_schema import NavigationCandidate


def test_navigation_prompt_contains_question_and_candidates():
    candidates = [
        NavigationCandidate(
            community_id="COMM_L1_0001",
            level=1,
            title="Film Knowledge",
            summary="Films and directors",
            keywords=["film"],
            children=["COMM_L2_0001"],
        )
    ]
    prompt = build_navigation_prompt("Inception director birthplace?", candidates, beam_size=2)
    assert "Inception director birthplace?" in prompt
    assert "COMM_L1_0001" in prompt
    assert "Film Knowledge" in prompt
    assert "selected_communities" in prompt
