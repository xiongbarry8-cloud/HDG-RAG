"""Tests for directory navigator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NavigationConfig
from src.llm.base import BaseLLMClient
from src.navigation.directory_navigator import DirectoryNavigator
from src.schema.community import Community, DirectoryCard


class FakeLLMClient(BaseLLMClient):
    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.call_count = 0
        self.last_prompt = ""

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        raise NotImplementedError

    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        *,
        failed_output_dir: str | None = None,
        context_id: str | None = None,
    ) -> dict:
        self.last_prompt = prompt
        if self.call_count >= len(self.responses):
            return {"selected_communities": []}
        resp = self.responses[self.call_count]
        self.call_count += 1
        return resp


def _mock_hierarchy() -> tuple[list[Community], list[DirectoryCard]]:
    communities = [
        Community(
            community_id="COMM_ROOT",
            level=0,
            title="Root",
            entity_ids=["E1", "E2", "E3"],
            children=["COMM_L1_FILM", "COMM_L1_BIO"],
            is_leaf=False,
        ),
        Community(
            community_id="COMM_L1_FILM",
            level=1,
            title="Film Knowledge",
            entity_ids=["E1"],
            parent="COMM_ROOT",
            children=["COMM_L2_DIRECTOR"],
            neighbor_communities=["COMM_L1_BIO"],
            is_leaf=False,
        ),
        Community(
            community_id="COMM_L1_BIO",
            level=1,
            title="Biography Knowledge",
            entity_ids=["E2"],
            parent="COMM_ROOT",
            children=["COMM_L2_BIRTHPLACE"],
            neighbor_communities=["COMM_L1_FILM"],
            is_leaf=False,
        ),
        Community(
            community_id="COMM_L2_DIRECTOR",
            level=2,
            title="Films and Directors",
            entity_ids=["E1"],
            parent="COMM_L1_FILM",
            children=[],
            is_leaf=True,
        ),
        Community(
            community_id="COMM_L2_BIRTHPLACE",
            level=2,
            title="Birthplace Relations",
            entity_ids=["E2"],
            parent="COMM_L1_BIO",
            children=[],
            is_leaf=True,
        ),
    ]
    cards = [
        DirectoryCard(
            community_id=c.community_id,
            level=c.level,
            title=c.title,
            summary=f"Summary for {c.title}",
            keywords=[c.title.split()[0].lower()],
            useful_for=[f"finding {c.title.lower()}"],
            representative_entities=["Inception"] if "Film" in c.title or "Director" in c.title else ["London"],
            parent=c.parent,
            children=list(c.children),
            neighbor_communities=list(c.neighbor_communities),
            is_leaf=c.is_leaf,
        )
        for c in communities
    ]
    return communities, cards


def _navigator(
    llm: FakeLLMClient,
    config: NavigationConfig | None = None,
) -> DirectoryNavigator:
    communities, cards = _mock_hierarchy()
    return DirectoryNavigator(
        llm_client=llm,
        communities=communities,
        directory_cards=cards,
        directory_index_graph={"nodes": [], "edges": []},
        config=config or NavigationConfig(
            max_depth=3,
            beam_size=3,
            min_confidence=0.3,
            fallback_enabled=True,
            allow_intermediate_candidates=True,
        ),
    )


def test_basic_navigation():
    llm = FakeLLMClient(
        [
            {
                "selected_communities": [
                    {
                        "community_id": "COMM_L1_FILM",
                        "reason": "Question starts from a film.",
                        "confidence": 0.9,
                    }
                ]
            },
            {
                "selected_communities": [
                    {
                        "community_id": "COMM_L2_DIRECTOR",
                        "reason": "Need director info.",
                        "confidence": 0.91,
                    }
                ]
            },
        ]
    )
    result, trace = _navigator(llm).navigate("Who directed Inception?")
    assert len(trace.steps) >= 2
    assert "COMM_L2_DIRECTOR" in trace.final_candidate_communities
    ids = {c.community_id for c in result.candidate_communities}
    assert "COMM_L2_DIRECTOR" in ids
    assert "FAKE_COMM" not in ids


def test_invalid_community_id_filtered_with_fallback():
    llm = FakeLLMClient(
        [
            {
                "selected_communities": [
                    {
                        "community_id": "FAKE_COMM",
                        "reason": "bad",
                        "confidence": 0.9,
                    }
                ]
            }
        ]
    )
    result, trace = _navigator(llm).navigate("Inception director birthplace")
    assert trace.steps
    assert trace.steps[0].fallback_used is True
    assert result.candidate_communities or trace.steps[0].fallback_selected


def test_low_confidence_filtered():
    llm = FakeLLMClient(
        [
            {
                "selected_communities": [
                    {
                        "community_id": "COMM_L1_FILM",
                        "reason": "low",
                        "confidence": 0.1,
                    }
                ]
            }
        ]
    )
    config = NavigationConfig(min_confidence=0.3, fallback_enabled=True, beam_size=2)
    result, trace = _navigator(llm, config).navigate("Inception film")
    assert trace.steps[0].fallback_used is True


def test_candidate_trim_before_llm():
    communities = [
        Community(
            community_id="COMM_ROOT",
            level=0,
            children=[f"COMM_L1_{i:04d}" for i in range(25)],
            is_leaf=False,
        ),
    ] + [
        Community(
            community_id=f"COMM_L1_{i:04d}",
            level=1,
            title=f"Topic {i}",
            parent="COMM_ROOT",
            children=[],
            is_leaf=True,
        )
        for i in range(25)
    ]
    cards = []
    for c in communities:
        idx = c.community_id.split("_")[-1] if c.level == 1 else "root"
        if c.community_id == "COMM_L1_0003":
            keywords = ["topic", "3", "film"]
            summary = "topic 3 film knowledge"
        elif c.level == 1:
            keywords = [f"unrelated{idx}"]
            summary = f"unrelated topic {idx}"
        else:
            keywords = ["root"]
            summary = "root"
        cards.append(
            DirectoryCard(
                community_id=c.community_id,
                level=c.level,
                title=c.title or "Root",
                keywords=keywords,
                summary=summary,
                parent=c.parent,
                children=list(c.children),
                is_leaf=c.is_leaf,
            )
        )
    llm = FakeLLMClient(
        [
            {
                "selected_communities": [
                    {
                        "community_id": "COMM_L1_0003",
                        "reason": "topic 3",
                        "confidence": 0.9,
                    }
                ]
            }
        ]
    )
    nav = DirectoryNavigator(
        llm_client=llm,
        communities=communities,
        directory_cards=cards,
        directory_index_graph={},
        config=NavigationConfig(max_candidates_per_step=5, fallback_enabled=False),
    )
    trace = nav.navigate("topic 3 film")[1]
    assert trace.steps
    assert len(trace.steps[0].available_candidates) == 25
    assert llm.call_count == 1
    start = llm.last_prompt.index("Candidate Directory Cards:\n") + len(
        "Candidate Directory Cards:\n"
    )
    end = llm.last_prompt.index("\n\nReturn JSON format:")
    prompt_cards = json.loads(llm.last_prompt[start:end])
    assert len(prompt_cards) == 5


def test_leaf_stop():
    llm = FakeLLMClient(
        [
            {
                "selected_communities": [
                    {
                        "community_id": "COMM_L1_FILM",
                        "reason": "film",
                        "confidence": 0.9,
                    }
                ]
            },
            {
                "selected_communities": [
                    {
                        "community_id": "COMM_L2_DIRECTOR",
                        "reason": "director leaf",
                        "confidence": 0.95,
                    }
                ]
            },
        ]
    )
    config = NavigationConfig(stop_when_leaf=True, max_depth=5)
    _, trace = _navigator(llm, config).navigate("Inception director")
    assert "COMM_L2_DIRECTOR" in trace.final_candidate_communities
    assert len(trace.steps) <= 3
