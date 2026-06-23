"""Prompt templates for hierarchical directory navigation."""

from __future__ import annotations

import json

from src.navigation.navigation_schema import NavigationCandidate


def candidate_to_prompt_dict(candidate: NavigationCandidate) -> dict:
    return {
        "community_id": candidate.community_id,
        "level": candidate.level,
        "title": candidate.title,
        "summary": candidate.summary,
        "keywords": candidate.keywords,
        "useful_for": candidate.useful_for,
        "representative_entities": candidate.representative_entities,
        "representative_relations": candidate.representative_relations,
        "children": candidate.children,
        "is_leaf": candidate.is_leaf,
    }


def build_navigation_prompt(
    question: str,
    candidates: list[NavigationCandidate],
    beam_size: int,
) -> str:
    cards_json = json.dumps(
        [candidate_to_prompt_dict(c) for c in candidates],
        ensure_ascii=False,
        indent=2,
    )
    return f"""You are a hierarchical directory navigator for a Graph-RAG system.

Your task is to read the user's question and select the most relevant directory communities from the given candidate directory cards.

Important rules:
1. You must only select community_id values that appear in the candidate list.
2. Do not invent new community_id values.
3. Select at most {beam_size} communities.
4. Prefer communities that are useful for locating the information needed to answer the question.
5. For multi-hop questions, you may select multiple communities if different reasoning steps require different knowledge areas.
6. If the question requires information across domains, select all necessary communities.
7. If none of the candidates are relevant, return an empty selected_communities list.
8. Output strict JSON only. Do not output explanations outside JSON.

User Question:
{question}

Candidate Directory Cards:
{cards_json}

Return JSON format:
{{
  "selected_communities": [
    {{
      "community_id": "...",
      "reason": "...",
      "confidence": 0.0
    }}
  ],
  "expand_next": true,
  "missing_information": ["..."],
  "reasoning_summary": "..."
}}"""
