"""LLM-guided hierarchical directory navigation."""

from __future__ import annotations

from src.config import NavigationConfig
from src.llm.base import BaseLLMClient
from src.llm.json_utils import JSONParseError
from src.navigation.fallback_ranker import FallbackRanker
from src.navigation.navigation_prompt import build_navigation_prompt
from src.navigation.navigation_schema import (
    CandidateCommunitiesResult,
    CandidateCommunity,
    LLMSelection,
    NavigationCandidate,
    NavigationDecision,
    NavigationStep,
    NavigationTrace,
)
from src.schema.community import Community, DirectoryCard
from src.utils.logging import get_logger

logger = get_logger(__name__)

ROOT_ID = "COMM_ROOT"


class DirectoryNavigator:
    def __init__(
        self,
        llm_client: BaseLLMClient,
        communities: list[Community],
        directory_cards: list[DirectoryCard],
        directory_index_graph: dict,
        config: NavigationConfig,
        *,
        failed_output_dir: str | None = None,
    ) -> None:
        self.llm = llm_client
        self.communities = communities
        self.directory_cards = directory_cards
        self.directory_index_graph = directory_index_graph
        self.config = config
        self.failed_output_dir = failed_output_dir

        self.community_map = {c.community_id: c for c in communities}
        self.card_map = {c.community_id: c for c in directory_cards}
        self.fallback = FallbackRanker(method=config.fallback_method)

    def navigate(self, question: str) -> tuple[CandidateCommunitiesResult, NavigationTrace]:
        trace = NavigationTrace(
            question=question,
            start_community=self.config.start_community,
            max_depth=self.config.max_depth,
            beam_size=self.config.beam_size,
        )

        visited: set[str] = set()
        candidate_pool: dict[str, CandidateCommunity] = {}
        current_frontier = [self.config.start_community]
        visited.add(self.config.start_community)

        for step_id in range(self.config.max_depth):
            if not current_frontier:
                break

            frontier_level = self._frontier_level(current_frontier)
            raw_candidates = self._get_next_candidates(current_frontier, visited)
            if not raw_candidates:
                break

            prompt_candidates = raw_candidates
            if len(prompt_candidates) > self.config.max_candidates_per_step:
                prompt_candidates = self.fallback.trim_candidates(
                    question,
                    raw_candidates,
                    self.config.max_candidates_per_step,
                )

            llm_selected: list[LLMSelection] = []
            fallback_selected: list[LLMSelection] = []
            fallback_used = False

            try:
                decision = self._call_llm(question, prompt_candidates, step_id)
                llm_selected = decision.selected_communities
                expand_next = decision.expand_next
            except Exception as exc:
                logger.warning("Navigation LLM failed at step %s: %s", step_id, exc)
                llm_selected = []
                expand_next = True

            if not llm_selected and self.config.fallback_enabled:
                fallback_selected = self.fallback.rank(
                    question,
                    raw_candidates,
                    top_k=self.config.beam_size,
                )
                llm_selected = fallback_selected
                fallback_used = True

            if not llm_selected:
                break

            next_frontier: list[str] = []
            all_leaf_selected = True

            for sel in llm_selected:
                visited.add(sel.community_id)
                card = self.card_map.get(sel.community_id)
                comm = self.community_map.get(sel.community_id)
                if not card or not comm:
                    continue

                self._add_candidate(candidate_pool, sel, card, step_id)

                if expand_next and card.children and not (self.config.stop_when_leaf and card.is_leaf):
                    all_leaf_selected = False
                    if sel.community_id not in next_frontier:
                        next_frontier.append(sel.community_id)

            step = NavigationStep(
                step_id=step_id,
                level=frontier_level,
                current_frontier=list(current_frontier),
                available_candidates=[
                    {
                        "community_id": c.community_id,
                        "title": c.title,
                        "level": c.level,
                    }
                    for c in raw_candidates
                ],
                llm_selected=llm_selected,
                fallback_selected=fallback_selected,
                fallback_used=fallback_used,
                next_frontier=sorted(set(next_frontier)),
            )
            trace.steps.append(step)

            if self.config.stop_when_leaf and all_leaf_selected:
                break
            if not next_frontier:
                break

            current_frontier = sorted(set(next_frontier))

        final_ids = self._finalize_candidates(candidate_pool)
        trace.final_candidate_communities = final_ids

        result = CandidateCommunitiesResult(
            question=question,
            candidate_communities=[
                candidate_pool[cid] for cid in final_ids if cid in candidate_pool
            ],
        )
        return result, trace

    def _frontier_level(self, frontier: list[str]) -> int:
        levels = [self.community_map[c].level for c in frontier if c in self.community_map]
        return max(levels) if levels else 0

    def _get_next_candidates(
        self,
        current_frontier: list[str],
        visited: set[str],
    ) -> list[NavigationCandidate]:
        candidate_ids: list[str] = []

        for comm_id in current_frontier:
            comm = self.community_map.get(comm_id)
            if not comm:
                continue
            for child_id in comm.children:
                if child_id not in visited and child_id != ROOT_ID:
                    candidate_ids.append(child_id)

            if self.config.include_neighbors:
                for nb_id in comm.neighbor_communities[: self.config.neighbor_top_k]:
                    if nb_id not in visited and nb_id != ROOT_ID:
                        candidate_ids.append(nb_id)

        # dedupe preserving order
        seen: set[str] = set()
        unique_ids: list[str] = []
        for cid in candidate_ids:
            if cid not in seen:
                seen.add(cid)
                unique_ids.append(cid)

        return [self._to_navigation_candidate(cid) for cid in unique_ids if cid in self.card_map]

    def _to_navigation_candidate(self, community_id: str) -> NavigationCandidate:
        card = self.card_map[community_id]
        comm = self.community_map.get(community_id)
        return NavigationCandidate(
            community_id=card.community_id,
            level=card.level,
            title=card.title,
            summary=card.summary,
            keywords=list(card.keywords),
            useful_for=list(card.useful_for),
            representative_entities=list(card.representative_entities),
            representative_relations=list(card.representative_relations),
            parent=card.parent,
            children=list(card.children),
            neighbor_communities=list(card.neighbor_communities),
            is_leaf=card.is_leaf,
        )

    def _call_llm(
        self,
        question: str,
        candidates: list[NavigationCandidate],
        step_id: int,
    ) -> NavigationDecision:
        prompt = build_navigation_prompt(question, candidates, self.config.beam_size)
        raw = self.llm.generate_json(
            prompt,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
            failed_output_dir=self.failed_output_dir,
            context_id=f"navigation_step_{step_id}",
        )
        if not isinstance(raw, dict):
            raise JSONParseError("Navigation output must be a JSON object")
        valid_ids = {c.community_id for c in candidates}
        return self._validate_llm_decision(raw, valid_ids)

    def _validate_llm_decision(
        self,
        raw_decision: dict,
        valid_candidate_ids: set[str],
    ) -> NavigationDecision:
        selected_raw = raw_decision.get("selected_communities", [])
        if not isinstance(selected_raw, list):
            selected_raw = []

        selections: list[LLMSelection] = []
        for item in selected_raw:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("community_id", "")).strip()
            if cid not in valid_candidate_ids:
                continue
            confidence = item.get("confidence", 0.5)
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = 0.5
            confidence = min(max(confidence, 0.0), 1.0)
            if confidence < self.config.min_confidence:
                continue
            selections.append(
                LLMSelection(
                    community_id=cid,
                    reason=str(item.get("reason", "")),
                    confidence=confidence,
                )
            )
            if len(selections) >= self.config.beam_size:
                break

        expand_next = raw_decision.get("expand_next", True)
        if not isinstance(expand_next, bool):
            expand_next = True

        missing = raw_decision.get("missing_information", [])
        if not isinstance(missing, list):
            missing = []

        return NavigationDecision(
            selected_communities=selections,
            expand_next=expand_next,
            missing_information=[str(m) for m in missing],
            reasoning_summary=str(raw_decision.get("reasoning_summary", "")),
        )

    def _add_candidate(
        self,
        pool: dict[str, CandidateCommunity],
        selection: LLMSelection,
        card: DirectoryCard,
        step_id: int,
    ) -> None:
        if not self.config.allow_intermediate_candidates and not card.is_leaf:
            return

        existing = pool.get(selection.community_id)
        candidate = CandidateCommunity(
            community_id=selection.community_id,
            level=card.level,
            title=card.title,
            score=selection.confidence,
            selection_reason=selection.reason,
            source_step=step_id,
            is_leaf=card.is_leaf,
        )
        if existing is None or candidate.score > existing.score:
            pool[selection.community_id] = candidate

    def _finalize_candidates(
        self,
        pool: dict[str, CandidateCommunity],
    ) -> list[str]:
        items = list(pool.values())
        items.sort(
            key=lambda c: (
                -c.score,
                -c.level,
                0 if c.is_leaf else 1,
                -c.source_step,
            )
        )
        return [c.community_id for c in items]
