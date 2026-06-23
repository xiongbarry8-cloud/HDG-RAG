"""Seed entity identification for graph-walk compression."""

from __future__ import annotations

import difflib
import re

from src.compression.graph_walk_schema import QueryPlan, SeedEntity


class SeedIdentifier:
    FUZZY_THRESHOLD = 0.85

    def __init__(self, entities: dict[str, dict]) -> None:
        self.entities = entities

    def identify(
        self,
        question: str,
        query_plan: QueryPlan,
        candidate_entity_ids: set[str] | None = None,
    ) -> list[SeedEntity]:
        mentions = list(query_plan.seed_entity_mentions)
        if not mentions:
            mentions = self._mentions_from_question(question)

        seeds: list[SeedEntity] = []
        seen_ids: set[str] = set()

        search_sets = []
        if candidate_entity_ids:
            search_sets.append(candidate_entity_ids)
        search_sets.append(set(self.entities.keys()))

        for mention in mentions:
            mention = mention.strip()
            if not mention:
                continue
            found = self._match_mention(mention, search_sets, seen_ids)
            if found:
                seeds.append(found)
                seen_ids.add(found.entity_id)

        if not seeds:
            for search_ids in search_sets:
                found = self._match_mention_in_entities(question, search_ids, seen_ids)
                if found:
                    seeds.append(found)
                    seen_ids.add(found.entity_id)
                    break

        seeds.sort(key=lambda s: (-s.score, s.match_type))
        return seeds

    def _mentions_from_question(self, question: str) -> list[str]:
        mentions: list[str] = []
        mentions.extend(re.findall(r"[\"'「『]([^\"'」』]+)[\"'」』]", question))
        mentions.extend(
            re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b", question)
        )
        return mentions

    def _match_mention(
        self,
        mention: str,
        search_sets: list[set[str]],
        seen_ids: set[str],
    ) -> SeedEntity | None:
        for search_ids in search_sets:
            result = self._best_match(mention, search_ids, seen_ids)
            if result:
                return result
        return None

    def _match_mention_in_entities(
        self,
        question: str,
        search_ids: set[str],
        seen_ids: set[str],
    ) -> SeedEntity | None:
        best: SeedEntity | None = None
        q_lower = question.lower()
        for entity_id in search_ids:
            entity = self.entities.get(entity_id)
            if not entity or entity_id in seen_ids:
                continue
            name = str(entity.get("name", ""))
            if not name:
                continue
            if name.lower() in q_lower or name in question:
                candidate = SeedEntity(
                    entity_id=entity_id,
                    name=name,
                    match_type="exact",
                    score=1.0,
                )
                if best is None or candidate.score > best.score:
                    best = candidate
        return best

    def _best_match(
        self,
        mention: str,
        search_ids: set[str],
        seen_ids: set[str],
    ) -> SeedEntity | None:
        mention_lower = mention.lower()
        best: SeedEntity | None = None

        for entity_id in search_ids:
            entity = self.entities.get(entity_id)
            if not entity or entity_id in seen_ids:
                continue
            name = str(entity.get("name", ""))
            aliases = entity.get("aliases") or []
            if isinstance(aliases, str):
                aliases = [aliases]

            candidates: list[tuple[str, str, float]] = []
            if name:
                if name == mention:
                    candidates.append(("exact", name, 1.0))
                elif name.lower() == mention_lower:
                    candidates.append(("case_insensitive", name, 0.98))
                elif mention_lower in name.lower() or name.lower() in mention_lower:
                    candidates.append(("substring", name, 0.9))

            for alias in aliases:
                alias_str = str(alias)
                if alias_str == mention:
                    candidates.append(("alias", name, 0.95))
                elif alias_str.lower() == mention_lower:
                    candidates.append(("alias", name, 0.93))

            if name:
                ratio = difflib.SequenceMatcher(None, mention_lower, name.lower()).ratio()
                if ratio >= self.FUZZY_THRESHOLD:
                    candidates.append(("fuzzy", name, ratio * 0.9))

            for match_type, display_name, score in candidates:
                seed = SeedEntity(
                    entity_id=entity_id,
                    name=display_name,
                    match_type=match_type,
                    score=score,
                )
                if best is None or score > best.score:
                    best = seed
        return best
