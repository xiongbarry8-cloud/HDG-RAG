"""Query analysis for graph-walk compression."""

from __future__ import annotations

import logging
import re

from src.compression.graph_walk_schema import QueryPlan
from src.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)

RELATION_KEYWORDS: dict[str, list[str]] = {
    "directedBy": ["导演", "执导", "director", "directed", "directedBy"],
    "bornIn": ["出生", "出生地", "born", "birthplace", "birth place", "bornIn"],
    "writtenBy": ["作者", "写作", "written by", "writer", "writtenBy"],
    "authorOf": ["作者", "著作", "author", "authorOf"],
    "uses": ["使用", "采用", "uses", "use", "adopts"],
    "methodUses": ["方法", "使用", "methodUses", "employs"],
    "evaluatedOn": ["数据集", "评测", "benchmark", "dataset", "evaluatedOn"],
    "measuredBy": ["指标", "metric", "measuredBy"],
    "partOf": ["属于", "组成部分", "part of", "partOf", "belongsTo"],
    "isA": ["是", "是一种", "is a", "isA"],
    "locatedIn": ["位于", "地点", "located", "location", "locatedIn"],
    "stars": ["主演", "stars", "starredIn", "starred"],
}

TARGET_TYPE_KEYWORDS: dict[str, list[str]] = {
    "Location": ["城市", "地点", "哪里", "出生地", "city", "location", "place"],
    "Person": ["谁", "人物", "person", "author", "director"],
    "Organization": ["公司", "机构", "organization"],
    "Method": ["方法", "method", "algorithm"],
    "Dataset": ["数据集", "dataset", "benchmark"],
    "Metric": ["指标", "metric"],
    "Concept": ["概念", "concept"],
    "Date": ["时间", "日期", "when", "date"],
    "Number": ["多少", "数量", "number"],
}


def _extract_quoted(text: str) -> list[str]:
    return re.findall(r"[\"'「『]([^\"'」』]+)[\"'」』]", text)


def _extract_english_phrases(text: str) -> list[str]:
    phrases: list[str] = []
    for match in re.finditer(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b", text):
        phrases.append(match.group(0))
    for match in re.finditer(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", text):
        token = match.group(0)
        if token not in phrases:
            phrases.append(token)
    return phrases


def _rule_based_analyze(question: str, default_expected_hops: int = 2) -> QueryPlan:
    mentions: list[str] = []
    mentions.extend(_extract_quoted(question))
    mentions.extend(_extract_english_phrases(question))

    required_relations: list[str] = []
    q_lower = question.lower()
    for relation, keywords in RELATION_KEYWORDS.items():
        if any(kw.lower() in q_lower or kw in question for kw in keywords):
            if relation not in required_relations:
                required_relations.append(relation)

    target_type = "Unknown"
    for ttype, keywords in TARGET_TYPE_KEYWORDS.items():
        if any(kw.lower() in q_lower or kw in question for kw in keywords):
            target_type = ttype
            break

    question_type = "unknown"
    if len(required_relations) >= 2 or ("导演" in question and "出生" in question):
        question_type = "bridge"
    elif len(required_relations) == 1:
        question_type = "single-hop"
    elif len(required_relations) > 2:
        question_type = "multi-hop"

    expected_hops = max(default_expected_hops, len(required_relations) or default_expected_hops)
    if question_type == "bridge":
        expected_hops = max(expected_hops, 2)

    deduped: list[str] = []
    seen: set[str] = set()
    for m in mentions:
        key = m.strip()
        if key and key.lower() not in seen:
            seen.add(key.lower())
            deduped.append(key)

    return QueryPlan(
        question=question,
        question_type=question_type,
        seed_entity_mentions=deduped,
        required_relations=required_relations,
        target_type=target_type,
        expected_hops=expected_hops,
    )


def build_query_analysis_prompt(question: str) -> str:
    return f"""You are a query planner for a graph-based retrieval system.

Given a user question, extract a structured query plan.

Return strict JSON only.

Fields:
- question_type: one of ["single-hop", "bridge", "multi-hop", "comparison", "unknown"]
- seed_entity_mentions: entity names explicitly mentioned in the question
- required_relations: relation names or relation intents needed to answer the question
- target_type: expected answer type, such as Person, Location, Organization, Method, Dataset, Metric, Concept, Date, Number, Unknown
- expected_hops: estimated number of graph hops needed

Rules:
1. Only include seed entities explicitly mentioned in the question.
2. Use concise English relation names, such as directedBy, bornIn, authorOf, evaluatedOn, methodUses, partOf, locatedIn.
3. If uncertain, use broad relation intent words.
4. Output strict JSON only.

Question:
{question}"""


class QueryAnalyzer:
    def __init__(self, llm_client: BaseLLMClient | None, config: dict) -> None:
        self.llm_client = llm_client
        self.config = config

    def analyze(self, question: str) -> QueryPlan:
        use_llm = bool(self.config.get("use_llm", True))
        if use_llm and self.llm_client is not None:
            try:
                raw = self.llm_client.generate_json(
                    build_query_analysis_prompt(question),
                    temperature=float(self.config.get("llm_temperature", 0.0)),
                    max_tokens=int(self.config.get("llm_max_tokens", 1024)),
                    context_id="query_analysis",
                )
                if isinstance(raw, dict):
                    return QueryPlan(
                        question=question,
                        question_type=str(raw.get("question_type", "unknown")),
                        seed_entity_mentions=list(raw.get("seed_entity_mentions", []) or []),
                        required_relations=list(raw.get("required_relations", []) or []),
                        target_type=str(raw.get("target_type", "")),
                        expected_hops=int(raw.get("expected_hops", self.config.get("default_expected_hops", 2))),
                    )
            except Exception as exc:
                logger.warning("Query analysis LLM failed, using rule fallback: %s", exc)

        return _rule_based_analyze(
            question,
            default_expected_hops=int(self.config.get("default_expected_hops", 2)),
        )
