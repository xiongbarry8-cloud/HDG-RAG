"""Relation extraction from chunks via LLM."""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from src.config import AppConfig
from src.llm.base import BaseLLMClient
from src.llm.json_utils import JSONParseError
from src.prompts.relation_extraction import build_relation_extraction_prompt
from src.schema.chunk import Chunk
from src.schema.entity import EntityCandidate
from src.schema.relation import RelationCandidate
from src.storage.jsonl_store import append_jsonl, read_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RelationExtractor:
    def __init__(self, config: AppConfig, llm_client: BaseLLMClient) -> None:
        self.config = config
        self.llm = llm_client
        self.failed_dir: str | None = None

    def set_failed_output_dir(self, path: Path) -> None:
        self.failed_dir = str(path / "failed_llm_outputs")

    def extract_chunk(
        self,
        chunk: Chunk,
        entities: list[EntityCandidate],
    ) -> list[RelationCandidate]:
        entity_names = list({e.name for e in entities if e.chunk_id == chunk.chunk_id})
        if not entity_names:
            return []

        prompt = build_relation_extraction_prompt(chunk.text, entity_names)
        result = self.llm.generate_json(
            prompt,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            failed_output_dir=self.failed_dir,
            context_id=f"relation_{chunk.chunk_id}",
        )
        if not isinstance(result, list):
            raise JSONParseError("Relation extraction output must be a JSON array")

        candidates: list[RelationCandidate] = []
        for item in result:
            if not isinstance(item, dict):
                continue
            subject = str(item.get("subject", "")).strip()
            obj = str(item.get("object", "")).strip()
            predicate = str(item.get("predicate", "")).strip()
            if not subject or not obj or not predicate:
                continue
            candidates.append(
                RelationCandidate(
                    chunk_id=chunk.chunk_id,
                    subject=subject,
                    predicate=predicate,
                    object=obj,
                    description=str(item.get("description", "")),
                    evidence=str(item.get("evidence", "")),
                    confidence=float(item.get("confidence", 0.0)),
                )
            )
        return candidates

    def extract_all(
        self,
        chunks: list[Chunk],
        entity_candidates: list[EntityCandidate],
        output_path: Path,
        errors_path: Path,
        resume: bool = False,
    ) -> list[RelationCandidate]:
        all_candidates: list[RelationCandidate] = []
        processed: set[str] = set()
        if resume and output_path.exists():
            for row in read_jsonl(output_path):
                cand = RelationCandidate.model_validate(row)
                all_candidates.append(cand)
                processed.add(cand.chunk_id)

        failures = 0
        for chunk in tqdm(chunks, desc="Relation extraction"):
            if chunk.chunk_id in processed:
                continue
            try:
                candidates = self.extract_chunk(chunk, entity_candidates)
                for c in candidates:
                    append_jsonl(output_path, c.model_dump())
                    all_candidates.append(c)
                processed.add(chunk.chunk_id)
            except Exception as exc:
                failures += 1
                logger.warning("Relation extraction failed for %s: %s", chunk.chunk_id, exc)
                append_jsonl(
                    errors_path,
                    {
                        "stage": "relation_extraction",
                        "chunk_id": chunk.chunk_id,
                        "error": str(exc),
                    },
                )

        logger.info("Relation extraction done: %d candidates, %d failures", len(all_candidates), failures)
        return all_candidates
