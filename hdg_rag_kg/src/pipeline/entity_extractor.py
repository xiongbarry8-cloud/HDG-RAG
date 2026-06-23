"""Entity extraction from chunks via LLM."""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from src.config import AppConfig
from src.llm.base import BaseLLMClient
from src.llm.json_utils import JSONParseError
from src.prompts.entity_extraction import build_entity_extraction_prompt
from src.schema.chunk import Chunk
from src.schema.entity import EntityCandidate
from src.storage.jsonl_store import append_jsonl, read_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)


class EntityExtractor:
    def __init__(self, config: AppConfig, llm_client: BaseLLMClient) -> None:
        self.config = config
        self.llm = llm_client
        self.failed_dir: str | None = None

    def set_failed_output_dir(self, path: Path) -> None:
        self.failed_dir = str(path / "failed_llm_outputs")

    def extract_chunk(self, chunk: Chunk) -> list[EntityCandidate]:
        prompt = build_entity_extraction_prompt(chunk.text)
        result = self.llm.generate_json(
            prompt,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            failed_output_dir=self.failed_dir,
            context_id=f"entity_{chunk.chunk_id}",
        )
        if not isinstance(result, list):
            raise JSONParseError("Entity extraction output must be a JSON array")

        candidates: list[EntityCandidate] = []
        for item in result:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            candidates.append(
                EntityCandidate(
                    chunk_id=chunk.chunk_id,
                    name=str(item["name"]).strip(),
                    type=str(item.get("type", "Other")),
                    description=str(item.get("description", "")),
                    aliases=[str(a) for a in item.get("aliases", [])],
                    evidence=str(item.get("evidence", "")),
                    confidence=float(item.get("confidence", 0.0)),
                )
            )
        return candidates

    def extract_all(
        self,
        chunks: list[Chunk],
        output_path: Path,
        errors_path: Path,
        resume: bool = False,
    ) -> list[EntityCandidate]:
        all_candidates: list[EntityCandidate] = []
        processed: set[str] = set()
        if resume and output_path.exists():
            for row in read_jsonl(output_path):
                cand = EntityCandidate.model_validate(row)
                all_candidates.append(cand)
                processed.add(cand.chunk_id)

        failures = 0
        for chunk in tqdm(chunks, desc="Entity extraction"):
            if chunk.chunk_id in processed:
                continue
            try:
                candidates = self.extract_chunk(chunk)
                for c in candidates:
                    append_jsonl(output_path, c.model_dump())
                    all_candidates.append(c)
                processed.add(chunk.chunk_id)
            except Exception as exc:
                failures += 1
                logger.warning("Entity extraction failed for %s: %s", chunk.chunk_id, exc)
                append_jsonl(
                    errors_path,
                    {
                        "stage": "entity_extraction",
                        "chunk_id": chunk.chunk_id,
                        "error": str(exc),
                    },
                )

        logger.info("Entity extraction done: %d candidates, %d failures", len(all_candidates), failures)
        return all_candidates
