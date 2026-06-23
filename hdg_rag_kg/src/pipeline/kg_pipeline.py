"""End-to-end knowledge graph construction pipeline."""

from __future__ import annotations

from pathlib import Path

from collections import defaultdict

from src.config import AppConfig
from src.llm.base import BaseLLMClient
from src.pipeline.chunker import Chunker
from src.pipeline.community_detector import CommunityDetector
from src.pipeline.directory_card_generator import DirectoryCardGenerator
from src.pipeline.directory_index_builder import DirectoryIndexBuilder
from src.pipeline.document_loader import load_documents
from src.pipeline.entity_extractor import EntityExtractor
from src.pipeline.entity_resolver import EntityResolver
from src.pipeline.evidence_binder import EvidenceBinder
from src.pipeline.graph_builder import GraphBuilder
from src.pipeline.relation_extractor import RelationExtractor
from src.schema.chunk import Chunk
from src.schema.community import Community, DirectoryCard
from src.schema.entity import Entity
from src.schema.evidence import Evidence
from src.schema.graph import PipelineReport
from src.schema.relation import Relation
from src.storage.jsonl_store import read_jsonl, write_json, write_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)


class KGPipeline:
    def __init__(self, config: AppConfig, llm_client: BaseLLMClient) -> None:
        self.config = config
        self.llm = llm_client

    def run(self, input_dir: str, output_dir: str, resume: bool = False) -> PipelineReport:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        errors_path = out / "errors.jsonl"
        report = PipelineReport(llm_mode=self.config.llm.mode)

        # 1. Load documents
        logger.info("Stage 1: Loading documents from %s", input_dir)
        documents = load_documents(input_dir)
        report.num_documents = len(documents)

        # 2. Chunk documents
        chunks_path = out / "chunks.jsonl"
        if resume and chunks_path.exists() and chunks_path.stat().st_size > 0:
            logger.info("Stage 2: Resuming - loading existing chunks")
            chunks = [Chunk.model_validate(r) for r in read_jsonl(chunks_path)]
        else:
            logger.info("Stage 2: Chunking documents")
            chunker = Chunker(self.config.chunking)
            chunks = chunker.chunk_documents(documents)
            write_jsonl(chunks_path, [c.model_dump() for c in chunks])
        report.num_chunks = len(chunks)

        # 3. Extract entities
        raw_entities_path = out / "entities.raw.jsonl"
        entity_extractor = EntityExtractor(self.config, self.llm)
        entity_extractor.set_failed_output_dir(out)
        logger.info("Stage 3: Extracting entities")
        raw_entities = entity_extractor.extract_all(
            chunks, raw_entities_path, errors_path, resume=resume
        )
        report.num_raw_entities = len(raw_entities)

        # 4. Extract relations
        raw_relations_path = out / "relations.raw.jsonl"
        relation_extractor = RelationExtractor(self.config, self.llm)
        relation_extractor.set_failed_output_dir(out)
        logger.info("Stage 4: Extracting relations")
        raw_relations = relation_extractor.extract_all(
            chunks, raw_entities, raw_relations_path, errors_path, resume=resume
        )
        report.num_raw_relations = len(raw_relations)

        # 5. Resolve entities
        entities_path = out / "entities.jsonl"
        relations_path = out / "relations.jsonl"
        if resume and entities_path.exists() and relations_path.exists():
            logger.info("Stage 5: Resuming - loading resolved entities/relations")
            entities = [Entity.model_validate(r) for r in read_jsonl(entities_path)]
            relations = [Relation.model_validate(r) for r in read_jsonl(relations_path)]
        else:
            logger.info("Stage 5: Resolving entities")
            resolver = EntityResolver(self.config.entity_resolution, self.llm)
            entities, name_map = resolver.resolve_entities(raw_entities)
            relations = resolver.map_relations(raw_relations, name_map)
            write_jsonl(entities_path, [e.model_dump() for e in entities])
            write_jsonl(relations_path, [r.model_dump() for r in relations])
        report.num_entities_after_resolution = len(entities)
        report.num_relations_after_resolution = len(relations)

        # 6. Bind evidence
        evidences_path = out / "evidences.jsonl"
        if resume and evidences_path.exists():
            logger.info("Stage 6: Resuming - loading evidences")
            evidences = [Evidence.model_validate(r) for r in read_jsonl(evidences_path)]
            chunks = [Chunk.model_validate(r) for r in read_jsonl(chunks_path)]
        else:
            logger.info("Stage 6: Binding evidence")
            binder = EvidenceBinder()
            evidences, chunks = binder.bind(chunks, entities, relations)
            write_jsonl(evidences_path, [e.model_dump() for e in evidences])
            write_jsonl(chunks_path, [c.model_dump() for c in chunks])
        report.num_evidences = len(evidences)

        # 7. Build KG
        logger.info("Stage 7: Building knowledge graph")
        graph_builder = GraphBuilder()
        graph = graph_builder.build(entities, relations)
        graph_builder.export(graph, entities, relations, evidences, chunks, out)

        # 8. Detect communities
        communities_path = out / "communities.json"
        if resume and communities_path.exists():
            logger.info("Stage 8: Resuming - loading communities")
            import json

            communities = [
                Community.model_validate(c)
                for c in json.loads(communities_path.read_text(encoding="utf-8"))
            ]
        else:
            logger.info("Stage 8: Detecting communities")
            detector = CommunityDetector(self.config.community)
            communities, entities, relations = detector.detect(
                graph, entities, relations, algorithm=self.config.community.algorithm
            )
            write_json(communities_path, [c.model_dump() for c in communities])
            write_jsonl(entities_path, [e.model_dump() for e in entities])
            write_jsonl(relations_path, [r.model_dump() for r in relations])
            graph = graph_builder.build(entities, relations)
            graph_builder.export(graph, entities, relations, evidences, chunks, out)
        report.num_communities = len(communities)
        report.num_communities_total = len(communities)
        report.community_algorithm = self.config.community.algorithm
        by_level: dict[str, int] = defaultdict(int)
        for comm in communities:
            by_level[str(comm.level)] = by_level.get(str(comm.level), 0) + 1
        report.num_communities_by_level = by_level
        report.num_leaf_communities = sum(1 for c in communities if c.is_leaf)
        report.max_community_depth = max((c.level for c in communities), default=0)

        # 9. Generate directory cards
        cards_path = out / "directory_cards.json"
        if resume and cards_path.exists():
            logger.info("Stage 9: Resuming - loading directory cards")
            import json

            cards = [
                DirectoryCard.model_validate(c)
                for c in json.loads(cards_path.read_text(encoding="utf-8"))
            ]
        else:
            logger.info("Stage 9: Generating directory cards")
            card_gen = DirectoryCardGenerator(self.config, self.llm)
            card_gen.set_failed_output_dir(str(out / "failed_llm_outputs"))
            cards = card_gen.generate_all(communities, entities, relations, evidences, graph)
            write_json(cards_path, [c.model_dump() for c in cards])
        report.num_directory_cards = len(cards)

        # 10. Build directory index graph
        logger.info("Stage 10: Building directory index graph")
        index_builder = DirectoryIndexBuilder(self.config.directory_index)
        dir_graph = index_builder.build(cards, communities, relations)
        index_builder.export(dir_graph, cards, out)

        # Collect errors
        if errors_path.exists():
            report.errors = read_jsonl(errors_path)

        write_json(out / "pipeline_report.json", report.model_dump())
        logger.info("Pipeline complete. Report saved to %s", out / "pipeline_report.json")
        return report
