#!/usr/bin/env python3
"""Demo: Graph-walk compression over candidate communities."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.compression.context_assembler import _path_text
from src.compression.graph_walk_compressor import GraphWalkCompressor
from src.config import load_config
from src.llm.factory import create_llm_client
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDG-RAG Graph-Walk Compression Demo")
    parser.add_argument("--output", required=True, help="Pipeline output directory")
    parser.add_argument("--question", required=True, help="User question")
    parser.add_argument("--llm-mode", choices=["local", "api"], default="local")
    parser.add_argument("--config", default=None)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    output_dir = Path(args.output)
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    required = [
        "entities.jsonl",
        "relations.jsonl",
        "evidences.jsonl",
        "chunks.jsonl",
        "communities.json",
    ]
    missing = [name for name in required if not (output_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {', '.join(missing)}")

    config = load_config(args.config)
    config.llm.mode = args.llm_mode
    llm_client = create_llm_client(args.llm_mode, config)

    compression_config = config.compression.model_dump()
    query_cfg = compression_config.get("query_analysis", {})
    if not query_cfg.get("use_llm", True):
        llm_client = None

    compressor = GraphWalkCompressor(llm_client, compression_config)
    compressed, trace = compressor.run(args.question, str(output_dir), str(output_dir))

    print(f"Question: {args.question}")
    print("\nQuery Plan:")
    print(f"- seed_entity_mentions: {', '.join(compressed.query_plan.seed_entity_mentions)}")
    print(f"- required_relations: {', '.join(compressed.query_plan.required_relations)}")
    print(f"- target_type: {compressed.query_plan.target_type}")
    print(f"- expected_hops: {compressed.query_plan.expected_hops}")

    print("\nSeed Entities:")
    for seed in compressed.seed_entities:
        print(f"- {seed.entity_id} {seed.name} | {seed.match_type} | score={seed.score:.2f}")

    print("\nTop Paths:")
    for idx, item in enumerate(trace.scored_paths[:5], start=1):
        print(f"{idx}. score={item['score']:.2f} | {item['path_text']}")

    print("\nSelected Reasoning Triples:")
    for triple in compressed.reasoning_triples:
        print(f"- {triple.source_name} -- {triple.predicate} --> {triple.target_name}")

    print("\nEvidence:")
    for ev in compressed.evidence_chunks:
        print(f"- {ev.text[:200]}")

    if trace.fallback_used:
        print("\n(fallback used)")

    print(f"\nSaved: {output_dir / 'compressed_context.json'}")
    print(f"Saved: {output_dir / 'graph_walk_trace.json'}")


if __name__ == "__main__":
    main()
