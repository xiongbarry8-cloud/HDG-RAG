#!/usr/bin/env python3
"""Demo script for HDG-RAG KG construction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.llm.factory import create_llm_client
from src.pipeline.kg_pipeline import KGPipeline
from src.storage.jsonl_store import read_jsonl
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDG-RAG KG Demo")
    parser.add_argument("--llm-mode", choices=["local", "api"], default="local")
    parser.add_argument("--config", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    sample_dir = PROJECT_ROOT / "examples" / "sample_docs"
    output_dir = PROJECT_ROOT / "data" / "outputs" / "demo"

    config = load_config(args.config or str(PROJECT_ROOT / "configs" / "baseline.yaml"))
    config.llm.mode = args.llm_mode
    llm_client = create_llm_client(args.llm_mode, config)
    pipeline = KGPipeline(config, llm_client)
    report = pipeline.run(str(sample_dir), str(output_dir), resume=args.resume)

    print("\n=== Pipeline Report ===")
    print(f"Documents: {report.num_documents}")
    print(f"Chunks: {report.num_chunks}")
    print(f"Entities: {report.num_entities_after_resolution}")
    print(f"Relations: {report.num_relations_after_resolution}")
    print(f"Communities: {report.num_communities}")
    print(f"Directory Cards: {report.num_directory_cards}")
    if report.num_communities_by_level:
        print("Communities by level:")
        for level in sorted(report.num_communities_by_level, key=int):
            print(f"  Level {level}: {report.num_communities_by_level[level]}")
    print(f"Errors: {len(report.errors)}")

    entities = read_jsonl(output_dir / "entities.jsonl")
    relations = read_jsonl(output_dir / "relations.jsonl")
    print("\n=== Entities ===")
    for e in entities:
        print(f"  - {e['name']} ({e['type']})")
    print("\n=== Relations ===")
    for r in relations:
        print(f"  - {r['source']} -{r['predicate']}-> {r['target']}")


if __name__ == "__main__":
    main()
