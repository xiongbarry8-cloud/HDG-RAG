#!/usr/bin/env python3
"""Multilevel community KG construction demo."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.llm.factory import create_llm_client
from src.pipeline.kg_pipeline import KGPipeline
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDG-RAG Multilevel KG Demo")
    parser.add_argument("--llm-mode", choices=["local", "api"], default="local")
    parser.add_argument("--config", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _edge_type_counts(index_graph_path: Path) -> dict[str, int]:
    if not index_graph_path.exists():
        return {}
    data = json.loads(index_graph_path.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    for edge in data.get("edges", []):
        counts[edge.get("edge_type", "unknown")] += 1
    return dict(counts)


def main() -> None:
    setup_logging()
    args = parse_args()
    sample_dir = PROJECT_ROOT / "examples" / "sample_docs_multilevel"
    output_dir = PROJECT_ROOT / "data" / "outputs" / "multilevel_demo"

    config = load_config(args.config)
    config.llm.mode = args.llm_mode
    llm_client = create_llm_client(args.llm_mode, config)
    pipeline = KGPipeline(config, llm_client)
    report = pipeline.run(str(sample_dir), str(output_dir), resume=args.resume)

    print("\n=== Pipeline Report ===")
    print(f"Documents: {report.num_documents}")
    print(f"Chunks: {report.num_chunks}")
    print(f"Entities: {report.num_entities_after_resolution}")
    print(f"Relations: {report.num_relations_after_resolution}")
    print("Communities by level:")
    for level in sorted(report.num_communities_by_level, key=int):
        print(f"  Level {level}: {report.num_communities_by_level[level]}")
    print(f"Directory Cards: {report.num_directory_cards}")
    print(f"Leaf communities: {report.num_leaf_communities}")
    print(f"Max depth: {report.max_community_depth}")
    print(f"Algorithm: {report.community_algorithm}")
    print(f"Errors: {len(report.errors)}")

    edge_counts = _edge_type_counts(output_dir / "directory_index_graph.json")
    print("\nDirectory Index Edges by type:")
    for edge_type in sorted(edge_counts):
        print(f"  {edge_type}: {edge_counts[edge_type]}")


if __name__ == "__main__":
    main()
