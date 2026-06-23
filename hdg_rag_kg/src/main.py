"""CLI entry point for HDG-RAG KG pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when running as module
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.llm.factory import create_llm_client
from src.pipeline.kg_pipeline import KGPipeline
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDG-RAG Knowledge Graph Construction Pipeline")
    parser.add_argument("--input", required=True, help="Input directory with .txt/.md files")
    parser.add_argument("--output", required=True, help="Output directory for artifacts")
    parser.add_argument("--llm-mode", choices=["local", "api"], default="local", help="LLM mode")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument(
        "--resume",
        type=lambda v: v.lower() in {"true", "1", "yes"},
        default=False,
        help="Resume from intermediate outputs",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    config = load_config(args.config)
    config.llm.mode = args.llm_mode

    llm_client = create_llm_client(args.llm_mode, config)
    pipeline = KGPipeline(config, llm_client)
    report = pipeline.run(args.input, args.output, resume=args.resume)

    print(f"Pipeline finished: {report.num_entities_after_resolution} entities, "
          f"{report.num_relations_after_resolution} relations, "
          f"{report.num_communities} communities, "
          f"{len(report.errors)} errors")


if __name__ == "__main__":
    main()
