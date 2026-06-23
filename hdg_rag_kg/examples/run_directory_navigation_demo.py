#!/usr/bin/env python3
"""Demo: LLM-guided hierarchical directory navigation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.llm.factory import create_llm_client
from src.navigation.directory_navigator import DirectoryNavigator
from src.navigation.loader import (
    load_communities,
    load_directory_cards,
    load_directory_index_graph,
)
from src.navigation.navigation_trace import save_navigation_outputs
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDG-RAG Directory Navigation Demo")
    parser.add_argument("--output", required=True, help="KG pipeline output directory")
    parser.add_argument("--question", required=True, help="User question")
    parser.add_argument("--llm-mode", choices=["local", "api"], default="local")
    parser.add_argument("--config", default=None)
    return parser.parse_args()


def _print_step(step) -> None:
    print(f"\nStep {step.step_id} | Level {step.level}")
    print("Candidates:")
    for cand in step.available_candidates:
        print(f"- {cand['community_id']}: {cand.get('title', '')}")
    selected = step.llm_selected or step.fallback_selected
    if selected:
        print("Selected:")
        for sel in selected:
            print(
                f"- {sel.community_id} | confidence={sel.confidence:.2f} | reason={sel.reason}"
            )
    if step.fallback_used:
        print("(fallback used)")


def main() -> None:
    setup_logging()
    args = parse_args()
    output_dir = Path(args.output)
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    config = load_config(args.config)
    config.llm.mode = args.llm_mode
    llm_client = create_llm_client(args.llm_mode, config)

    communities = load_communities(output_dir / "communities.json")
    cards = load_directory_cards(output_dir / "directory_cards.json")
    index_graph = load_directory_index_graph(output_dir / "directory_index_graph.json")

    navigator = DirectoryNavigator(
        llm_client=llm_client,
        communities=communities,
        directory_cards=cards,
        directory_index_graph=index_graph,
        config=config.navigation,
        failed_output_dir=str(output_dir / "failed_llm_outputs"),
    )

    result, trace = navigator.navigate(args.question)

    if config.navigation.save_trace:
        save_navigation_outputs(result, trace, output_dir)

    print(f"Question: {args.question}")
    for step in trace.steps:
        _print_step(step)

    print("\nFinal Candidate Communities:")
    for cand in result.candidate_communities:
        print(f"- {cand.community_id} {cand.title} (score={cand.score:.2f})")


if __name__ == "__main__":
    main()
