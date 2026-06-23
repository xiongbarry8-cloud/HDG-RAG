#!/usr/bin/env python3
"""End-to-end smoke test: Stage 1 -> Stage 2 -> Stage 3."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDG-RAG Stage 1-3 smoke test")
    parser.add_argument("--llm-mode", choices=["local", "api"], default="local")
    parser.add_argument(
        "--question",
        default="Inception 的导演出生在哪个城市？",
        help="User question for navigation and compression",
    )
    parser.add_argument(
        "--output",
        default="data/outputs/stage1_to_stage3_smoke",
        help="Output directory for the full pipeline",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _run_step(name: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 60}")
    print(f"STAGE: {name}")
    print(f"COMMAND: {' '.join(cmd)}")
    print("=" * 60)
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise SystemExit(f"Stage failed: {name} (exit code {result.returncode})")


def _require_files(output_dir: Path, files: list[str], stage: str) -> None:
    missing = [f for f in files if not (output_dir / f).exists()]
    if missing:
        raise SystemExit(f"{stage} missing output files: {', '.join(missing)}")


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _communities_by_level(path: Path) -> dict[int, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    counts: Counter[int] = Counter()
    for item in data:
        counts[int(item.get("level", 0))] += 1
    return dict(sorted(counts.items()))


def _edge_type_counts(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    for edge in data.get("edges", []):
        counts[str(edge.get("edge_type", "unknown"))] += 1
    return dict(counts)


def main() -> None:
    args = parse_args()
    output_dir = (PROJECT_ROOT / args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    config_args = ["--config", args.config] if args.config else []
    resume_args = ["--resume"] if args.resume else []

    from src.config import load_config
    from src.llm.factory import create_llm_client
    from src.pipeline.kg_pipeline import KGPipeline
    from src.utils.logging import setup_logging

    setup_logging()
    print(f"\n{'=' * 60}")
    print("STAGE: Stage 1.5 Multilevel KG Build")
    print(f"OUTPUT: {output_dir}")
    print("=" * 60)

    config = load_config(args.config)
    config.llm.mode = args.llm_mode
    llm_client = create_llm_client(args.llm_mode, config)
    pipeline = KGPipeline(config, llm_client)
    sample_dir = PROJECT_ROOT / "examples" / "sample_docs_multilevel"
    report = pipeline.run(str(sample_dir), str(output_dir), resume=args.resume)

    stage1_files = [
        "chunks.jsonl",
        "entities.jsonl",
        "relations.jsonl",
        "evidences.jsonl",
        "kg.json",
        "communities.json",
        "directory_cards.json",
        "directory_index_graph.json",
        "pipeline_report.json",
    ]
    _require_files(output_dir, stage1_files, "Stage 1.5")

    nav_cmd = [
        py,
        str(PROJECT_ROOT / "examples" / "run_directory_navigation_demo.py"),
        "--output",
        str(output_dir),
        "--question",
        args.question,
        "--llm-mode",
        args.llm_mode,
        *config_args,
    ]
    _run_step("Stage 2 Directory Navigation", nav_cmd)
    _require_files(
        output_dir,
        ["candidate_communities.json", "directory_navigation_trace.json"],
        "Stage 2",
    )

    gw_cmd = [
        py,
        str(PROJECT_ROOT / "examples" / "run_graph_walk_compression_demo.py"),
        "--output",
        str(output_dir),
        "--question",
        args.question,
        "--llm-mode",
        args.llm_mode,
        *config_args,
    ]
    _run_step("Stage 3 Graph-Walk Compression", gw_cmd)
    _require_files(
        output_dir,
        ["compressed_context.json", "graph_walk_trace.json"],
        "Stage 3",
    )

    candidate_data = json.loads((output_dir / "candidate_communities.json").read_text(encoding="utf-8"))
    compressed = json.loads((output_dir / "compressed_context.json").read_text(encoding="utf-8"))
    trace = json.loads((output_dir / "graph_walk_trace.json").read_text(encoding="utf-8"))

    top_path = ""
    if trace.get("scored_paths"):
        top_path = trace["scored_paths"][0].get("path_text", "")

    triples = [
        f"{t.get('source_name')} -- {t.get('predicate')} --> {t.get('target_name')}"
        for t in compressed.get("reasoning_triples", [])
    ]

    print(f"\n{'=' * 60}")
    print("SMOKE TEST SUMMARY")
    print("=" * 60)
    print(f"Output dir: {output_dir}")
    print(f"Documents: {report.num_documents}")
    print(f"Entities: {report.num_entities_after_resolution}")
    print(f"Relations: {report.num_relations_after_resolution}")
    print(f"Communities by level: {dict(report.num_communities_by_level)}")
    print(
        "Selected candidate communities: "
        + ", ".join(
            c.get("community_id", "")
            for c in candidate_data.get("candidate_communities", [])
        )
    )
    print(f"Top graph-walk path: {top_path}")
    print("Reasoning triples:")
    for t in triples:
        print(f"  - {t}")
    print(f"Evidence chunks: {len(compressed.get('evidence_chunks', []))}")
    print(f"Errors (pipeline): {len(report.errors)}")
    print(f"Fallback (navigation/graph-walk): nav trace fallback in steps; gw fallback={compressed.get('fallback_used')}")
    print("=" * 60)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
