"""Save graph-walk compression outputs."""

from __future__ import annotations

import json
from pathlib import Path

from src.compression.graph_walk_schema import CompressedContext, GraphWalkTrace


def save_graph_walk_outputs(
    compressed_context: CompressedContext,
    trace: GraphWalkTrace,
    output_dir: str | Path,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    context_path = out / "compressed_context.json"
    trace_path = out / "graph_walk_trace.json"

    context_path.write_text(
        json.dumps(compressed_context.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(trace.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
