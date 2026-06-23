"""Save directory navigation outputs."""

from __future__ import annotations

import json
from pathlib import Path

from src.navigation.navigation_schema import CandidateCommunitiesResult, NavigationTrace


def save_navigation_outputs(
    result: CandidateCommunitiesResult,
    trace: NavigationTrace,
    output_dir: str | Path,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    candidate_path = out / "candidate_communities.json"
    trace_path = out / "directory_navigation_trace.json"

    candidate_path.write_text(
        json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(trace.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
