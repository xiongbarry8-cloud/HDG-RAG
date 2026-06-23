#!/usr/bin/env python3
"""Collect metrics for Stage 1-3 test report."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_baseline() -> dict:
    d = Path(PROJECT_ROOT / "data/outputs/demo")
    report = json.loads((d / "pipeline_report.json").read_text(encoding="utf-8"))
    entities = _load_jsonl(d / "entities.jsonl")
    relations = _load_jsonl(d / "relations.jsonl")
    names = {e["name"] for e in entities}
    preds = {r["predicate"] for r in relations}
    files = [
        "chunks.jsonl", "entities.raw.jsonl", "relations.raw.jsonl", "entities.jsonl",
        "relations.jsonl", "evidences.jsonl", "kg.json", "kg.graphml", "communities.json",
        "directory_cards.json", "directory_index_graph.json", "directory_index.graphml",
        "pipeline_report.json",
    ]
    missing = [f for f in files if not (d / f).exists()]
    cards = json.loads((d / "directory_cards.json").read_text(encoding="utf-8"))
    return {
        "missing": missing,
        "num_documents": report.get("num_documents"),
        "num_chunks": report.get("num_chunks"),
        "num_entities": report.get("num_entities_after_resolution"),
        "num_relations": report.get("num_relations_after_resolution"),
        "num_communities": report.get("num_communities"),
        "num_directory_cards": report.get("num_directory_cards"),
        "errors": report.get("errors", []),
        "has_inception": "Inception" in names,
        "has_nolan": "Christopher Nolan" in names,
        "has_london": "London" in names,
        "has_directedBy": "directedBy" in preds,
        "has_bornIn": "bornIn" in preds,
        "num_cards": len(cards),
        "has_root": any(c.get("community_id") == "COMM_ROOT" for c in cards),
    }


def check_multilevel() -> dict:
    d = Path(PROJECT_ROOT / "data/outputs/multilevel_demo")
    report = json.loads((d / "pipeline_report.json").read_text(encoding="utf-8"))
    comms = json.loads((d / "communities.json").read_text(encoding="utf-8"))
    cards = json.loads((d / "directory_cards.json").read_text(encoding="utf-8"))
    index = json.loads((d / "directory_index_graph.json").read_text(encoding="utf-8"))
    levels = Counter(c.get("level", 0) for c in comms)
    edge_types = Counter(e.get("edge_type", "unknown") for e in index.get("edges", []))
    nav = json.loads((d / "directory_navigation_trace.json").read_text(encoding="utf-8"))
    cand = json.loads((d / "candidate_communities.json").read_text(encoding="utf-8"))
    comp = json.loads((d / "compressed_context.json").read_text(encoding="utf-8"))
    gw = json.loads((d / "graph_walk_trace.json").read_text(encoding="utf-8"))
    triples = [
        f"{t['source_name']} -- {t['predicate']} --> {t['target_name']}"
        for t in comp.get("reasoning_triples", [])
    ]
    top = gw["scored_paths"][0] if gw.get("scored_paths") else {}
    distractors = [
        p for p in gw.get("scored_paths", [])
        if "Leonardo" in p.get("path_text", "") or "Los Angeles" in p.get("path_text", "")
    ]
    return {
        "levels": dict(levels),
        "max_depth": report.get("max_community_depth"),
        "leaf_communities": report.get("num_leaf_communities"),
        "algorithm": report.get("community_algorithm"),
        "num_cards": len(cards),
        "card_ids": sorted(c.get("community_id", "") for c in cards),
        "comm_ids": sorted(c.get("community_id", "") for c in comms),
        "edge_types": dict(edge_types),
        "nav_steps": len(nav.get("steps", [])),
        "nav_fallback": any(s.get("fallback_used") for s in nav.get("steps", [])),
        "candidates": cand.get("candidate_communities", []),
        "query_plan": comp.get("query_plan", gw.get("query_plan")),
        "seed_entities": comp.get("seed_entities", []),
        "subgraph": gw.get("candidate_subgraph", {}),
        "num_paths": gw.get("bfs", {}).get("num_paths_found"),
        "top_path": top,
        "distractors": distractors,
        "triples": triples,
        "key_entities": [e.get("name") for e in comp.get("key_entities", [])],
        "evidence_count": len(comp.get("evidence_chunks", [])),
        "fallback_used": comp.get("fallback_used"),
        "errors": gw.get("errors", []),
        "estimated_tokens": comp.get("estimated_tokens"),
        "token_budget": comp.get("token_budget"),
    }


if __name__ == "__main__":
    print(json.dumps({"baseline": check_baseline(), "multilevel": check_multilevel()}, ensure_ascii=False, indent=2))
