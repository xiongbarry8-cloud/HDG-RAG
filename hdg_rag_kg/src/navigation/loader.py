"""Load navigation inputs from KG pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path

from src.schema.community import Community, DirectoryCard


def load_communities(path: str | Path) -> list[Community]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in communities file: {path}")
    return [Community.model_validate(item) for item in data]


def load_directory_cards(path: str | Path) -> list[DirectoryCard]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in directory cards file: {path}")
    return [DirectoryCard.model_validate(item) for item in data]


def load_directory_index_graph(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
