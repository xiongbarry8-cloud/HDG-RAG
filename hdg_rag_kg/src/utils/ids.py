"""Stable incremental ID generator with resume support."""

from __future__ import annotations

import re
from pathlib import Path


class IdGenerator:
  """Generate prefixed incremental IDs like DOC_000001."""

  def __init__(self, prefix: str, width: int = 6, start: int = 1) -> None:
    self.prefix = prefix
    self.width = width
    self._counter = start - 1
    self._pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")

  def next_id(self) -> str:
    self._counter += 1
    return f"{self.prefix}_{self._counter:0{self.width}d}"

  def seed_from_ids(self, ids: list[str]) -> None:
    """Advance counter based on existing IDs."""
    max_num = 0
    for item_id in ids:
      match = self._pattern.match(item_id)
      if match:
        max_num = max(max_num, int(match.group(1)))
    if max_num > 0:
      self._counter = max(self._counter, max_num)

  def seed_from_jsonl(self, path: Path, id_field: str) -> None:
    """Read existing JSONL file and seed counter from id_field values."""
    if not path.exists():
      return
    ids: list[str] = []
    with path.open("r", encoding="utf-8") as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        import json

        try:
          record = json.loads(line)
          if id_field in record:
            ids.append(str(record[id_field]))
        except json.JSONDecodeError:
          continue
    self.seed_from_ids(ids)

  @property
  def current(self) -> int:
    return self._counter
