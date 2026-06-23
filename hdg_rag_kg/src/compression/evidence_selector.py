"""Evidence selection for compressed context."""

from __future__ import annotations

from src.compression.graph_walk_schema import EvidenceItem, ReasoningPath


class EvidenceSelector:
    def __init__(self, evidences: dict, chunks: dict) -> None:
        self.evidences = evidences
        self.chunks = chunks
        self._edge_to_evidence: dict[str, list[str]] = {}
        for ev_id, ev in evidences.items():
            for rel_id in ev.get("linked_relations") or []:
                self._edge_to_evidence.setdefault(str(rel_id), []).append(ev_id)

    def select_for_paths(self, paths: list[ReasoningPath]) -> list[EvidenceItem]:
        selected: list[EvidenceItem] = []
        seen: set[str] = set()

        for path in paths:
            if not path.selected:
                continue
            for triple in path.triples:
                evidence_ids = list(triple.evidence_ids)
                if not evidence_ids:
                    evidence_ids = self._edge_to_evidence.get(triple.edge_id, [])

                if not evidence_ids and triple.source_chunks:
                    for chunk_id in triple.source_chunks:
                        chunk = self.chunks.get(chunk_id, {})
                        if chunk.get("text"):
                            pseudo_id = f"CHUNK_{chunk_id}"
                            if pseudo_id not in seen:
                                seen.add(pseudo_id)
                                selected.append(
                                    EvidenceItem(
                                        evidence_id=pseudo_id,
                                        chunk_id=chunk_id,
                                        text=str(chunk["text"]),
                                        linked_entities=[],
                                        linked_relations=[triple.edge_id],
                                    )
                                )
                    continue

                for ev_id in evidence_ids:
                    if ev_id in seen:
                        continue
                    ev = self.evidences.get(ev_id)
                    if not ev:
                        continue
                    seen.add(ev_id)
                    selected.append(
                        EvidenceItem(
                            evidence_id=ev_id,
                            chunk_id=str(ev.get("chunk_id", "")),
                            text=str(ev.get("text", "")),
                            linked_entities=list(ev.get("linked_entities") or []),
                            linked_relations=list(ev.get("linked_relations") or []),
                        )
                    )
        return selected
