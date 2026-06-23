"""Load documents from raw directory."""

from __future__ import annotations

from pathlib import Path

from src.schema.document import Document
from src.utils.ids import IdGenerator


def load_documents(input_dir: str | Path) -> list[Document]:
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_path}")

    files = sorted(
        [f for f in input_path.iterdir() if f.suffix.lower() in {".txt", ".md"}],
        key=lambda p: p.name,
    )
    id_gen = IdGenerator("DOC")
    documents: list[Document] = []

    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        documents.append(
            Document(
                doc_id=id_gen.next_id(),
                title=file_path.stem,
                text=text,
                source_path=str(file_path.resolve()),
                metadata={"filename": file_path.name},
            )
        )
    return documents
