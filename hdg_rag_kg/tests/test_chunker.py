"""Tests for chunker."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ChunkingConfig
from src.pipeline.chunker import Chunker
from src.schema.document import Document


def test_chunker_produces_chunks_with_position():
    config = ChunkingConfig(chunk_size=50, overlap=10)
    chunker = Chunker(config)
    doc = Document(
        doc_id="DOC_000001",
        title="test",
        text="Paragraph one.\n\nParagraph two with more content.\n\nParagraph three.",
    )
    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.doc_id == "DOC_000001"
        assert chunk.chunk_id.startswith("CH_")
        assert "chunk_index" in chunk.position
        assert "char_start" in chunk.position
        assert chunk.text.strip()


def test_chunker_overlap():
    config = ChunkingConfig(chunk_size=20, overlap=5)
    chunker = Chunker(config)
    long_text = " ".join(["word"] * 100)
    doc = Document(doc_id="DOC_000001", title="t", text=long_text)
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) > 1
