"""Document chunking with tiktoken."""

from __future__ import annotations

import tiktoken

from src.config import ChunkingConfig
from src.schema.chunk import Chunk
from src.schema.document import Document
from src.utils.ids import IdGenerator
from src.utils.text import split_paragraphs


class Chunker:
    def __init__(self, config: ChunkingConfig) -> None:
        self.chunk_size = config.chunk_size
        self.overlap = config.overlap
        self._enc = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(self, text: str) -> int:
        return len(self._enc.encode(text))

    def _encode(self, text: str) -> list[int]:
        return self._enc.encode(text)

    def _decode(self, tokens: list[int]) -> str:
        return self._enc.decode(tokens)

    def chunk_document(self, document: Document, id_gen: IdGenerator | None = None) -> list[Chunk]:
        if id_gen is None:
            id_gen = IdGenerator("CH")

        paragraphs = split_paragraphs(document.text)
        chunks: list[Chunk] = []
        buffer_tokens: list[int] = []
        buffer_char_start = 0
        chunk_index = 0
        char_cursor = 0

        def flush(end_char: int) -> None:
            nonlocal chunk_index, buffer_tokens, buffer_char_start
            if not buffer_tokens:
                return
            chunk_text = self._decode(buffer_tokens)
            chunks.append(
                Chunk(
                    chunk_id=id_gen.next_id(),
                    doc_id=document.doc_id,
                    text=chunk_text,
                    position={
                        "doc_id": document.doc_id,
                        "chunk_index": chunk_index,
                        "start_token": len(buffer_tokens) - len(buffer_tokens),
                        "end_token": len(buffer_tokens),
                        "char_start": buffer_char_start,
                        "char_end": end_char,
                    },
                )
            )
            chunk_index += 1
            if self.overlap > 0 and len(buffer_tokens) > self.overlap:
                buffer_tokens = buffer_tokens[-self.overlap :]
                buffer_char_start = end_char - len(self._decode(buffer_tokens))
            else:
                buffer_tokens = []
                buffer_char_start = end_char

        for para in paragraphs:
            para_start = char_cursor
            para_tokens = self._encode(para)
            char_cursor += len(para) + 2  # approximate paragraph separator

            if not buffer_tokens:
                buffer_char_start = para_start

            if len(buffer_tokens) + len(para_tokens) <= self.chunk_size:
                buffer_tokens.extend(para_tokens)
                continue

            # flush current buffer before adding large paragraph
            if buffer_tokens:
                flush(para_start)

            # if single paragraph exceeds chunk_size, split by tokens
            start = 0
            while start < len(para_tokens):
                end = min(start + self.chunk_size, len(para_tokens))
                slice_tokens = para_tokens[start:end]
                buffer_tokens = list(slice_tokens)
                slice_text = self._decode(slice_tokens)
                buffer_char_start = para_start + len(self._decode(para_tokens[:start]))
                flush(buffer_char_start + len(slice_text))
                start = end - self.overlap if end < len(para_tokens) else end

        if buffer_tokens:
            flush(char_cursor)

        # fix token positions
        token_offset = 0
        for chunk in chunks:
            n = self._count_tokens(chunk.text)
            chunk.position["start_token"] = token_offset
            chunk.position["end_token"] = token_offset + n
            token_offset += max(n - self.overlap, 0) if chunks else n

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        id_gen = IdGenerator("CH")
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc, id_gen))
        return all_chunks
