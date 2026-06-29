"""Configurable chunking with overlap (Option C).

Chunks are built from whitespace tokens so ``chunk_size`` and ``overlap`` are
expressed in approximate tokens. Every chunk carries a stable, human-readable
id of the form ``filename:page:idx`` which doubles as the basis for citations.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import RAGConfig
from .ingest import PageRecord


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with provenance metadata."""

    chunk_id: str   # "filename:page:idx"
    file: str       # source filename
    page: int       # source page (1-based)
    index: int      # chunk index within the page
    text: str       # chunk text

    @property
    def citation(self) -> str:
        """Citation token in the project's ``[filename:page]`` format."""
        return f"[{self.file}:{self.page}]"


def _chunk_tokens(tokens: list[str], chunk_size: int, overlap: int) -> list[list[str]]:
    """Split a token list into overlapping windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    if len(tokens) <= chunk_size:
        return [tokens] if tokens else []

    step = chunk_size - overlap
    windows: list[list[str]] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        if window:
            windows.append(window)
        if start + chunk_size >= len(tokens):
            break
    return windows


def chunk_page(record: PageRecord, config: RAGConfig) -> list[Chunk]:
    """Chunk a single page record into overlapping chunks."""
    tokens = record.text.split()
    chunks: list[Chunk] = []
    for idx, window in enumerate(_chunk_tokens(tokens, config.chunk_size, config.overlap)):
        chunk_id = f"{record.file}:{record.page}:{idx}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                file=record.file,
                page=record.page,
                index=idx,
                text=" ".join(window),
            )
        )
    return chunks


def chunk_pages(records: list[PageRecord], config: RAGConfig) -> list[Chunk]:
    """Chunk every page record using the supplied configuration."""
    chunks: list[Chunk] = []
    for record in records:
        chunks.extend(chunk_page(record, config))
    return chunks
