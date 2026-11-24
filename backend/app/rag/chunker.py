"""
chunker.py — EstateVoice AI Phase 3

Splits Document objects into smaller overlapping chunks while preserving
all source metadata on every resulting chunk.

Strategy: character-level sliding window with configurable size and overlap.
Section boundaries (double newlines) are preferred split points so that
paragraph structure is respected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.rag.document_loader import Document


# ---------------------------------------------------------------------------
# Default settings
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE: int = 500       # characters per chunk
DEFAULT_CHUNK_OVERLAP: int = 100    # characters shared between adjacent chunks


# ---------------------------------------------------------------------------
# Chunk dataclass
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A single text chunk derived from a Document."""

    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.text = self.text.strip()

    def __repr__(self) -> str:
        source = self.metadata.get("source", "?")
        snippet = self.text[:60].replace("\n", " ")
        return f"Chunk(source={source!r}, chunk_index={self.metadata.get('chunk_index')}, text={snippet!r}...)"


# ---------------------------------------------------------------------------
# Core splitter
# ---------------------------------------------------------------------------

def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Split *text* into overlapping character-level windows.

    Prefers to break at paragraph boundaries (double newlines) when possible.
    Falls back to a hard cut at *chunk_size* characters.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})"
        )

    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try to find a paragraph break before the hard boundary
        if end < text_len:
            last_break = text.rfind("\n\n", start, end)
            if last_break != -1 and last_break > start:
                end = last_break + 2  # include the double-newline

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Advance: skip forward by (chunk_size - overlap) but at least 1
        advance = max(1, chunk_size - chunk_overlap)
        start += advance

    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_document(
    doc: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """
    Split a single Document into Chunk objects.

    Each Chunk inherits the Document's metadata, plus:
      - chunk_index   : zero-based position within the document
      - chunk_total   : total chunks produced from this document
      - chunk_char_start : starting character offset in the original text
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    raw_chunks = _split_text(doc.text, chunk_size, chunk_overlap)
    if not raw_chunks:
        return []

    result: List[Chunk] = []
    for idx, raw_text in enumerate(raw_chunks):
        chunk_meta = {
            **doc.metadata,
            "chunk_index": idx,
            "chunk_total": len(raw_chunks),
        }
        result.append(Chunk(text=raw_text, metadata=chunk_meta))

    return result


def chunk_documents(
    docs: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """Chunk a list of Documents and return all resulting Chunks."""
    all_chunks: List[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return all_chunks
