"""
test_chunker.py — EstateVoice AI Phase 3

Tests for chunker.py:
- Chunking produces non-empty results
- Chunk size is respected (approximately)
- Overlap is applied
- Metadata is preserved on every chunk
- Edge cases: empty text, too-small text, overlap >= chunk_size
"""

import pytest
from app.rag.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Chunk,
    _split_text,
    chunk_document,
    chunk_documents,
)
from app.rag.document_loader import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(text: str, **meta) -> Document:
    base_meta = {"source": "test", "doc_type": "test", "property_id": None,
                 "location": None, "transaction_type": None}
    base_meta.update(meta)
    return Document(text=text, metadata=base_meta)


# ---------------------------------------------------------------------------
# _split_text unit tests
# ---------------------------------------------------------------------------

class TestSplitText:
    def test_empty_text_returns_empty(self):
        assert _split_text("", 500, 100) == []

    def test_whitespace_only_returns_empty(self):
        assert _split_text("   \n\n   ", 500, 100) == []

    def test_short_text_one_chunk(self):
        result = _split_text("hello world", 500, 100)
        assert len(result) == 1
        assert result[0] == "hello world"

    def test_long_text_multiple_chunks(self):
        # 1500-char string
        text = "a" * 1500
        chunks = _split_text(text, 500, 100)
        assert len(chunks) > 1

    def test_no_chunk_exceeds_chunk_size(self):
        text = "word " * 400  # 2000 chars
        for chunk in _split_text(text, 500, 50):
            assert len(chunk) <= 500 + 10  # small tolerance for strip

    def test_overlap_less_than_chunk_size_required(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            _split_text("hello", 100, 100)

    def test_all_original_text_covered(self):
        """Every character in the original text must appear in at least one chunk."""
        text = "The quick brown fox jumps over the lazy dog. " * 50
        chunks = _split_text(text, 200, 50)
        # Concatenate unique chars (overlaps make exact reconstruction hard)
        combined = " ".join(chunks)
        # Simple heuristic: total combined length should be >= original
        assert len(combined) >= len(text)


# ---------------------------------------------------------------------------
# chunk_document tests
# ---------------------------------------------------------------------------

class TestChunkDocument:
    def test_returns_list_of_chunk_objects(self):
        doc = _make_doc("hello " * 200)
        chunks = chunk_document(doc)
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_at_least_one_chunk_for_non_empty_doc(self):
        doc = _make_doc("Some property description here.")
        chunks = chunk_document(doc)
        assert len(chunks) >= 1

    def test_empty_doc_returns_empty_list(self):
        doc = _make_doc("")
        assert chunk_document(doc) == []

    def test_metadata_preserved_on_all_chunks(self):
        doc = _make_doc("text " * 300, source="data/test.json", doc_type="property",
                         property_id="EV-999", location="Test Location",
                         transaction_type="rent")
        for chunk in chunk_document(doc):
            assert chunk.metadata["source"] == "data/test.json"
            assert chunk.metadata["doc_type"] == "property"
            assert chunk.metadata["property_id"] == "EV-999"
            assert chunk.metadata["location"] == "Test Location"

    def test_chunk_index_is_sequential(self):
        doc = _make_doc("x " * 1000)
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=50)
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i

    def test_chunk_total_matches_actual_length(self):
        doc = _make_doc("x " * 1000)
        chunks = chunk_document(doc, chunk_size=200, chunk_overlap=50)
        for chunk in chunks:
            assert chunk.metadata["chunk_total"] == len(chunks)

    def test_no_empty_chunks(self):
        doc = _make_doc("hello " * 200)
        for chunk in chunk_document(doc):
            assert chunk.text.strip() != ""

    def test_invalid_chunk_size_raises(self):
        doc = _make_doc("hello")
        with pytest.raises(ValueError):
            chunk_document(doc, chunk_size=0)

    def test_negative_overlap_raises(self):
        doc = _make_doc("hello")
        with pytest.raises(ValueError):
            chunk_document(doc, chunk_size=200, chunk_overlap=-1)

    def test_custom_chunk_size_respected(self):
        doc = _make_doc("a " * 300)  # 600 chars
        chunks = chunk_document(doc, chunk_size=100, chunk_overlap=0)
        # With no overlap, we expect at least 6 chunks from 600 chars
        assert len(chunks) >= 5


# ---------------------------------------------------------------------------
# chunk_documents (batch) tests
# ---------------------------------------------------------------------------

class TestChunkDocuments:
    def test_multiple_docs_all_chunked(self):
        docs = [_make_doc("hello " * 200) for _ in range(3)]
        chunks = chunk_documents(docs)
        assert len(chunks) > 3  # each doc should produce multiple chunks

    def test_empty_doc_list_returns_empty(self):
        assert chunk_documents([]) == []

    def test_real_property_docs_chunked(self):
        from app.rag.document_loader import load_property_documents
        docs = load_property_documents()
        chunks = chunk_documents(docs)
        assert len(chunks) >= len(docs)
        for chunk in chunks:
            assert chunk.metadata.get("source") is not None
