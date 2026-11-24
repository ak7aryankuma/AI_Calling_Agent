"""
test_retriever.py — EstateVoice AI Phase 3

Unit tests for retriever.py and vector_store.py using MOCK embeddings
so they run offline without loading the real model.

The mock patches app.rag.vector_store.search_vectors so no real Qdrant
connection is opened, and patches app.rag.embeddings.embed_query so no
model download is needed.
"""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

MOCK_DIM = 384
MOCK_VECTOR = [0.1] * MOCK_DIM

MOCK_RESULTS: List[Dict[str, Any]] = [
    {
        "text": "Property: Spacious 2BR Apartment in Dubai Marina",
        "score": 0.95,
        "metadata": {
            "source": "data/properties.json",
            "doc_type": "property",
            "property_id": "EV-001",
            "location": "Dubai Marina",
            "transaction_type": "rent",
        },
    },
    {
        "text": "The buying process begins with understanding your budget.",
        "score": 0.72,
        "metadata": {
            "source": "docs/buying_process.md",
            "doc_type": "buying_process",
            "property_id": None,
            "location": None,
            "transaction_type": None,
        },
    },
]


# ---------------------------------------------------------------------------
# Tests for retriever.retrieve
# ---------------------------------------------------------------------------

class TestRetriever:
    @patch("app.rag.retriever.search_vectors", return_value=MOCK_RESULTS)
    @patch("app.rag.retriever.embed_query", return_value=MOCK_VECTOR)
    def test_retrieve_returns_list(self, mock_embed, mock_search):
        from app.rag.retriever import retrieve
        results = retrieve("furnished apartment Dubai Marina", top_k=5)
        assert isinstance(results, list)

    @patch("app.rag.retriever.search_vectors", return_value=MOCK_RESULTS)
    @patch("app.rag.retriever.embed_query", return_value=MOCK_VECTOR)
    def test_retrieve_respects_top_k(self, mock_embed, mock_search):
        from app.rag.retriever import retrieve
        retrieve("any query", top_k=3)
        mock_search.assert_called_once()
        _, kwargs = mock_search.call_args
        assert kwargs.get("top_k") == 3 or mock_search.call_args[0][1] == 3

    @patch("app.rag.retriever.search_vectors", return_value=MOCK_RESULTS)
    @patch("app.rag.retriever.embed_query", return_value=MOCK_VECTOR)
    def test_retrieve_passes_doc_type_filter(self, mock_embed, mock_search):
        from app.rag.retriever import retrieve
        retrieve("buying process", top_k=5, doc_type_filter="buying_process")
        mock_search.assert_called_once()

    @patch("app.rag.retriever.search_vectors", return_value=[])
    @patch("app.rag.retriever.embed_query", return_value=MOCK_VECTOR)
    def test_retrieve_returns_empty_list_when_no_results(self, mock_embed, mock_search):
        from app.rag.retriever import retrieve
        results = retrieve("zzz no match anywhere", top_k=5)
        assert results == []

    def test_retrieve_raises_on_empty_query(self):
        from app.rag.retriever import retrieve
        with pytest.raises(ValueError, match="empty"):
            retrieve("", top_k=5)

    def test_retrieve_raises_on_whitespace_query(self):
        from app.rag.retriever import retrieve
        with pytest.raises(ValueError, match="empty"):
            retrieve("   ", top_k=5)

    def test_retrieve_raises_top_k_zero(self):
        from app.rag.retriever import retrieve
        with pytest.raises(ValueError, match="top_k"):
            retrieve("hello", top_k=0)

    def test_retrieve_raises_top_k_too_large(self):
        from app.rag.retriever import retrieve
        with pytest.raises(ValueError, match="top_k"):
            retrieve("hello", top_k=21)

    @patch("app.rag.retriever.search_vectors", return_value=MOCK_RESULTS)
    @patch("app.rag.retriever.embed_query", return_value=MOCK_VECTOR)
    def test_retrieve_result_has_text_field(self, mock_embed, mock_search):
        from app.rag.retriever import retrieve
        results = retrieve("Dubai Marina", top_k=5)
        for r in results:
            assert "text" in r

    @patch("app.rag.retriever.search_vectors", return_value=MOCK_RESULTS)
    @patch("app.rag.retriever.embed_query", return_value=MOCK_VECTOR)
    def test_retrieve_result_has_score_field(self, mock_embed, mock_search):
        from app.rag.retriever import retrieve
        results = retrieve("Dubai Marina", top_k=5)
        for r in results:
            assert "score" in r

    @patch("app.rag.retriever.search_vectors", return_value=MOCK_RESULTS)
    @patch("app.rag.retriever.embed_query", return_value=MOCK_VECTOR)
    def test_retrieve_result_has_metadata_field(self, mock_embed, mock_search):
        from app.rag.retriever import retrieve
        results = retrieve("Dubai Marina", top_k=5)
        for r in results:
            assert "metadata" in r


# ---------------------------------------------------------------------------
# Tests for vector_store (mock Qdrant client)
# ---------------------------------------------------------------------------

class TestVectorStore:
    def test_upsert_returns_count(self):
        from app.rag.vector_store import upsert_chunks
        mock_client = MagicMock()
        mock_client.upsert.return_value = None

        # Also mock ensure_collection to do nothing
        with patch("app.rag.vector_store.ensure_collection"):
            records = [
                {"id": 1, "vector": MOCK_VECTOR, "payload": {"text": "test", "doc_type": "property"}},
                {"id": 2, "vector": MOCK_VECTOR, "payload": {"text": "test2", "doc_type": "faq"}},
            ]
            count = upsert_chunks(records, client=mock_client)
        assert count == 2

    def test_upsert_empty_returns_zero(self):
        from app.rag.vector_store import upsert_chunks
        mock_client = MagicMock()
        with patch("app.rag.vector_store.ensure_collection"):
            count = upsert_chunks([], client=mock_client)
        assert count == 0

    def test_search_returns_empty_when_no_collection(self):
        from app.rag.vector_store import search_vectors
        with patch("app.rag.vector_store.collection_exists", return_value=False):
            results = search_vectors(MOCK_VECTOR, top_k=5)
        assert results == []

    def test_search_returns_empty_when_collection_empty(self):
        from app.rag.vector_store import search_vectors
        with patch("app.rag.vector_store.collection_exists", return_value=True), \
             patch("app.rag.vector_store.collection_count", return_value=0):
            results = search_vectors(MOCK_VECTOR, top_k=5)
        assert results == []


# ---------------------------------------------------------------------------
# Tests for embeddings module (no real model)
# ---------------------------------------------------------------------------

class TestEmbeddingsModule:
    def test_embedding_dim_constant_is_384(self):
        from app.rag.embeddings import EMBEDDING_DIM
        assert EMBEDDING_DIM == 384

    def test_embed_query_raises_on_empty(self):
        from app.rag.embeddings import embed_query
        with pytest.raises(ValueError):
            embed_query("")

    def test_validate_vector_raises_wrong_dim(self):
        from app.rag.embeddings import validate_vector
        with pytest.raises(ValueError, match="384"):
            validate_vector([0.1] * 10)

    def test_validate_vector_passes_correct_dim(self):
        from app.rag.embeddings import validate_vector
        validate_vector([0.0] * 384)  # should not raise

    @patch("app.rag.embeddings.get_embedder")
    def test_embed_texts_returns_list(self, mock_get_embedder):
        import numpy as np
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1] * 384, [0.2] * 384])
        mock_get_embedder.return_value = mock_model

        from app.rag.embeddings import embed_texts
        result = embed_texts(["hello", "world"])
        assert len(result) == 2
        assert len(result[0]) == 384

    @patch("app.rag.embeddings.get_embedder")
    def test_embed_texts_empty_input_returns_empty(self, mock_get_embedder):
        from app.rag.embeddings import embed_texts
        result = embed_texts([])
        assert result == []
        mock_get_embedder.assert_not_called()
