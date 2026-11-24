"""
test_ingestion.py — EstateVoice AI Phase 3

Tests for ingestion.py and the POST /rag/search API endpoint.

All tests use mock embeddings and an in-memory Qdrant client so:
  - No real model download is required
  - No files are written to disk
  - Tests run fully offline
"""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

MOCK_DIM = 384
MOCK_VECTOR = [0.1] * MOCK_DIM


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_embedder():
    """Return a mock SentenceTransformer whose encode() returns fake vectors."""
    import numpy as np
    mock_model = MagicMock()
    mock_model.encode.side_effect = lambda texts, **kw: np.array(
        [[0.1] * MOCK_DIM for _ in texts]
    )
    return mock_model


# ---------------------------------------------------------------------------
# Ingestion pipeline tests (mock embeddings + temp Qdrant)
# ---------------------------------------------------------------------------

class TestIngestionPipeline:
    @pytest.fixture(autouse=True)
    def _reset_vector_store(self):
        """
        Each test gets a fresh in-memory Qdrant client so ingestion state
        doesn't leak between tests.
        """
        from qdrant_client import QdrantClient
        from app.rag import vector_store as vs

        in_mem_client = QdrantClient(":memory:")
        vs.reset_client()

        with patch.object(vs, "get_client", return_value=in_mem_client), \
             patch("app.rag.ingestion.get_client", return_value=in_mem_client):
            yield in_mem_client

        vs.reset_client()

    @patch("app.rag.ingestion.embed_texts", return_value=[[0.1] * MOCK_DIM])
    def test_ingestion_loads_documents(self, mock_embed, _reset_vector_store):
        from app.rag.ingestion import run_ingestion
        # Patch embed_texts to return a vector per chunk
        with patch("app.rag.ingestion.embed_texts") as mock_emb:
            mock_emb.side_effect = lambda texts, **kw: [[0.1] * MOCK_DIM for _ in texts]
            result = run_ingestion(verbose=False)

        assert result["documents_loaded"] >= 38  # 32 properties + 6 docs

    @patch("app.rag.ingestion.embed_texts")
    def test_ingestion_creates_chunks(self, mock_emb, _reset_vector_store):
        mock_emb.side_effect = lambda texts, **kw: [[0.1] * MOCK_DIM for _ in texts]
        from app.rag.ingestion import run_ingestion
        result = run_ingestion(verbose=False)
        assert result["chunks_created"] > 0

    @patch("app.rag.ingestion.embed_texts")
    def test_ingestion_upserts_chunks(self, mock_emb, _reset_vector_store):
        mock_emb.side_effect = lambda texts, **kw: [[0.1] * MOCK_DIM for _ in texts]
        from app.rag.ingestion import run_ingestion
        result = run_ingestion(verbose=False)
        assert result["chunks_upserted"] > 0

    @patch("app.rag.ingestion.embed_texts")
    def test_ingestion_idempotent(self, mock_emb, _reset_vector_store):
        """Running ingestion twice must not duplicate records."""
        mock_emb.side_effect = lambda texts, **kw: [[0.1] * MOCK_DIM for _ in texts]
        from app.rag.ingestion import run_ingestion
        r1 = run_ingestion(verbose=False)
        r2 = run_ingestion(verbose=False)
        # Second run total should equal first run total (upsert, not insert)
        assert r1["total_in_store"] == r2["total_in_store"]

    @patch("app.rag.ingestion.embed_texts")
    def test_ingestion_summary_has_expected_keys(self, mock_emb, _reset_vector_store):
        mock_emb.side_effect = lambda texts, **kw: [[0.1] * MOCK_DIM for _ in texts]
        from app.rag.ingestion import run_ingestion
        result = run_ingestion(verbose=False)
        for key in ("documents_loaded", "chunks_created", "chunks_upserted",
                    "total_in_store", "elapsed_seconds"):
            assert key in result

    @patch("app.rag.ingestion.embed_texts")
    def test_chunk_id_deterministic(self, mock_emb, _reset_vector_store):
        from app.rag.ingestion import _chunk_id
        id1 = _chunk_id("data/properties.json", 0, "EV-001")
        id2 = _chunk_id("data/properties.json", 0, "EV-001")
        assert id1 == id2

    def test_chunk_id_different_for_different_inputs(self):
        from app.rag.ingestion import _chunk_id
        assert _chunk_id("source_a", 0, None) != _chunk_id("source_b", 0, None)
        assert _chunk_id("source_a", 0, None) != _chunk_id("source_a", 1, None)
        # Different property IDs from the same source get different IDs
        assert _chunk_id("data/properties.json", 0, "EV-001") != _chunk_id("data/properties.json", 0, "EV-002")


# ---------------------------------------------------------------------------
# POST /rag/search API tests
# ---------------------------------------------------------------------------

class TestRAGSearchAPI:
    def test_search_returns_400_when_not_ingested(self):
        """Before ingestion, POST /rag/search must return 400."""
        with patch("app.api.rag.collection_exists", return_value=False):
            resp = client.post("/rag/search", json={"query": "furnished apartment"})
        assert resp.status_code == 400

    def test_search_returns_400_when_collection_empty(self):
        with patch("app.api.rag.collection_exists", return_value=True), \
             patch("app.api.rag.collection_count", return_value=0):
            resp = client.post("/rag/search", json={"query": "furnished apartment"})
        assert resp.status_code == 400

    def test_search_returns_422_for_missing_query(self):
        resp = client.post("/rag/search", json={})
        assert resp.status_code == 422

    def test_search_returns_422_for_query_too_short(self):
        resp = client.post("/rag/search", json={"query": "ab"})
        assert resp.status_code == 422

    def test_search_returns_422_for_invalid_doc_type(self):
        with patch("app.api.rag.collection_exists", return_value=True), \
             patch("app.api.rag.collection_count", return_value=50):
            resp = client.post(
                "/rag/search",
                json={"query": "find me a villa", "doc_type": "invalid_type"},
            )
        assert resp.status_code == 422

    def test_search_returns_422_for_top_k_zero(self):
        resp = client.post("/rag/search", json={"query": "villa in marina", "top_k": 0})
        assert resp.status_code == 422

    def test_search_returns_422_for_top_k_too_large(self):
        resp = client.post("/rag/search", json={"query": "villa in marina", "top_k": 25})
        assert resp.status_code == 422

    def test_search_returns_results_when_ingested(self):
        mock_results = [
            {
                "text": "Property: 2BR Apartment in Dubai Marina",
                "score": 0.92,
                "metadata": {"source": "data/properties.json", "doc_type": "property",
                              "property_id": "EV-001", "location": "Dubai Marina"},
            }
        ]
        with patch("app.api.rag.collection_exists", return_value=True), \
             patch("app.api.rag.collection_count", return_value=100), \
             patch("app.api.rag.retrieve", return_value=mock_results):
            resp = client.post("/rag/search", json={"query": "furnished Dubai Marina apartment"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["total_results"] == 1
        assert body["results"][0]["score"] == 0.92

    def test_search_response_shape(self):
        mock_results: List[Dict[str, Any]] = []
        with patch("app.api.rag.collection_exists", return_value=True), \
             patch("app.api.rag.collection_count", return_value=100), \
             patch("app.api.rag.retrieve", return_value=mock_results):
            resp = client.post("/rag/search", json={"query": "buying process Dubai"})

        assert resp.status_code == 200
        body = resp.json()
        for key in ("query", "top_k", "doc_type_filter", "total_results", "results"):
            assert key in body

    def test_search_with_doc_type_filter_property(self):
        mock_results: List[Dict[str, Any]] = []
        with patch("app.api.rag.collection_exists", return_value=True), \
             patch("app.api.rag.collection_count", return_value=100), \
             patch("app.api.rag.retrieve", return_value=mock_results) as mock_ret:
            client.post(
                "/rag/search",
                json={"query": "2 bedroom apartment", "doc_type": "property"},
            )
            mock_ret.assert_called_once()
            call_kwargs = mock_ret.call_args
            # doc_type_filter should be "property"
            assert "property" in str(call_kwargs)

    def test_search_empty_results_returns_200(self):
        with patch("app.api.rag.collection_exists", return_value=True), \
             patch("app.api.rag.collection_count", return_value=100), \
             patch("app.api.rag.retrieve", return_value=[]):
            resp = client.post("/rag/search", json={"query": "zzz completely irrelevant query xyz"})
        assert resp.status_code == 200
        assert resp.json()["total_results"] == 0


# ---------------------------------------------------------------------------
# GET /rag/status tests
# ---------------------------------------------------------------------------

class TestRAGStatusAPI:
    def test_status_endpoint_200(self):
        with patch("app.api.rag.collection_exists", return_value=False), \
             patch("app.api.rag.collection_count", return_value=0):
            resp = client.get("/rag/status")
        assert resp.status_code == 200

    def test_status_not_ingested(self):
        with patch("app.api.rag.collection_exists", return_value=False), \
             patch("app.api.rag.collection_count", return_value=0):
            body = client.get("/rag/status").json()
        assert body["status"] == "not_ingested"
        assert body["total_chunks"] == 0

    def test_status_ready_after_ingestion(self):
        with patch("app.api.rag.collection_exists", return_value=True), \
             patch("app.api.rag.collection_count", return_value=150):
            body = client.get("/rag/status").json()
        assert body["status"] == "ready"
        assert body["total_chunks"] == 150


# ---------------------------------------------------------------------------
# Phase 1 & 2 regression
# ---------------------------------------------------------------------------

class TestPhase1And2Regression:
    def test_health_still_ok(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_root_still_ok(self):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_properties_list_still_works(self):
        resp = client.get("/properties")
        assert resp.status_code == 200
        assert resp.json()["total"] >= 30

    def test_property_detail_still_works(self):
        resp = client.get("/properties/EV-001")
        assert resp.status_code == 200

    def test_property_404_still_works(self):
        resp = client.get("/properties/EV-999")
        assert resp.status_code == 404

    def test_property_locations_still_works(self):
        resp = client.get("/properties/locations")
        assert resp.status_code == 200

    def test_property_types_still_works(self):
        resp = client.get("/properties/types")
        assert resp.status_code == 200
