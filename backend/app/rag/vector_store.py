"""
vector_store.py — EstateVoice AI Phase 3

Wraps Qdrant local persistent storage.

Collection: estatevoice_chunks
  - Vectors: 384-dim (all-MiniLM-L6-v2)
  - Distance metric: Cosine
  - Storage: data/qdrant/   (local filesystem, not tracked by git)
  - Idempotent: repeated ingestion replaces, not duplicates, records.

The Qdrant storage directory is kept outside git via .gitignore.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.rag.embeddings import EMBEDDING_DIM

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

COLLECTION_NAME: str = "estatevoice_chunks"
_DISTANCE = Distance.COSINE


def _qdrant_path() -> Path:
    """
    Resolve the Qdrant storage path: <repo_root>/data/qdrant/
    Layout: backend/app/rag/vector_store.py  → 4 parents → repo root
    """
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    path = repo_root / "data" / "qdrant"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

_client: Optional[QdrantClient] = None


def get_client(storage_path: Optional[str] = None) -> QdrantClient:
    """
    Return a singleton QdrantClient backed by local persistent storage.

    Args:
        storage_path: Override path (useful in tests). If None, the default
                      data/qdrant/ directory is used.
    """
    global _client
    if _client is None:
        path = storage_path or str(_qdrant_path())
        _client = QdrantClient(path=path)
    return _client


def reset_client() -> None:
    """Force a new client on next call (useful in tests)."""
    global _client
    _client = None


# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------

def ensure_collection(client: Optional[QdrantClient] = None) -> None:
    """
    Create the collection if it does not already exist.

    Safe to call multiple times.
    """
    client = client or get_client()
    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=_DISTANCE),
        )


def collection_exists(client: Optional[QdrantClient] = None) -> bool:
    client = client or get_client()
    existing = {c.name for c in client.get_collections().collections}
    return COLLECTION_NAME in existing


def delete_collection(client: Optional[QdrantClient] = None) -> None:
    """Delete the collection (useful in tests or for a full re-index)."""
    client = client or get_client()
    if collection_exists(client):
        client.delete_collection(COLLECTION_NAME)


def collection_count(client: Optional[QdrantClient] = None) -> int:
    """Return the number of points currently stored in the collection."""
    client = client or get_client()
    if not collection_exists(client):
        return 0
    return client.count(COLLECTION_NAME).count


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def upsert_chunks(
    chunks_with_vectors: List[Dict[str, Any]],
    client: Optional[QdrantClient] = None,
) -> int:
    """
    Upsert a batch of chunks into Qdrant.

    Each item in *chunks_with_vectors* must be a dict with:
        - "id"     : deterministic integer ID
        - "vector" : List[float] of length EMBEDDING_DIM
        - "payload": Dict of metadata + "text" key

    Using upsert means repeated ingestion updates existing points
    instead of creating duplicates.

    Returns the number of points upserted.
    """
    client = client or get_client()
    ensure_collection(client)

    if not chunks_with_vectors:
        return 0

    points = [
        PointStruct(
            id=item["id"],
            vector=item["vector"],
            payload=item["payload"],
        )
        for item in chunks_with_vectors
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    return len(points)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search_vectors(
    query_vector: List[float],
    top_k: int = 5,
    doc_type_filter: Optional[str] = None,
    client: Optional[QdrantClient] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve the top-k most similar chunks to *query_vector*.

    Args:
        query_vector:   384-dimensional embedding for the query.
        top_k:          Number of results to return.
        doc_type_filter: If provided, only return chunks whose payload
                        "doc_type" field matches this value.
        client:         Optional injected QdrantClient (for testing).

    Returns:
        List of dicts, each with:
            - "text"      : chunk text
            - "score"     : cosine similarity score (0–1)
            - "metadata"  : all payload fields except "text"
    """
    client = client or get_client()

    if not collection_exists(client):
        return []
    if collection_count(client) == 0:
        return []

    qdrant_filter: Optional[Filter] = None
    if doc_type_filter:
        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="doc_type",
                    match=MatchValue(value=doc_type_filter),
                )
            ]
        )

    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=top_k,
        with_payload=True,
    ).points

    results = []
    for hit in hits:
        payload = dict(hit.payload or {})
        text = payload.pop("text", "")
        results.append({
            "text": text,
            "score": hit.score,
            "metadata": payload,
        })
    return results
