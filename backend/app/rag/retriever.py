"""
retriever.py — EstateVoice AI Phase 3

High-level retrieval API for EstateVoice AI.

Takes a plain-English query, generates an embedding, and returns the
most relevant chunks from Qdrant.  The existing structured property
search (Phase 2) is left completely untouched.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.rag.embeddings import embed_query
from app.rag.vector_store import search_vectors


import time

# ---------------------------------------------------------------------------
# Public retriever function
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    top_k: int = 5,
    doc_type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve the most semantically relevant chunks for a natural-language query.

    Args:
        query:          Plain-English search question or phrase.
        top_k:          Maximum number of results to return (1–20).
        doc_type_filter: Restrict results to a specific document type.
                        Supported values: "property", "company_profile",
                        "buying_process", "rental_process", "faq",
                        "viewing_policy", "documentation_requirements".

    Returns:
        A list of dicts (may be empty), each containing:
            - "text"      : chunk text
            - "score"     : cosine similarity (0–1, higher = more relevant)
            - "metadata"  : provenance metadata (source, doc_type, property_id, …)

    Raises:
        ValueError: if query is empty or top_k is out of range.
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("Query cannot be empty")
    if not (1 <= top_k <= 20):
        raise ValueError("top_k must be between 1 and 20")

    t0 = time.perf_counter()
    query_vector = embed_query(query)
    results = search_vectors(
        query_vector=query_vector,
        top_k=top_k,
        doc_type_filter=doc_type_filter,
    )
    duration_ms = (time.perf_counter() - t0) * 1000.0

    # Phase 13 Observability event logging
    try:
        from app.services.observability_service import record_event
        record_event(
            category="rag",
            event_type="vector_search",
            duration_ms=duration_ms,
            status="success",
            payload={
                "top_k": top_k,
                "doc_type_filter": doc_type_filter,
                "chunks_retrieved": len(results),
            },
        )
    except Exception:
        pass

    return results
