"""
ingestion.py — EstateVoice AI Phase 3

One-command ingestion pipeline:

  python -m app.rag.ingestion

Steps:
  1. Load all documents (properties.json + docs/*.md)
  2. Chunk each document
  3. Generate embeddings (all-MiniLM-L6-v2)
  4. Upsert into Qdrant (idempotent — safe to repeat)
  5. Print a summary report

Deterministic IDs
-----------------
Each chunk is assigned a stable integer ID derived from the hash of its
(source, chunk_index) pair so that re-running ingestion updates existing
records rather than adding duplicates.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List

from app.rag.chunker import Chunk, chunk_documents
from app.rag.document_loader import load_all_documents
from app.rag.embeddings import embed_texts
from app.rag.vector_store import (
    collection_count,
    ensure_collection,
    get_client,
    upsert_chunks,
)

# ---------------------------------------------------------------------------
# Chunk size settings (can be overridden by callers)
# ---------------------------------------------------------------------------

CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 100


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def _chunk_id(source: str, chunk_index: int, property_id: str | None = None) -> int:
    """
    Generate a stable, positive integer ID for a chunk.

    Uses SHA-256 of (source + property_id + chunk_index) so that
    different property records from the same JSON file get distinct IDs.
    """
    parts = f"{source}::{property_id or 'none'}::{chunk_index}"
    digest = hashlib.sha256(parts.encode()).hexdigest()[:15]  # 60-bit int
    return int(digest, 16)


# ---------------------------------------------------------------------------
# Build Qdrant-ready records
# ---------------------------------------------------------------------------

def _build_records(
    chunks: List[Chunk],
    vectors: List[List[float]],
) -> List[Dict[str, Any]]:
    """Combine chunks and their vectors into upsert-ready dicts."""
    records = []
    for chunk, vector in zip(chunks, vectors):
        source = chunk.metadata.get("source", "unknown")
        idx = chunk.metadata.get("chunk_index", 0)
        prop_id = chunk.metadata.get("property_id")
        record_id = _chunk_id(source, idx, prop_id)

        payload = {**chunk.metadata, "text": chunk.text}
        records.append({"id": record_id, "vector": vector, "payload": payload})
    return records


# ---------------------------------------------------------------------------
# Main ingestion function
# ---------------------------------------------------------------------------

def run_ingestion(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute the full ingestion pipeline and return a summary dict.

    Args:
        chunk_size:    Characters per chunk (default 500).
        chunk_overlap: Overlap between adjacent chunks (default 100).
        verbose:       Print progress messages when True.

    Returns:
        {
            "documents_loaded": int,
            "chunks_created":   int,
            "chunks_upserted":  int,
            "total_in_store":   int,
            "elapsed_seconds":  float,
        }
    """
    start = time.perf_counter()

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    # -- Step 1: Load --
    log("📂  Loading documents …")
    docs = load_all_documents()
    log(f"    Loaded {len(docs)} documents")

    # -- Step 2: Chunk --
    log("✂️   Chunking …")
    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    log(f"    Created {len(chunks)} chunks")

    if not chunks:
        log("⚠️   No chunks to ingest. Aborting.")
        return {
            "documents_loaded": len(docs),
            "chunks_created": 0,
            "chunks_upserted": 0,
            "total_in_store": 0,
            "elapsed_seconds": time.perf_counter() - start,
        }

    # -- Step 3: Embed --
    log("🔢  Generating embeddings (this may take a minute on first run) …")
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts)
    log(f"    Generated {len(vectors)} embeddings (dim={len(vectors[0])})")

    # -- Step 4: Upsert --
    log("💾  Upserting into Qdrant …")
    client = get_client()
    ensure_collection(client)
    records = _build_records(chunks, vectors)
    upserted = upsert_chunks(records, client=client)

    total = collection_count(client)
    elapsed = time.perf_counter() - start

    log(f"✅  Done — {upserted} chunks upserted, {total} total in store")
    log(f"⏱️   Elapsed: {elapsed:.1f}s")

    return {
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_upserted": upserted,
        "total_in_store": total,
        "elapsed_seconds": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    summary = run_ingestion(verbose=True)
    print("\n--- Ingestion Summary ---")
    for key, value in summary.items():
        print(f"  {key}: {value}")
