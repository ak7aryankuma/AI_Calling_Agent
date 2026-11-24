"""
embeddings.py — EstateVoice AI Phase 3

Wraps sentence-transformers to generate local embeddings.

Model: all-MiniLM-L6-v2
  - Size on disk: ~90 MB
  - Embedding dimensions: 384
  - Fully open-source (Apache 2.0)
  - Downloaded once to the HuggingFace cache (~/.cache/huggingface/)
  - No internet required after first download

Usage:
    from app.rag.embeddings import get_embedder, embed_texts, EMBEDDING_DIM
    embedder = get_embedder()
    vectors  = embed_texts(["some text", "another text"])
"""

from __future__ import annotations

from typing import List

from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384          # fixed for this model

# ---------------------------------------------------------------------------
# Lazy singleton
# ---------------------------------------------------------------------------

_model: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    """
    Return a singleton SentenceTransformer instance.

    The model is downloaded once (~90 MB) to the HuggingFace cache directory
    (typically ~/.cache/huggingface/hub/) and reused on subsequent calls.

    No internet connection is required after the first download.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    """
    Generate embeddings for a list of text strings.

    Args:
        texts:      List of non-empty strings to embed.
        batch_size: Processing batch size (larger = faster on GPU, but we
                    default to CPU-friendly 64).

    Returns:
        List of float vectors, one per input string.
        Each vector has exactly EMBEDDING_DIM (384) dimensions.
    """
    if not texts:
        return []

    embedder = get_embedder()
    vectors = embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [v.tolist() for v in vectors]


def embed_query(query: str) -> List[float]:
    """Embed a single query string and return its vector."""
    if not query or not query.strip():
        raise ValueError("Query text cannot be empty")
    return embed_texts([query.strip()])[0]


def validate_vector(vector: List[float]) -> None:
    """Raise ValueError if the vector does not match EMBEDDING_DIM."""
    if len(vector) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIM}, got {len(vector)}"
        )
