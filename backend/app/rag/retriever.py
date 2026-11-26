"""
retriever.py — EstateVoice AI Phase 14.6

High-performance hybrid retrieval API for EstateVoice AI.
Combines dense semantic vector search (all-MiniLM-L6-v2 in Qdrant) with
lexical BM25 indexing, domain query expansion, reciprocal rank fusion (RRF),
and local chunk deduplication.

Decouples deterministic property catalog search from unstructured document RAG.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from app.rag.chunker import Chunk, chunk_documents
from app.rag.document_loader import load_company_documents
from app.rag.embeddings import embed_query
from app.rag.vector_store import search_vectors

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain Synonyms & Acronym Expansions for Dubai Real Estate & Policies
# ---------------------------------------------------------------------------

EXPANSIONS = {
    r"\bmou\b": "mou form f unified sales contract agreement seller buyer",
    r"\bform\s*f\b": "form f mou unified sales contract agreement seller buyer",
    r"\bnoc\b": "noc no objection certificate developer approval fees clearance",
    r"\bejari\b": "ejari tenancy registration registry rera aed 220 1-3 working days dewa",
    r"\bdewa\b|\butility\s*deposit\b": "dewa dubai electricity water authority utility security deposit 1,000 apartment 2,000 villa",
    r"\bdld\b|\bdubai\s+land\s+department\b": "dld dubai land department 4% transfer fee admin fee 580 title deed",
    r"\brdsc\b": "rdsc rental dispute settlement centre tribunal tenancy dispute",
    r"\bexpats?\b|\bexpatriates?\b": "expat expatriate resident non-uae resident overseas foreign buyer 75-80% ltv",
    r"\bcheques?\b": "cheques payments annual rent rental installments post dated uae bank cheques",
    r"\bdeposit\b": "security deposit 5% 10% unfurnished furnished 30 days vacating refund dewa",
    r"\bcancel\b": "cancel cancellation notice 24 hours 4 hours 200 rebooking fee viewing appointment",
    r"\boffice\b": "head office marina plaza office address suite 1402 tower dubai marina operating hours",
    r"\bhead office\b": "office address suite 1402 marina plaza tower dubai marina",
    r"\bhours\b": "operating hours sunday thursday 9 am 7 pm opening hours saturday",
    r"\bconsultation\b": "consultation free initial consultation viewings completely free no charge",
    r"\b(sales?|buying|purchase|purchasing)\s+commission\b|\bcommission\b.*?\b(buy|buying|sale|sales|purchase|purchasing)\b": "real estate agency commission 2% purchase price buying costs",
    r"\b(rental|rent|lease|leasing)\s+commission\b|\bcommission\b.*?\b(rent|rental|lease|leasing)\b": "agency commission 5% annual rent key costs tenants",
    r"\bcommission\b": "agency commission percentage 2% purchase price 5% annual rent",
    r"\bfees?\b": "fees charges commission 2% 5% dld 4% admin 580 ejari 220",
    r"\bcharge\b": "charges fees cost commission free initial consultation",
    r"\bviewing\b": "viewing physical inspection viewing policy 24 hours notice id required",
    r"\bdocuments?\b": "documents passport emirates id visa proof of funds salary certificate",
    r"\brental\s*calculator\b|\bcalculator\b|\brent\s*index\b|\brental\s*index\b": "rera rental index online tool average market rents lawful rent increase 90 days notice",
    r"\bmaintenance\b": "maintenance repairs landlord tenant air conditioning ac maintenance responsibility",
    r"\bsublet\b|\bsubletting\b|\bsublease\b": "sublet subletting unauthorized landlord explicit written consent breach tenancy contract",
    r"\b(golden\s*visa|investor\s*visa|residency\s*visa|visa)\b": "residency visa 2-year investor visa AED 750,000 10-year Golden Visa AED 2 million immigration",
    r"\bfreehold\b|\bforeigners?\b|\bforeign\s*ownership\b": "foreigners purchase buy property Dubai designated freehold areas zones marina downtown palm",
    r"\bmortgage\b|\bltv\b|\bloan[-\s]*to[-\s]*value\b": "mortgage LTV loan ratio resident expatriates 75-80% non-residents 50-60% 20-25% down payment pre-approval 60 days",
    r"\btitle\s*deed\b": "title deed official legal document Dubai Land Department ownership",
    r"\bearly\s*termination\b|\bbreak\s*(?:a\s*)?lease\b": "early termination vacates before lease end 2 months rent compensation",
}


STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "in", "it", "to", "of", "and", "or", "for",
    "on", "with", "as", "at", "by", "from", "up", "about", "into", "over",
    "after", "no", "not", "any", "all", "me", "my", "we", "our", "you",
    "your", "they", "their", "this", "that", "these", "those", "can", "do",
    "does", "what", "which", "how", "where", "when", "why", "who"
}


def normalize_and_expand_query(query: str) -> str:
    """
    Normalizes conversational queries and expands domain acronyms/synonyms
    without altering original user intent.
    """
    clean_q = query.strip()
    q_lower = clean_q.lower()

    # Strip conversational lead-ins
    q_lower = re.sub(
        r"^(can you (please )?(tell|show) me|what (is|are) the|do you know|i (want|would like) to know|tell me about|could you explain)\s+",
        "",
        q_lower,
    )

    expanded_terms = []
    for pattern, expansion in EXPANSIONS.items():
        if re.search(pattern, q_lower):
            expanded_terms.append(expansion)

    if expanded_terms:
        return f"{clean_q} {' '.join(expanded_terms)}"
    return clean_q


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize and stem-normalize text for BM25 matching, filtering common stopwords."""
    clean = re.sub(r"[^\w\s%]", " ", text.lower())
    tokens = [t for t in clean.split() if len(t) > 1 and t not in STOPWORDS]
    return tokens


# ---------------------------------------------------------------------------
# In-Memory BM25 Index for Fast Lexical Retrieval
# ---------------------------------------------------------------------------

class BM25Retriever:
    """
    Fast, deterministic in-memory BM25 index over company knowledge chunks.
    Provides sub-millisecond lexical scoring for exact terms, numbers, and codes.
    """

    def __init__(self, chunks: Optional[List[Chunk]] = None):
        self.chunks: List[Chunk] = []
        self.doc_len: List[int] = []
        self.avg_dl: float = 1.0
        self.k1: float = 1.5
        self.b: float = 0.75
        self.df: Counter = Counter()
        self.inverted: List[Counter] = []
        self.idf: Dict[str, float] = {}
        self.N: int = 0

        if chunks:
            self.index_chunks(chunks)

    def index_chunks(self, chunks: List[Any]) -> None:
        self.chunks = chunks
        def _get_text(c):
            return c.text if hasattr(c, "text") else (c.get("text") or "")
        self.doc_len = [len(tokenize_for_bm25(_get_text(c))) for c in chunks]
        self.avg_dl = sum(self.doc_len) / max(1, len(self.doc_len))
        self.df = Counter()
        self.inverted = []
        for c in chunks:
            tf = Counter(tokenize_for_bm25(_get_text(c)))
            self.inverted.append(tf)
            for t in tf:
                self.df[t] += 1

        self.N = len(chunks)
        self.idf = {}
        for term, freq in self.df.items():
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_type_filter: Optional[str] = None,
    ) -> List[Tuple[int, float]]:
        if not self.chunks:
            return []

        expanded = normalize_and_expand_query(query)
        tokens = tokenize_for_bm25(expanded)
        if not tokens:
            return []

        scores: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self.inverted):
            chunk = self.chunks[idx]
            meta = chunk.metadata if hasattr(chunk, "metadata") else (chunk.get("metadata") or {})
            if doc_type_filter and meta.get("doc_type") != doc_type_filter:
                continue

            dl = self.doc_len[idx]
            score = 0.0
            for t in tokens:
                if t in tf:
                    f = tf[t]
                    numerator = f * (self.k1 + 1.0)
                    denominator = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                    score += self.idf.get(t, 0.0) * (numerator / denominator)

            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# Singleton BM25 index
_BM25_INSTANCE: Optional[BM25Retriever] = None


def get_bm25_retriever() -> BM25Retriever:
    """Return singleton in-memory BM25 index over company knowledge chunks."""
    global _BM25_INSTANCE
    if _BM25_INSTANCE is None:
        try:
            docs = load_company_documents()
            chunks = chunk_documents(docs)
            _BM25_INSTANCE = BM25Retriever(chunks)
            logger.info("Initialized BM25 index with %d company knowledge chunks.", len(chunks))
        except Exception as exc:
            logger.warning("Could not initialize BM25 index: %s", exc)
            _BM25_INSTANCE = BM25Retriever([])
    return _BM25_INSTANCE


def reset_bm25_retriever() -> None:
    """Reset BM25 singleton (useful in tests)."""
    global _BM25_INSTANCE
    _BM25_INSTANCE = None


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion (RRF) & Local Reranking
# ---------------------------------------------------------------------------

def _token_jaccard_similarity(t1: str, t2: str) -> float:
    s1 = set(tokenize_for_bm25(t1))
    s2 = set(tokenize_for_bm25(t2))
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def fuse_and_rerank(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    top_k: int = 5,
    rrf_k: float = 60.0,
    dense_weight: float = 0.60,
    bm25_weight: float = 0.40,
    doc_type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Performs Reciprocal Rank Fusion of dense vector search and BM25 lexical hits,
    deduplicates overlapping chunks, and calibrates combined relevance scores.
    """
    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}
    dense_scores: Dict[str, float] = {}
    bm25_scores: Dict[str, float] = {}

    # 1. Process dense results
    for rank, hit in enumerate(dense_results, start=1):
        meta = hit.get("metadata") or {}
        # Exclude property chunks when retrieving for knowledge / policies
        if meta.get("doc_type") == "property" and doc_type_filter != "property":
            continue
        key = hit.get("id") or f"{meta.get('source')}::{meta.get('chunk_index', rank)}"
        chunk_map[key] = hit
        dense_scores[key] = float(hit.get("score", 0.0))
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (dense_weight / (rrf_k + rank))

    # 2. Process BM25 results
    for rank, hit in enumerate(bm25_results, start=1):
        meta = hit.get("metadata") or {}
        if meta.get("doc_type") == "property" and doc_type_filter != "property":
            continue
        key = hit.get("id") or f"{meta.get('source')}::{meta.get('chunk_index', rank)}"
        if key not in chunk_map:
            chunk_map[key] = hit
        bm25_scores[key] = float(hit.get("score", 0.0))
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (bm25_weight / (rrf_k + rank))

    if not rrf_scores:
        return []

    # 3. Sort by fused RRF score
    sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)

    # 4. Deduplicate and construct output
    deduped_results: List[Dict[str, Any]] = []
    seen_texts: List[str] = []

    for k in sorted_keys:
        cand = chunk_map[k]
        cand_text = cand.get("text", "")

        # Check token Jaccard overlap with already accepted chunks
        is_duplicate = False
        for seen in seen_texts:
            if _token_jaccard_similarity(cand_text, seen) > 0.85:
                is_duplicate = True
                break

        if is_duplicate:
            continue

        seen_texts.append(cand_text)

        # Calibrated confidence score (normalized between 0.0 and 1.0)
        d_score = dense_scores.get(k, 0.0)
        b_score = bm25_scores.get(k, 0.0)
        # Normalize BM25 score sigmoidally
        norm_b = 1.0 / (1.0 + math.exp(-b_score / 10.0)) if b_score > 0 else 0.0
        calibrated_score = round(max(d_score, norm_b * 0.90, (d_score + norm_b) / 2.0), 4)

        item = {
            "id": cand.get("id"),
            "text": cand_text,
            "score": calibrated_score,
            "metadata": cand.get("metadata", {}),
            "retrieval_method": "hybrid_rrf",
            "dense_score": round(d_score, 4),
            "bm25_score": round(b_score, 4),
        }
        deduped_results.append(item)
        if len(deduped_results) >= top_k:
            break

    return deduped_results


# ---------------------------------------------------------------------------
# Public Retriever Function
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    top_k: int = 5,
    doc_type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve the most relevant knowledge chunks using hybrid vector + BM25 fusion.

    Args:
        query:          Natural language search query.
        top_k:          Maximum number of chunks to return (1-20).
        doc_type_filter: Optional document type restriction.

    Returns:
        Ranked list of chunk dictionaries with text, calibrated score, and metadata.
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("Query cannot be empty")
    if not (1 <= top_k <= 20):
        raise ValueError("top_k must be between 1 and 20")

    t0 = time.perf_counter()

    # 1. Dense retrieval with query expansion
    expanded_query = normalize_and_expand_query(query)
    query_vector = embed_query(expanded_query)
    dense_candidates = search_vectors(
        query_vector=query_vector,
        top_k=top_k,
        doc_type_filter=doc_type_filter,
    )

    if not dense_candidates:
        return []

    # 2. BM25 lexical retrieval
    bm25 = get_bm25_retriever()
    bm25_hits = bm25.search(
        query=query,
        top_k=top_k,
        doc_type_filter=doc_type_filter,
    )
    bm25_candidates = [
        {
            "text": bm25.chunks[idx].text,
            "score": score,
            "metadata": bm25.chunks[idx].metadata,
        }
        for idx, score in bm25_hits
    ]

    # 3. Hybrid candidate fusion & reranking
    results = fuse_and_rerank(
        dense_results=dense_candidates,
        bm25_results=bm25_candidates,
        top_k=top_k,
        doc_type_filter=doc_type_filter,
    )

    duration_ms = (time.perf_counter() - t0) * 1000.0

    # Observability event logging
    try:
        from app.services.observability_service import record_event
        record_event(
            category="rag",
            event_type="hybrid_retrieval",
            duration_ms=duration_ms,
            status="success",
            payload={
                "top_k": top_k,
                "doc_type_filter": doc_type_filter,
                "dense_count": len(dense_candidates),
                "bm25_count": len(bm25_candidates),
                "fused_count": len(results),
            },
        )
    except Exception:
        pass

    return results
