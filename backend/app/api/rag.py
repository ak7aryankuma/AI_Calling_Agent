"""
RAG API router — EstateVoice AI Phase 3 & 4.

Endpoints:
    POST /rag/search      — semantic search over the knowledge base
    POST /rag/answer      — RAG-powered Q&A using local LLM (LM Studio)
    GET  /rag/status      — knowledge base vector store health check
    GET  /rag/llm-status  — local LLM connection and model status
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.retriever import retrieve
from app.rag.vector_store import collection_count, collection_exists
from app.services.llm_service import (
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    get_llm_service,
)

router = APIRouter(prefix="/rag", tags=["RAG"])

# ---------------------------------------------------------------------------
# Valid document types
# ---------------------------------------------------------------------------

VALID_DOC_TYPES = {
    "property",
    "company_profile",
    "buying_process",
    "rental_process",
    "faq",
    "viewing_policy",
    "documentation_requirements",
}


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class RAGSearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, description="Natural-language search query")
    top_k: int = Field(5, ge=1, le=20, description="Number of results to return (1–20)")
    doc_type: Optional[str] = Field(
        None,
        description=(
            "Optional filter. One of: property, company_profile, buying_process, "
            "rental_process, faq, viewing_policy, documentation_requirements"
        ),
    )


class RAGResult(BaseModel):
    text: str
    score: float
    metadata: Dict[str, Any]


class RAGSearchResponse(BaseModel):
    query: str
    top_k: int
    doc_type_filter: Optional[str]
    total_results: int
    results: List[RAGResult]


class RAGStatusResponse(BaseModel):
    collection_exists: bool
    total_chunks: int
    status: str


class RAGAnswerRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, description="User's real-estate question")
    top_k: int = Field(4, ge=1, le=20, description="Number of context chunks to retrieve (1–20)")
    doc_type: Optional[str] = Field(
        None,
        description=(
            "Optional filter. One of: property, company_profile, buying_process, "
            "rental_process, faq, viewing_policy, documentation_requirements"
        ),
    )


class RAGSource(BaseModel):
    source: str = Field(..., description="Source document path or identifier")
    doc_type: Optional[str] = Field(None, description="Document type tag")
    property_id: Optional[str] = Field(None, description="Property ID if applicable")
    content: str = Field(..., description="Retrieved chunk content text")
    score: Optional[float] = Field(None, description="Relevance score from retriever")


class RAGAnswerResponse(BaseModel):
    question: str
    answer: str
    sources: List[RAGSource]
    model: str
    retrieval_count: int


class LLMStatusResponse(BaseModel):
    connected: bool
    base_url: str
    configured_model: str
    available_models: List[str]
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Search Endpoint (Phase 3)
# ---------------------------------------------------------------------------

@router.post("/search", response_model=RAGSearchResponse, summary="Semantic search")
def rag_search(request: RAGSearchRequest):
    """
    Retrieve the most semantically relevant chunks for a natural-language query.

    Returns 400 if the knowledge base has not been ingested yet.
    Returns 422 if request fields fail validation.
    """
    if request.doc_type and request.doc_type not in VALID_DOC_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid doc_type '{request.doc_type}'. Must be one of: {sorted(VALID_DOC_TYPES)}",
        )

    if not collection_exists() or collection_count() == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "The knowledge base has not been ingested yet. "
                "Run: cd backend && python -m app.rag.ingestion"
            ),
        )

    try:
        raw_results = retrieve(
            query=request.query,
            top_k=request.top_k,
            doc_type_filter=request.doc_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    results = [
        RAGResult(text=r["text"], score=r["score"], metadata=r["metadata"])
        for r in raw_results
    ]

    return RAGSearchResponse(
        query=request.query,
        top_k=request.top_k,
        doc_type_filter=request.doc_type,
        total_results=len(results),
        results=results,
    )


# ---------------------------------------------------------------------------
# Answer Endpoint (Phase 4)
# ---------------------------------------------------------------------------

@router.post("/answer", response_model=RAGAnswerResponse, summary="RAG question answering")
def rag_answer(request: RAGAnswerRequest):
    """
    Generate an answer to a real-estate question using retrieved context and local LLM.

    Steps:
      1. Validate question and optional filters.
      2. Retrieve top-k relevant chunks from Qdrant.
      3. Construct a strictly grounded prompt.
      4. Send prompt to local LM Studio inference server.
      5. Return natural-language answer along with source references.

    Error handling:
      - 400 if knowledge base is not ingested.
      - 422 if inputs are invalid.
      - 503 if LM Studio is offline or unreachable.
      - 504 if local LLM inference times out.
      - 502 if local LLM returns an error.
    """
    if request.doc_type and request.doc_type not in VALID_DOC_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid doc_type '{request.doc_type}'. Must be one of: {sorted(VALID_DOC_TYPES)}",
        )

    if not collection_exists() or collection_count() == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "The knowledge base has not been ingested yet. "
                "Run: cd backend && python -m app.rag.ingestion"
            ),
        )

    try:
        raw_results = retrieve(
            query=request.question,
            top_k=request.top_k,
            doc_type_filter=request.doc_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    llm = get_llm_service()

    try:
        rag_output = llm.generate_rag_answer(
            question=request.question,
            retrieved_chunks=raw_results,
        )
    except LLMConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"LM Studio local inference server is unavailable ({exc}). "
                "Please ensure LM Studio is running with its local server enabled at "
                f"{llm.base_url}."
            ),
        )
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=f"Local LLM inference timed out ({exc}). Try a shorter question or check LM Studio CPU load.",
        )
    except LLMError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Error from local LLM service: {exc}",
        )

    sources = [
        RAGSource(
            source=s.get("source", "knowledge_base"),
            doc_type=s.get("doc_type"),
            property_id=s.get("property_id"),
            content=s.get("content", ""),
            score=s.get("score"),
        )
        for s in rag_output.get("sources", [])
    ]

    return RAGAnswerResponse(
        question=request.question,
        answer=rag_output.get("answer", ""),
        sources=sources,
        model=rag_output.get("model", llm.model),
        retrieval_count=rag_output.get("retrieval_count", len(sources)),
    )


# ---------------------------------------------------------------------------
# Status Endpoints
# ---------------------------------------------------------------------------

@router.get("/status", response_model=RAGStatusResponse, summary="Knowledge base status")
def rag_status():
    """Check whether the knowledge base has been ingested."""
    exists = collection_exists()
    count = collection_count() if exists else 0
    status = "ready" if count > 0 else "not_ingested"
    return RAGStatusResponse(
        collection_exists=exists,
        total_chunks=count,
        status=status,
    )


@router.get("/llm-status", response_model=LLMStatusResponse, summary="Local LLM status")
def llm_status():
    """Check connectivity to LM Studio and list currently available models."""
    llm = get_llm_service()
    health = llm.check_health()
    return LLMStatusResponse(
        connected=health["connected"],
        base_url=health["base_url"],
        configured_model=health["configured_model"],
        available_models=health["available_models"],
        error=health["error"],
    )
