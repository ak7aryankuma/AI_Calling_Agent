"""
llm_service.py — EstateVoice AI Phase 4

Local Large Language Model (LLM) service connecting to LM Studio's
OpenAI-compatible HTTP API (e.g. http://127.0.0.1:1234/v1).

Features:
  - Local inference only ($0, no cloud / paid APIs)
  - Configurable model (supports switching between Gemma, Qwen, etc.)
  - Connection health checks and available model discovery
  - RAG prompt assembly with strict grounding instructions
  - Typed exceptions for connection, timeout, and response errors
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class LLMError(Exception):
    """Base exception for LLM operations."""
    pass


class LLMConnectionError(LLMError):
    """Raised when the local LLM server (LM Studio) cannot be reached."""
    pass


class LLMTimeoutError(LLMError):
    """Raised when the local LLM takes longer to respond than the configured timeout."""
    pass


class LLMResponseError(LLMError):
    """Raised when the LLM returns an invalid, empty, or unexpected response."""
    pass


# ---------------------------------------------------------------------------
# System prompt for RAG
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are EstateVoice AI, a helpful, polite, and professional real estate assistant for EstateVoice Realty.

Follow these strict instructions:
1. Answer the user's question using ONLY the provided retrieved context.
2. Never invent or hallucinate property details, prices, locations, policies, or company information.
3. If the provided context does not contain sufficient information to answer the question, state clearly and honestly: "I do not have sufficient information in the available knowledge base to answer this question." Do not manufacture an answer.
4. Never claim that a property is available unless the retrieved data explicitly confirms it.
5. All listings and documents are for demonstration purposes; do not present them as real-world verified listings.
6. Give concise, professional, and clear answers.
7. Where relevant, invite the user to ask further questions or narrow down their criteria (e.g., location, budget, bedrooms).
"""


# ---------------------------------------------------------------------------
# LLM Service class
# ---------------------------------------------------------------------------

class LLMService:
    """Manages interaction with a locally running LM Studio instance."""

    def __init__(self, settings: Optional[Settings] = None, trust_env: bool = False) -> None:
        cfg = settings or get_settings()
        self.base_url = cfg.llm_base_url.rstrip("/")
        self.model = cfg.llm_model
        self.api_key = cfg.llm_api_key
        self.temperature = cfg.llm_temperature
        self.max_tokens = cfg.llm_max_tokens
        self.timeout = cfg.llm_timeout
        self.trust_env = trust_env  # False ensures local requests bypass HTTP_PROXY/HTTPS_PROXY

    def _get_headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _create_client(self, timeout: float) -> httpx.Client:
        """Create an HTTP client for LM Studio, ensuring local proxy bypass."""
        return httpx.Client(timeout=timeout, trust_env=self.trust_env)

    def check_health(self) -> Dict[str, Any]:
        """
        Check if LM Studio is reachable and query available models.

        Returns:
            {
                "connected": bool,
                "base_url": str,
                "configured_model": str,
                "available_models": list[str],
                "error": str | None
            }
        """
        url = f"{self.base_url}/models"
        try:
            with self._create_client(timeout=min(self.timeout, 5.0)) as client:
                resp = client.get(url, headers=self._get_headers())
                if resp.status_code == 200:
                    data = resp.json()
                    models = [m.get("id") for m in data.get("data", []) if m.get("id")]
                    return {
                        "connected": True,
                        "base_url": self.base_url,
                        "configured_model": self.model,
                        "available_models": models,
                        "error": None,
                    }
                return {
                    "connected": False,
                    "base_url": self.base_url,
                    "configured_model": self.model,
                    "available_models": [],
                    "error": f"LM Studio returned status {resp.status_code}",
                }
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            return {
                "connected": False,
                "base_url": self.base_url,
                "configured_model": self.model,
                "available_models": [],
                "error": f"Cannot connect to LM Studio at {self.base_url}: {exc}",
            }
        except httpx.TimeoutException:
            return {
                "connected": False,
                "base_url": self.base_url,
                "configured_model": self.model,
                "available_models": [],
                "error": f"Timed out connecting to LM Studio at {self.base_url}",
            }
        except Exception as exc:
            return {
                "connected": False,
                "base_url": self.base_url,
                "configured_model": self.model,
                "available_models": [],
                "error": str(exc),
            }

    def get_available_models(self) -> List[str]:
        """Fetch list of available model IDs from LM Studio."""
        health = self.check_health()
        if not health["connected"]:
            raise LLMConnectionError(
                f"LM Studio is not reachable at {self.base_url}. Error: {health['error']}"
            )
        return health["available_models"]

    def build_prompt(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        """
        Assemble the system prompt and conversation messages with retrieved context.
        """
        context_parts: List[str] = []
        for i, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata", {})
            src = meta.get("source", "Unknown")
            pid = meta.get("property_id")
            header = f"[Source {i}: {src}"
            if pid:
                header += f" (Property ID: {pid})"
            header += "]"
            text = chunk.get("text", "").strip()
            context_parts.append(f"{header}\n{text}")

        context_str = "\n\n---\n\n".join(context_parts)

        user_content = (
            f"Here is the retrieved context from EstateVoice Realty's knowledge base:\n\n"
            f"{context_str}\n\n"
            f"Based STRICTLY on the above context, please answer this question:\n"
            f"{question}"
        )

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def generate_chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Send a chat completion request to LM Studio's OpenAI-compatible endpoint.

        Returns raw completion payload or raises LLMError subclasses.
        """
        target_model = model or self.model
        target_temp = self.temperature if temperature is None else temperature
        target_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        target_timeout = self.timeout if timeout is None else timeout

        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": target_temp,
            "max_tokens": target_max_tokens,
            "stream": False,
        }

        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()

        try:
            with self._create_client(timeout=target_timeout) as client:
                resp = client.post(url, json=payload, headers=self._get_headers())
                duration_ms = (time.perf_counter() - t0) * 1000.0

                if resp.status_code == 200:
                    data = resp.json()
                    choices = data.get("choices", [])
                    if not choices:
                        raise LLMResponseError("LM Studio returned empty choices list.")
                    message = choices[0].get("message", {})
                    content = message.get("content", "")
                    if not content or not content.strip():
                        raise LLMResponseError("LM Studio returned empty response content.")

                    # Phase 13 Observability event logging
                    try:
                        from app.services.observability_service import record_event
                        record_event(
                            category="llm",
                            event_type="chat_completion",
                            duration_ms=duration_ms,
                            status="success",
                            payload={"model": target_model, "max_tokens": target_max_tokens},
                        )
                    except Exception:
                        pass

                    return data

                # Non-200 responses
                error_body = resp.text
                err_msg = f"Model '{target_model}' not found in LM Studio. Error: {error_body}" if resp.status_code == 404 else f"LM Studio returned status {resp.status_code}: {error_body}"
                try:
                    from app.services.observability_service import record_event
                    record_event(
                        category="llm",
                        event_type="chat_completion",
                        duration_ms=duration_ms,
                        status="error",
                        payload={"model": target_model},
                        error_message=err_msg,
                    )
                except Exception:
                    pass

                raise LLMResponseError(err_msg)

        except (httpx.ConnectError, httpx.NetworkError) as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            try:
                from app.services.observability_service import record_event
                record_event(
                    category="llm",
                    event_type="chat_completion",
                    duration_ms=duration_ms,
                    status="error",
                    payload={"model": target_model},
                    error_message=str(exc),
                )
            except Exception:
                pass
            raise LLMConnectionError(
                f"Cannot connect to LM Studio at {self.base_url}. "
                f"Ensure LM Studio is running and the Local Server is started. ({exc})"
            ) from exc
        except httpx.TimeoutException as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            try:
                from app.services.observability_service import record_event
                record_event(
                    category="llm",
                    event_type="chat_completion",
                    duration_ms=duration_ms,
                    status="error",
                    payload={"model": target_model},
                    error_message="Request timed out",
                )
            except Exception:
                pass
            raise LLMTimeoutError(
                f"Request to LM Studio timed out after {target_timeout} seconds."
            ) from exc
        except LLMError:
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            try:
                from app.services.observability_service import record_event
                record_event(
                    category="llm",
                    event_type="chat_completion",
                    duration_ms=duration_ms,
                    status="error",
                    payload={"model": target_model},
                    error_message=str(exc),
                )
            except Exception:
                pass
            raise LLMError(f"Unexpected error communicating with LM Studio: {exc}") from exc

    def generate_rag_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Perform RAG generation given a question and retrieved chunks.

        Returns:
            {
                "answer": str,
                "model": str,
                "sources": list[dict],
                "retrieval_count": int,
            }
        """
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        # Extract source references from chunks
        sources = []
        for c in retrieved_chunks:
            meta = c.get("metadata", {})
            sources.append({
                "source": meta.get("source", "knowledge_base"),
                "doc_type": meta.get("doc_type", "unknown"),
                "property_id": meta.get("property_id"),
                "content": c.get("text", "").strip(),
                "score": c.get("score"),
            })

        # If no chunks were retrieved at all
        if not retrieved_chunks:
            return {
                "answer": (
                    "I could not find sufficient information in the available knowledge base "
                    "to answer your question. Please try asking about specific property types, "
                    "locations (such as Dubai Marina, Palm Jumeirah, Downtown Dubai), or buying/rental procedures."
                ),
                "model": model or self.model,
                "sources": [],
                "retrieval_count": 0,
            }

        messages = self.build_prompt(clean_question, retrieved_chunks)
        raw_completion = self.generate_chat_completion(messages, model=model)

        answer_text = raw_completion["choices"][0]["message"]["content"].strip()
        model_used = raw_completion.get("model", model or self.model)

        return {
            "answer": answer_text,
            "model": model_used,
            "sources": sources,
            "retrieval_count": len(retrieved_chunks),
        }


# ---------------------------------------------------------------------------
# Global service singleton helper
# ---------------------------------------------------------------------------

_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """Return a singleton instance of LLMService."""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service


def reset_llm_service() -> None:
    """Reset the singleton instance (useful in tests)."""
    global _llm_service
    _llm_service = None
