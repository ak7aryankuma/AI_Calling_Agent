"""
test_llm.py — EstateVoice AI Phase 4

Unit and integration tests for Local LLM service and POST /rag/answer endpoint.

All tests use mocked LM Studio HTTP responses so:
  - No running LM Studio server is required.
  - Tests execute completely offline without model downloads or GPUs.
  - Test suite passes in CI or local development environments.
"""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.services.llm_service import (
    LLMConnectionError,
    LLMError,
    LLMResponseError,
    LLMService,
    LLMTimeoutError,
    reset_llm_service,
)

client = TestClient(app)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_service():
    """Reset LLMService singleton before and after each test."""
    reset_llm_service()
    yield
    reset_llm_service()


def _mock_chat_response(content: str = "Test response from local model.", model: str = "qwen2.5-vl-3b-instruct") -> Dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
    }


def _mock_retrieved_chunks() -> List[Dict[str, Any]]:
    return [
        {
            "text": "Property: Spacious 2BR Apartment in Dubai Marina\nID: EV-001\nPrice: AED 110,000",
            "score": 0.85,
            "metadata": {
                "source": "data/properties.json",
                "doc_type": "property",
                "property_id": "EV-001",
                "location": "Dubai Marina",
            },
        }
    ]


# ---------------------------------------------------------------------------
# Unit tests: LLMService
# ---------------------------------------------------------------------------

class TestLLMServiceInit:
    def test_default_initialization(self):
        svc = LLMService()
        assert svc.base_url.startswith("http")
        assert svc.model != ""
        assert svc.temperature >= 0.0
        assert svc.max_tokens > 0

    def test_custom_settings(self):
        custom = Settings(
            llm_base_url="http://custom-host:9999/v1",
            llm_model="google/gemma-4-e4b",
            llm_temperature=0.7,
            llm_max_tokens=400,
            llm_timeout=60.0,
        )
        svc = LLMService(settings=custom)
        assert svc.base_url == "http://custom-host:9999/v1"
        assert svc.model == "google/gemma-4-e4b"
        assert svc.temperature == 0.7
        assert svc.max_tokens == 400
        assert svc.timeout == 60.0


class TestLLMServiceHealth:
    def test_check_health_connected(self):
        svc = LLMService()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "data": [{"id": "qwen2.5-vl-3b-instruct"}, {"id": "google/gemma-4-e4b"}]
        }

        with patch("httpx.Client.get", return_value=mock_resp):
            health = svc.check_health()

        assert health["connected"] is True
        assert "qwen2.5-vl-3b-instruct" in health["available_models"]
        assert "google/gemma-4-e4b" in health["available_models"]
        assert health["error"] is None

    def test_check_health_disconnected(self):
        svc = LLMService()
        with patch("httpx.Client.get", side_effect=httpx.ConnectError("Connection refused")):
            health = svc.check_health()

        assert health["connected"] is False
        assert health["available_models"] == []
        assert "Cannot connect" in health["error"]

    def test_get_available_models_success(self):
        svc = LLMService()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"data": [{"id": "model-1"}, {"id": "model-2"}]}

        with patch("httpx.Client.get", return_value=mock_resp):
            models = svc.get_available_models()
        assert models == ["model-1", "model-2"]

    def test_get_available_models_raises_when_offline(self):
        svc = LLMService()
        with patch("httpx.Client.get", side_effect=httpx.ConnectError("Offline")):
            with pytest.raises(LLMConnectionError):
                svc.get_available_models()


class TestLLMPromptBuilding:
    def test_build_prompt_structure(self):
        svc = LLMService()
        chunks = _mock_retrieved_chunks()
        messages = svc.build_prompt("What apartments are for rent?", chunks)

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert "EstateVoice AI" in messages[0]["content"]
        assert "STRICTLY" in messages[1]["content"] or "strictly" in messages[1]["content"].lower()
        assert "EV-001" in messages[1]["content"]
        assert "Dubai Marina" in messages[1]["content"]

    def test_build_prompt_grounding_rules_in_system(self):
        svc = LLMService()
        messages = svc.build_prompt("Any question", [])
        system = messages[0]["content"]
        assert "Never invent" in system
        assert "sufficient information" in system


class TestLLMGeneration:
    def test_generate_chat_completion_success(self):
        svc = LLMService()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _mock_chat_response("Yes, EV-001 is available.")

        with patch("httpx.Client.post", return_value=mock_resp):
            res = svc.generate_chat_completion([{"role": "user", "content": "hi"}])

        assert res["choices"][0]["message"]["content"] == "Yes, EV-001 is available."

    def test_generate_chat_completion_connection_error(self):
        svc = LLMService()
        with patch("httpx.Client.post", side_effect=httpx.ConnectError("Refused")):
            with pytest.raises(LLMConnectionError, match="Cannot connect to LM Studio"):
                svc.generate_chat_completion([{"role": "user", "content": "hi"}])

    def test_generate_chat_completion_timeout(self):
        svc = LLMService()
        with patch("httpx.Client.post", side_effect=httpx.TimeoutException("Timed out")):
            with pytest.raises(LLMTimeoutError, match="timed out"):
                svc.generate_chat_completion([{"role": "user", "content": "hi"}])

    def test_generate_chat_completion_empty_choices(self):
        svc = LLMService()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"choices": []}

        with patch("httpx.Client.post", return_value=mock_resp):
            with pytest.raises(LLMResponseError, match="empty choices"):
                svc.generate_chat_completion([{"role": "user", "content": "hi"}])

    def test_generate_chat_completion_empty_content(self):
        svc = LLMService()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"choices": [{"message": {"content": ""}}]}

        with patch("httpx.Client.post", return_value=mock_resp):
            with pytest.raises(LLMResponseError, match="empty response content"):
                svc.generate_chat_completion([{"role": "user", "content": "hi"}])


class TestRAGAnswerGeneration:
    def test_rag_answer_with_context(self):
        svc = LLMService()
        chunks = _mock_retrieved_chunks()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _mock_chat_response("EV-001 is in Dubai Marina for AED 110,000.")

        with patch("httpx.Client.post", return_value=mock_resp):
            output = svc.generate_rag_answer("What is EV-001?", chunks)

        assert "EV-001" in output["answer"]
        assert output["retrieval_count"] == 1
        assert len(output["sources"]) == 1
        assert output["sources"][0]["property_id"] == "EV-001"

    def test_rag_answer_without_context_no_hallucination(self):
        svc = LLMService()
        output = svc.generate_rag_answer("What about property on Mars?", [])

        # Must not call LLM and must return honest insufficient info response
        assert "not find sufficient information" in output["answer"]
        assert output["retrieval_count"] == 0
        assert output["sources"] == []

    def test_rag_answer_empty_question_raises(self):
        svc = LLMService()
        with pytest.raises(ValueError, match="Question cannot be empty"):
            svc.generate_rag_answer("   ", _mock_retrieved_chunks())


# ---------------------------------------------------------------------------
# API tests: POST /rag/answer & GET /rag/llm-status
# ---------------------------------------------------------------------------

class TestRAGAnswerAPI:
    @patch("app.api.rag.collection_exists", return_value=True)
    @patch("app.api.rag.collection_count", return_value=129)
    @patch("app.api.rag.retrieve", return_value=_mock_retrieved_chunks())
    def test_rag_answer_success(self, mock_ret, mock_cnt, mock_ex):
        mock_raw = _mock_chat_response("We have EV-001 for rent in Dubai Marina.")
        with patch("app.services.llm_service.LLMService.generate_chat_completion", return_value=mock_raw):
            resp = client.post("/rag/answer", json={"question": "What 2BR apartments in Marina?"})

        assert resp.status_code == 200
        body = resp.json()
        assert "EV-001" in body["answer"]
        assert body["retrieval_count"] == 1
        assert len(body["sources"]) == 1
        assert body["sources"][0]["property_id"] == "EV-001"
        assert body["sources"][0]["doc_type"] == "property"
        assert body["model"] != ""

    def test_rag_answer_validation_error_empty_question(self):
        resp = client.post("/rag/answer", json={"question": ""})
        assert resp.status_code == 422

    def test_rag_answer_validation_error_question_too_short(self):
        resp = client.post("/rag/answer", json={"question": "ab"})
        assert resp.status_code == 422

    def test_rag_answer_validation_error_invalid_doc_type(self):
        resp = client.post("/rag/answer", json={"question": "Hello world", "doc_type": "invalid_type"})
        assert resp.status_code == 422

    @patch("app.api.rag.collection_exists", return_value=False)
    def test_rag_answer_unindexed_returns_400(self, mock_ex):
        resp = client.post("/rag/answer", json={"question": "Any 2BR apartments?"})
        assert resp.status_code == 400
        assert "not been ingested" in resp.json()["detail"]

    @patch("app.api.rag.collection_exists", return_value=True)
    @patch("app.api.rag.collection_count", return_value=129)
    @patch("app.api.rag.retrieve", return_value=_mock_retrieved_chunks())
    def test_rag_answer_llm_connection_error_returns_503(self, mock_ret, mock_cnt, mock_ex):
        with patch("app.services.llm_service.LLMService.generate_chat_completion", side_effect=LLMConnectionError("LM Studio offline")):
            resp = client.post("/rag/answer", json={"question": "Are there any villas?"})
        assert resp.status_code == 503
        assert "LM Studio" in resp.json()["detail"]

    @patch("app.api.rag.collection_exists", return_value=True)
    @patch("app.api.rag.collection_count", return_value=129)
    @patch("app.api.rag.retrieve", return_value=_mock_retrieved_chunks())
    def test_rag_answer_llm_timeout_returns_504(self, mock_ret, mock_cnt, mock_ex):
        with patch("app.services.llm_service.LLMService.generate_chat_completion", side_effect=LLMTimeoutError("Timed out")):
            resp = client.post("/rag/answer", json={"question": "Are there any villas?"})
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"]

    def test_llm_status_endpoint(self):
        mock_health = {
            "connected": True,
            "base_url": "http://127.0.0.1:1234/v1",
            "configured_model": "qwen2.5-vl-3b-instruct",
            "available_models": ["qwen2.5-vl-3b-instruct", "google/gemma-4-e4b"],
            "error": None,
        }
        with patch("app.services.llm_service.LLMService.check_health", return_value=mock_health):
            resp = client.get("/rag/llm-status")

        assert resp.status_code == 200
        body = resp.json()
        assert body["connected"] is True
        assert "qwen2.5-vl-3b-instruct" in body["available_models"]


# ---------------------------------------------------------------------------
# Regression tests: Phase 1, Phase 2, Phase 3
# ---------------------------------------------------------------------------

class TestFullSystemRegression:
    def test_health_endpoint_still_works(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_properties_list_still_works(self):
        resp = client.get("/properties")
        assert resp.status_code == 200
        assert resp.json()["total"] >= 30

    def test_property_detail_still_works(self):
        resp = client.get("/properties/EV-001")
        assert resp.status_code == 200

    def test_property_filter_still_works(self):
        resp = client.get("/properties?location=marina&transaction_type=rent")
        assert resp.status_code == 200

    def test_rag_status_still_works(self):
        resp = client.get("/rag/status")
        assert resp.status_code == 200
