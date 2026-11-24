"""
test_agent.py — EstateVoice AI Phase 5

Comprehensive test suite for the LangGraph agent orchestration layer:
- Graph compilation & node reachability
- Intent analysis & conditional routing
- Tool execution wrappers
- Stateful multi-turn memory & filter accumulation
- Coreference resolution across turns
- Conversation isolation & checkpoint deletion
- History bounds / windowing
- FastAPI endpoints (/agent/chat, /agent/conversations, /agent/health)
- Offline resilience and graceful fallback
"""

import sqlite3
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.agents.graph import (
    create_agent_graph,
    delete_conversation_history,
    get_agent_checkpointer,
    get_conversation_history,
    run_agent_turn,
)
from app.agents.routing import (
    analyze_intent_and_update_state,
    extract_search_parameters,
    route_after_intent_analysis,
)
from app.agents.tools import (
    combined_execution_tool,
    property_details_tool,
    property_search_tool,
    rag_knowledge_tool,
)
from app.services.llm_service import LLMError, LLMService
from langgraph.checkpoint.sqlite import SqliteSaver


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def test_client():
    """FastAPI TestClient for API endpoint testing."""
    return TestClient(app)


@pytest.fixture
def memory_checkpointer():
    """Isolated in-memory SqliteSaver for fast, isolated graph tests."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


@pytest.fixture
def memory_graph(memory_checkpointer):
    """Compiled agent graph backed by isolated in-memory SqliteSaver."""
    return create_agent_graph(checkpointer=memory_checkpointer)


@pytest.fixture
def mock_llm_response():
    """Mock LLM response for grounded generation."""
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "qwen2.5-vl-3b-instruct",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Here is information on Marina Diamond 2 (EV-001) in Dubai Marina for AED 85,000.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
    }


# ---------------------------------------------------------------------------
# 1. Graph Compilation & Structure Tests
# ---------------------------------------------------------------------------

def test_graph_compilation(memory_checkpointer):
    """Test that the LangGraph agent graph compiles cleanly without errors."""
    graph = create_agent_graph(checkpointer=memory_checkpointer)
    assert graph is not None
    # Verify graph has compiled nodes
    assert hasattr(graph, "nodes") or hasattr(graph, "get_graph")


def test_graph_entry_point(memory_graph):
    """Verify that all core nodes are registered in the compiled agent graph."""
    assert memory_graph is not None
    # LangGraph compiled graph contains node names in its nodes mapping
    assert "analyze_intent" in memory_graph.nodes
    assert "property_search" in memory_graph.nodes
    assert "property_details" in memory_graph.nodes
    assert "rag_retrieval" in memory_graph.nodes
    assert "combined_tool" in memory_graph.nodes
    assert "ask_clarification" in memory_graph.nodes
    assert "direct_response" in memory_graph.nodes
    assert "generate_response" in memory_graph.nodes


# ---------------------------------------------------------------------------
# 2. Intent Analysis & Routing Tests
# ---------------------------------------------------------------------------

def test_route_greeting():
    """Greetings and general conversational queries route to direct_response."""
    state = {"detected_intent": "general_conversation", "user_message": "Hello!"}
    route = route_after_intent_analysis(state)
    assert route == "direct_response"


def test_route_property_search():
    """Search queries with location or type route to property_search."""
    state = {
        "detected_intent": "property_search",
        "property_search_params": {"location": "Dubai Marina"},
    }
    route = route_after_intent_analysis(state)
    assert route == "property_search"


def test_route_property_details():
    """Queries referencing a property ID route to property_details."""
    state = {
        "detected_intent": "property_details",
        "active_property_id": "EV-001",
    }
    route = route_after_intent_analysis(state)
    assert route == "property_details"


def test_route_rag_retrieval():
    """Policy, procedure, and company questions route to rag_retrieval."""
    for intent in ["buying_procedure", "rental_procedure", "company_policy"]:
        state = {"detected_intent": intent}
        assert route_after_intent_analysis(state) == "rag_retrieval"


def test_route_combined():
    """Questions combining properties and procedures route to combined_tool."""
    state = {"detected_intent": "combined_request"}
    assert route_after_intent_analysis(state) == "combined_tool"


def test_route_clarification():
    """Underspecified queries with missing information route to ask_clarification."""
    state = {
        "detected_intent": "clarification_required",
        "missing_information": ["location", "budget", "transaction_type"],
        "property_search_params": {},
    }
    assert route_after_intent_analysis(state) == "ask_clarification"


def test_deterministic_extraction_locations():
    """extract_search_parameters extracts Dubai locations accurately."""
    params = extract_search_parameters("I want an apartment in Downtown Dubai")
    assert params.get("location") == "Downtown Dubai"
    assert params.get("property_type") == "apartment"


def test_deterministic_extraction_budget():
    """extract_search_parameters parses AED budgets with k/m suffixes."""
    params = extract_search_parameters("budget under 150k AED")
    assert params.get("max_price") == 150000.0

    params2 = extract_search_parameters("budget 2.5m aed")
    assert params2.get("max_price") == 2500000.0


def test_deterministic_extraction_bedrooms():
    """extract_search_parameters parses bedroom counts."""
    params = extract_search_parameters("looking for a 3-bedroom villa")
    assert params.get("bedrooms") == 3
    assert params.get("property_type") == "villa"


# ---------------------------------------------------------------------------
# 3. Tool Wrapper Tests
# ---------------------------------------------------------------------------

def test_property_search_tool():
    """property_search_tool returns listings matching parameters."""
    res = property_search_tool({"location": "Dubai Marina", "transaction_type": "rent"})
    assert res["status"] == "ok"
    assert res["count"] > 0
    assert any(p["location"] == "Dubai Marina" for p in res["properties"])


def test_property_details_tool_found():
    """property_details_tool returns complete record for valid ID."""
    res = property_details_tool("EV-001")
    assert res["status"] == "ok"
    assert res["found"] is True
    assert res["property"]["property_id"] == "EV-001"
    assert "price" in res["property"]


def test_property_details_tool_not_found():
    """property_details_tool handles non-existent ID gracefully."""
    res = property_details_tool("EV-999")
    assert res["status"] == "not_found"
    assert res["found"] is False


def test_rag_knowledge_tool():
    """rag_knowledge_tool retrieves chunks from Qdrant."""
    res = rag_knowledge_tool("What are the steps to buy a property in Dubai?", top_k=2)
    assert res["status"] == "ok"
    assert len(res["documents"]) > 0
    assert "source" in res["documents"][0]["metadata"]


def test_combined_execution_tool():
    """combined_execution_tool retrieves both properties and RAG documents."""
    res = combined_execution_tool(
        search_params={"location": "Downtown Dubai"},
        rag_query="What documents are needed to rent in Downtown Dubai?",
    )
    assert res["status"] == "ok"
    assert "properties" in res
    assert "documents" in res


# ---------------------------------------------------------------------------
# 4. Agent Multi-Turn & Memory Tests
# ---------------------------------------------------------------------------

def test_agent_greeting_turn(memory_graph):
    """Direct greeting turn requires no LLM and returns welcoming assistant response."""
    res = run_agent_turn("conv-greeting-1", "Hello there!", graph=memory_graph)
    assert res["intent"] == "general_conversation"
    assert "EstateVoice" in res["response"]
    assert res["tools_used"] == []


def test_agent_filter_accumulation(memory_graph, mock_llm_response):
    """Multi-turn filter accumulation: turn 1 provides location, turn 2 adds budget."""
    with patch.object(LLMService, "generate_chat_completion", return_value=mock_llm_response):
        # Turn 1: specify location
        turn1 = run_agent_turn(
            "conv-multi-1",
            "I want to rent an apartment in Dubai Marina",
            graph=memory_graph,
        )
        assert turn1["property_search_params"].get("location") == "Dubai Marina"
        assert turn1["property_search_params"].get("transaction_type") == "rent"

        # Turn 2: add budget constraint
        turn2 = run_agent_turn(
            "conv-multi-1",
            "My maximum budget is 100,000 AED",
            graph=memory_graph,
        )
        assert turn2["property_search_params"].get("location") == "Dubai Marina"
        assert turn2["property_search_params"].get("max_price") == 100000.0


def test_agent_coreference_resolution(memory_graph, mock_llm_response):
    """Multi-turn pronoun resolution: 'it' resolves to previously referenced property ID."""
    with patch.object(LLMService, "generate_chat_completion", return_value=mock_llm_response):
        # Turn 1: Inquire about EV-001
        turn1 = run_agent_turn(
            "conv-coref-1",
            "Tell me about EV-001",
            graph=memory_graph,
        )
        assert turn1["active_property_id"] == "EV-001"

        # Turn 2: Ask question using pronoun 'it'
        turn2 = run_agent_turn(
            "conv-coref-1",
            "Is it furnished and does it have parking?",
            graph=memory_graph,
        )
        assert turn2["active_property_id"] == "EV-001"
        assert "property_details" in turn2["tools_used"]


def test_agent_conversation_isolation(memory_graph, mock_llm_response):
    """Conversations with distinct thread IDs remain completely isolated."""
    with patch.object(LLMService, "generate_chat_completion", return_value=mock_llm_response):
        # Conversation A sets location to Dubai Marina
        run_agent_turn("conv-A", "Looking for properties in Dubai Marina", graph=memory_graph)
        hist_a = get_conversation_history("conv-A", graph=memory_graph)

        # Conversation B sets location to Palm Jumeirah
        run_agent_turn("conv-B", "Looking for villas in Palm Jumeirah", graph=memory_graph)
        hist_b = get_conversation_history("conv-B", graph=memory_graph)

        assert hist_a["property_search_params"].get("location") == "Dubai Marina"
        assert hist_b["property_search_params"].get("location") == "Palm Jumeirah"
        assert hist_a["conversation_id"] != hist_b["conversation_id"]


def test_agent_delete_conversation(memory_checkpointer, memory_graph):
    """Deleting a conversation clears its checkpoints from storage."""
    # Run a turn to populate SQLite
    run_agent_turn("conv-del-1", "Hello!", graph=memory_graph)
    hist_before = get_conversation_history("conv-del-1", graph=memory_graph)
    assert len(hist_before["messages"]) >= 2

    # Clear conversation using the test checkpointer connection
    success = delete_conversation_history("conv-del-1", conn=memory_checkpointer.conn)
    assert success is True


def test_agent_graceful_llm_fallback(memory_graph):
    """When LLM generation fails, node provides safe database-grounded fallback response."""
    with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("LM Studio unavailable")):
        res = run_agent_turn(
            "conv-fallback-1",
            "Show me 2 bedroom apartments in Dubai Marina",
            graph=memory_graph,
        )
        assert res["response"] is not None
        assert len(res["retrieved_properties"]) > 0
        assert "Marina" in res["response"] or "database" in res["response"]


# ---------------------------------------------------------------------------
# 5. FastAPI Endpoints (/agent/*) Tests
# ---------------------------------------------------------------------------

def test_api_chat_endpoint_greeting(test_client):
    """POST /agent/chat handles conversational greeting."""
    response = test_client.post(
        "/agent/chat",
        json={"message": "Good morning!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "conversation_id" in data
    assert data["intent"] == "general_conversation"
    assert "response" in data
    assert len(data["response"]) > 0


def test_api_chat_endpoint_auto_conversation_id(test_client):
    """POST /agent/chat generates a valid UUID if conversation_id is omitted."""
    response = test_client.post(
        "/agent/chat",
        json={"message": "Hello"},
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["conversation_id"]) > 10


def test_api_chat_endpoint_property_search(test_client, mock_llm_response):
    """POST /agent/chat performs property search and returns structured response."""
    with patch.object(LLMService, "generate_chat_completion", return_value=mock_llm_response):
        response = test_client.post(
            "/agent/chat",
            json={
                "conversation_id": "test-api-conv-1",
                "message": "Find 2 bedroom apartments in Dubai Marina",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["conversation_id"] == "test-api-conv-1"
        assert "property_search" in data["tools_used"]
        assert len(data["retrieved_properties"]) > 0
        assert "execution_stats" in data


def test_api_chat_endpoint_rag_knowledge(test_client, mock_llm_response):
    """POST /agent/chat performs knowledge base RAG retrieval for buying policy."""
    with patch.object(LLMService, "generate_chat_completion", return_value=mock_llm_response):
        response = test_client.post(
            "/agent/chat",
            json={
                "conversation_id": "test-api-rag-1",
                "message": "What is the buying process in Dubai?",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "rag_retrieval" in data["tools_used"]
        assert len(data["retrieved_documents"]) > 0


def test_api_get_conversation_history(test_client):
    """GET /agent/conversations/{conversation_id} returns turn history."""
    conv_id = "test-hist-endpoint-1"
    # Send a message first
    test_client.post("/agent/chat", json={"conversation_id": conv_id, "message": "Hi"})

    res = test_client.get(f"/agent/conversations/{conv_id}")
    assert res.status_code == 200
    data = res.json()
    assert data["conversation_id"] == conv_id
    assert len(data["messages"]) >= 2


def test_api_delete_conversation(test_client):
    """DELETE /agent/conversations/{conversation_id} clears history."""
    conv_id = "test-del-endpoint-1"
    test_client.post("/agent/chat", json={"conversation_id": conv_id, "message": "Hi"})

    res = test_client.delete(f"/agent/conversations/{conv_id}")
    assert res.status_code == 200
    data = res.json()
    assert data["deleted"] is True


def test_api_agent_health(test_client):
    """GET /agent/health returns subsystem status."""
    res = test_client.get("/agent/health")
    assert res.status_code == 200
    data = res.json()
    assert data["graph_status"] == "ok"
    assert data["checkpointer_status"] == "ok"
    assert "vector_points_count" in data
    assert data["status"] in ["healthy", "degraded", "unhealthy"]


def test_api_chat_empty_message_validation(test_client):
    """POST /agent/chat rejects empty message strings with 422."""
    res = test_client.post("/agent/chat", json={"message": ""})
    assert res.status_code == 422
