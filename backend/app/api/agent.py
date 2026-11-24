"""
agent.py — EstateVoice AI Phase 5

FastAPI router exposing LangGraph agent capabilities:
- POST /agent/chat: Stateful multi-turn conversation with tool use and RAG grounding
- GET /agent/conversations/{conversation_id}: Retrieve message history for a conversation
- DELETE /agent/conversations/{conversation_id}: Clear state and memory for a conversation
- GET /agent/health: Agent subsystem health and dependency status
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, status

from app.agents.graph import (
    delete_conversation_history,
    get_agent_checkpointer,
    get_agent_graph,
    get_conversation_history,
    run_agent_turn,
)
from app.models.agent import (
    AgentChatRequest,
    AgentChatResponse,
    AgentConversationDeleteResponse,
    AgentConversationHistoryResponse,
    AgentHealthResponse,
    AgentToolsListResponse,
)
from app.agents.tool_registry import get_tool_registry
from app.rag.vector_store import collection_count, collection_exists
from app.services.llm_service import get_llm_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agent", tags=["Agent"])


@router.post(
    "/chat",
    response_model=AgentChatResponse,
    summary="Chat with the EstateVoice LangGraph Agent",
    description=(
        "Sends a user message to the stateful LangGraph agent. The agent classifies intent, "
        "executes property database searches or RAG retrieval as needed, maintains conversation "
        "memory, and generates a grounded response."
    ),
)
async def chat_with_agent(request: AgentChatRequest) -> AgentChatResponse:
    """
    Executes a single multi-turn conversation turn with the LangGraph agent.
    """
    conv_id = request.get_or_create_conversation_id()

    try:
        turn_result = run_agent_turn(
            conversation_id=conv_id,
            message=request.message,
        )
    except Exception as exc:
        logger.exception(f"Unhandled error in /agent/chat: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent workflow execution error: {str(exc)}",
        )

    return AgentChatResponse(**turn_result)


@router.get(
    "/conversations/{conversation_id}",
    response_model=AgentConversationHistoryResponse,
    summary="Get Conversation History",
    description="Retrieves the stored message history and accumulated state for a conversation thread.",
)
async def get_conversation(conversation_id: str) -> AgentConversationHistoryResponse:
    """
    Returns message history and current context for a given conversation thread ID.
    """
    if not conversation_id or not conversation_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="conversation_id parameter cannot be empty.",
        )

    history = get_conversation_history(conversation_id.strip())
    return AgentConversationHistoryResponse(**history)


@router.delete(
    "/conversations/{conversation_id}",
    response_model=AgentConversationDeleteResponse,
    summary="Clear Conversation History",
    description="Deletes all stored checkpoints and state for a conversation thread.",
)
async def delete_conversation(conversation_id: str) -> AgentConversationDeleteResponse:
    """
    Clears all state and checkpoints for a given conversation thread ID.
    """
    if not conversation_id or not conversation_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="conversation_id parameter cannot be empty.",
        )

    clean_id = conversation_id.strip()
    success = delete_conversation_history(clean_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to clear conversation history for '{clean_id}'.",
        )

    return AgentConversationDeleteResponse(
        conversation_id=clean_id,
        deleted=True,
        message=f"Conversation '{clean_id}' successfully deleted.",
    )


@router.get(
    "/health",
    response_model=AgentHealthResponse,
    summary="Agent Subsystem Health Check",
    description="Checks the health of LangGraph workflow, SQLite checkpointer, local LLM, and Qdrant vector store.",
)
async def agent_health() -> AgentHealthResponse:
    """
    Performs readiness check for all components powering the agent workflow.
    """
    # 1. Graph readiness
    try:
        _ = get_agent_graph()
        graph_status = "ok"
    except Exception as exc:
        graph_status = f"error: {exc}"

    # 2. Checkpointer readiness
    try:
        _ = get_agent_checkpointer()
        checkpointer_status = "ok"
    except Exception as exc:
        checkpointer_status = f"error: {exc}"

    # 3. Vector store readiness
    try:
        v_exists = collection_exists()
        v_count = collection_count() if v_exists else 0
        vector_status = "ok" if v_exists else "collection_not_found"
    except Exception as exc:
        vector_status = f"error: {exc}"
        v_count = 0

    # 4. LLM service readiness
    llm = get_llm_service()
    llm_health = llm.check_health()
    llm_status = "ok" if llm_health.get("status") == "healthy" else "offline"
    llm_model = llm_health.get("model") or "unknown"

    # Overall status
    if graph_status == "ok" and checkpointer_status == "ok" and vector_status == "ok" and llm_status == "ok":
        overall_status = "healthy"
    elif graph_status == "ok" and checkpointer_status == "ok":
        overall_status = "degraded"
    else:
        overall_status = "unhealthy"

    return AgentHealthResponse(
        status=overall_status,
        graph_status=graph_status,
        checkpointer_status=checkpointer_status,
        llm_status=llm_status,
        llm_model=llm_model,
        vector_store_status=vector_status,
        vector_points_count=v_count,
    )


@router.get(
    "/tools",
    response_model=AgentToolsListResponse,
    summary="List Registered Agent Tools",
    description="Returns read-only metadata and schema definitions for all available agent tools.",
)
async def list_agent_tools() -> AgentToolsListResponse:
    """
    Returns registered tool definitions, descriptions, input schemas, and execution constraints.
    """
    reg = get_tool_registry()
    tools_data = reg.list_tools()
    return AgentToolsListResponse(
        total_tools=len(tools_data),
        tools=tools_data,
    )
