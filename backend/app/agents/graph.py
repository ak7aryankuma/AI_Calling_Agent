"""
graph.py — EstateVoice AI Phase 5

Builds and compiles the LangGraph state graph for real estate agent workflows.
Manages persistent conversation checkpoints via SQLite and provides the primary
`run_agent_turn` orchestration function.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from app.agents.nodes import (
    analyze_intent_node,
    appointment_booking_node,
    ask_clarification_node,
    combined_tool_node,
    customer_collection_node,
    direct_response_node,
    generate_response_node,
    human_escalation_node,
    property_details_node,
    property_search_node,
    rag_retrieval_node,
)
from app.agents.routing import route_after_intent_analysis
from app.agents.state import AgentState
from app.config import get_settings

logger = logging.getLogger(__name__)

# Module-level singletons
_global_db_conn: Optional[sqlite3.Connection] = None
_global_checkpointer: Optional[SqliteSaver] = None
_global_agent_graph = None


# ---------------------------------------------------------------------------
# Checkpointer & DB Management
# ---------------------------------------------------------------------------

def get_agent_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Returns an open sqlite3 connection for conversation state checkpoints.
    Ensures the parent directory exists.
    """
    global _global_db_conn

    if db_path is None:
        settings = get_settings()
        db_path = getattr(settings, "agent_db_path", "data/agent_conversations.db")

    if _global_db_conn is not None:
        return _global_db_conn

    parent_dir = os.path.dirname(os.path.abspath(db_path))
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    _global_db_conn = conn
    return conn


def get_agent_checkpointer(db_path: Optional[str] = None) -> SqliteSaver:
    """
    Returns the initialized SqliteSaver checkpointer for LangGraph state persistence.
    """
    global _global_checkpointer
    if _global_checkpointer is not None:
        return _global_checkpointer

    conn = get_agent_db_connection(db_path)
    saver = SqliteSaver(conn)
    saver.setup()
    _global_checkpointer = saver
    return saver


# ---------------------------------------------------------------------------
# Graph Construction & Compilation
# ---------------------------------------------------------------------------

def create_agent_graph(checkpointer: Optional[Any] = None):
    """
    Builds and compiles the EstateVoice AI LangGraph agent graph.

    Graph Architecture:
    1. analyze_intent (Entry point)
       -> conditional branch based on intent analysis
       -> ask_clarification -> END
       -> direct_response -> END
       -> property_search -> generate_response -> END
       -> property_details -> generate_response -> END
       -> rag_retrieval -> generate_response -> END
       -> combined_tool -> generate_response -> END
    """
    workflow = StateGraph(AgentState)

    # 1. Register Nodes
    workflow.add_node("analyze_intent", analyze_intent_node)
    workflow.add_node("property_search", property_search_node)
    workflow.add_node("property_details", property_details_node)
    workflow.add_node("rag_retrieval", rag_retrieval_node)
    workflow.add_node("combined_tool", combined_tool_node)
    workflow.add_node("ask_clarification", ask_clarification_node)
    workflow.add_node("direct_response", direct_response_node)
    workflow.add_node("generate_response", generate_response_node)
    workflow.add_node("human_escalation", human_escalation_node)
    workflow.add_node("customer_collection", customer_collection_node)
    workflow.add_node("appointment_booking", appointment_booking_node)

    # 2. Set Entry Point
    workflow.set_entry_point("analyze_intent")

    # 3. Add Conditional Routing Edges from analyze_intent
    workflow.add_conditional_edges(
        "analyze_intent",
        route_after_intent_analysis,
        {
            "ask_clarification": "ask_clarification",
            "direct_response": "direct_response",
            "property_search": "property_search",
            "property_details": "property_details",
            "rag_retrieval": "rag_retrieval",
            "combined_tool": "combined_tool",
            "human_escalation": "human_escalation",
            "customer_collection": "customer_collection",
            "appointment_booking": "appointment_booking",
        },
    )

    # 4. Add Normal Edges from Tool Nodes to Grounded Response Generation
    workflow.add_edge("property_search", "generate_response")
    workflow.add_edge("property_details", "generate_response")
    workflow.add_edge("rag_retrieval", "generate_response")
    workflow.add_edge("combined_tool", "generate_response")

    # 5. Terminal Edges
    workflow.add_edge("generate_response", END)
    workflow.add_edge("ask_clarification", END)
    workflow.add_edge("direct_response", END)
    workflow.add_edge("human_escalation", END)
    workflow.add_edge("customer_collection", END)
    workflow.add_edge("appointment_booking", END)

    # 6. Compile
    compiled = workflow.compile(checkpointer=checkpointer)
    return compiled


def get_agent_graph():
    """
    Returns the singleton compiled agent graph using persistent SQLite checkpointing.
    """
    global _global_agent_graph
    if _global_agent_graph is None:
        checkpointer = get_agent_checkpointer()
        _global_agent_graph = create_agent_graph(checkpointer=checkpointer)
    return _global_agent_graph


# ---------------------------------------------------------------------------
# Primary Conversation Execution Function
# ---------------------------------------------------------------------------

def run_agent_turn(
    conversation_id: str,
    message: str,
    graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Executes a single conversational turn through the LangGraph agent graph.

    Args:
        conversation_id: Unique identifier for the conversation thread.
        message: The latest user message string.
        graph: Optional compiled LangGraph application (defaults to singleton).

    Returns:
        Structured response dictionary containing response text, detected intent,
        sources, active property, updated search parameters, and execution telemetry.
    """
    total_start = time.perf_counter()

    if not conversation_id or not conversation_id.strip():
        raise ValueError("conversation_id must be a non-empty string.")

    conversation_id = conversation_id.strip()
    message = (message or "").strip()

    app = graph or get_agent_graph()
    thread_config = {"configurable": {"thread_id": conversation_id}}

    # 1. Fetch current persisted state for this thread (if any)
    existing_snapshot = app.get_state(thread_config)
    existing_state: Dict[str, Any] = existing_snapshot.values if existing_snapshot else {}

    # 2. Manage message history and bounded window
    settings = get_settings()
    history_limit = getattr(settings, "agent_history_limit", 10)
    max_stored_messages = history_limit * 2  # user + assistant pairs

    history_messages: List[Dict[str, str]] = list(existing_state.get("messages") or [])

    # If history exceeds bound, retain the most recent messages
    if len(history_messages) >= max_stored_messages:
        # Phase 11: Summarize conversation before trimming
        try:
            from app.services.memory_service import summarize_conversation_if_needed, init_memory_db
            init_memory_db()
            summary_threshold = getattr(settings, "memory_summary_threshold", 15)
            summarize_conversation_if_needed(
                messages=history_messages,
                conversation_id=conversation_id,
                customer_id=existing_state.get("customer_id"),
                threshold=summary_threshold,
            )
        except Exception as sum_exc:
            logger.warning(f"Error checking conversation summary: {sum_exc}")
        history_messages = history_messages[-(max_stored_messages - 1) :]

    history_messages.append({"role": "user", "content": message})

    # 3. Prepare initial state update for this turn
    turn_input = {
        "conversation_id": conversation_id,
        "user_message": message,
        "messages": history_messages,
        "property_search_params": existing_state.get("property_search_params", {}),
        "active_property_id": existing_state.get("active_property_id"),
        "customer_id": existing_state.get("customer_id"),
        "customer_profile": existing_state.get("customer_profile"),
        "consent_stage": existing_state.get("consent_stage", "not_requested"),
        "pending_confirmation": existing_state.get("pending_confirmation", False),
        "escalation_id": existing_state.get("escalation_id"),
        "escalation_status": existing_state.get("escalation_status"),
        "pending_appointment": existing_state.get("pending_appointment"),
        "appointment_id": existing_state.get("appointment_id"),
        "appointment_status": existing_state.get("appointment_status"),
        "booking_step": existing_state.get("booking_step"),
        "customer_memory": existing_state.get("customer_memory"),
        "conversation_summary": existing_state.get("conversation_summary"),
        "workflow_id": existing_state.get("workflow_id"),
        "workflow_action": existing_state.get("workflow_action"),
        "execution_stats": {},
    }

    # 4. Execute LangGraph workflow
    try:
        final_state = app.invoke(turn_input, config=thread_config)
    except Exception as exc:
        logger.exception(f"Error running agent turn for conversation {conversation_id}: {exc}")
        elapsed = time.perf_counter() - total_start
        return {
            "status": "error",
            "conversation_id": conversation_id,
            "message": message,
            "response": (
                "I apologize, but I encountered an error while processing your request. "
                "Please try again or rephrase your question."
            ),
            "intent": "error",
            "confidence": 0.0,
            "active_property_id": existing_state.get("active_property_id"),
            "property_search_params": existing_state.get("property_search_params", {}),
            "tools_used": [],
            "retrieved_properties": [],
            "retrieved_documents": [],
            "sources": [],
            "requires_followup": False,
            "error": str(exc),
            "execution_stats": {"total_turn_seconds": round(elapsed, 3)},
        }

    assistant_reply = final_state.get("assistant_response", "").strip()

    # 5. Persist assistant reply to conversation history in checkpointer
    updated_messages = list(history_messages)
    updated_messages.append({"role": "assistant", "content": assistant_reply})
    app.update_state(
        thread_config,
        {
            "messages": updated_messages,
            "customer_id": final_state.get("customer_id"),
            "customer_profile": final_state.get("customer_profile"),
            "consent_stage": final_state.get("consent_stage"),
            "pending_confirmation": final_state.get("pending_confirmation"),
            "escalation_id": final_state.get("escalation_id"),
            "escalation_status": final_state.get("escalation_status"),
            "pending_appointment": final_state.get("pending_appointment"),
            "appointment_id": final_state.get("appointment_id"),
            "appointment_status": final_state.get("appointment_status"),
            "booking_step": final_state.get("booking_step"),
            "call_ended": final_state.get("call_ended", False),
        },
    )

    total_elapsed = time.perf_counter() - total_start
    stats = dict(final_state.get("execution_stats") or {})
    stats["total_turn_seconds"] = round(total_elapsed, 3)

    return {
        "status": "ok",
        "conversation_id": conversation_id,
        "message": message,
        "response": assistant_reply,
        "intent": final_state.get("detected_intent", "unknown"),
        "confidence": final_state.get("intent_confidence", 1.0),
        "active_property_id": final_state.get("active_property_id"),
        "property_search_params": final_state.get("property_search_params", {}),
        "tools_used": final_state.get("tools_used", []),
        "retrieved_properties": final_state.get("retrieved_properties", []),
        "total_matches": final_state.get("total_matches", len(final_state.get("retrieved_properties", []))),
        "booking_step": final_state.get("booking_step"),
        "retrieved_documents": final_state.get("retrieved_documents", []),
        "sources": final_state.get("sources", []),
        "requires_followup": final_state.get("requires_followup", False),
        "error": final_state.get("error"),
        "tool_execution_details": final_state.get("tool_execution_records", []),
        "partial_failure": final_state.get("partial_failure", False),
        "customer_id": final_state.get("customer_id"),
        "customer_profile": final_state.get("customer_profile"),
        "pending_appointment": final_state.get("pending_appointment"),
        "escalation_id": final_state.get("escalation_id"),
        "escalation_status": final_state.get("escalation_status"),
        "appointment_id": final_state.get("appointment_id"),
        "appointment_status": final_state.get("appointment_status"),
        "call_ended": bool(final_state.get("call_ended", False)),
        "execution_stats": stats,
    }


# ---------------------------------------------------------------------------
# State Query & Cleanup Utilities
# ---------------------------------------------------------------------------

def get_conversation_history(
    conversation_id: str,
    graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Returns the message history and current context for a given conversation thread.
    """
    app = graph or get_agent_graph()
    thread_config = {"configurable": {"thread_id": conversation_id}}
    snapshot = app.get_state(thread_config)

    if not snapshot or not snapshot.values:
        return {
            "conversation_id": conversation_id,
            "messages": [],
            "active_property_id": None,
            "property_search_params": {},
            "total_turns": 0,
        }

    values = snapshot.values
    messages = values.get("messages", [])
    return {
        "conversation_id": conversation_id,
        "messages": messages,
        "active_property_id": values.get("active_property_id"),
        "property_search_params": values.get("property_search_params", {}),
        "total_turns": len([m for m in messages if m.get("role") == "user"]),
    }


def delete_conversation_history(
    conversation_id: str,
    db_path: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> bool:
    """
    Deletes all persistent checkpoints and writes for a given conversation thread.
    """
    try:
        if conn is None:
            # Ensure checkpointer tables exist
            _ = get_agent_checkpointer(db_path)
            target_conn = get_agent_db_connection(db_path)
        else:
            target_conn = conn
        cur = target_conn.cursor()
        cur.execute("DELETE FROM checkpoints WHERE thread_id = ?", (conversation_id,))
        cur.execute("DELETE FROM writes WHERE thread_id = ?", (conversation_id,))
        target_conn.commit()
        return True
    except Exception as exc:
        logger.error(f"Failed to delete conversation {conversation_id}: {exc}")
        return False
