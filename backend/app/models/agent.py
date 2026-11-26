"""
agent.py — EstateVoice AI Phase 5

Pydantic models for LangGraph agent chat requests, responses, conversation history,
and agent system health.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentChatRequest(BaseModel):
    """
    Incoming request schema for an agent conversational turn.
    """

    message: str = Field(
        ...,
        min_length=1,
        description="The user's real estate question, requirement, or conversational message.",
        examples=["I am looking for a 2 bedroom apartment to rent in Dubai Marina under 150k AED."],
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional unique identifier for the conversation thread. If omitted, a new UUID is generated.",
        examples=["user-conv-12345"],
    )

    def get_or_create_conversation_id(self) -> str:
        """Returns the conversation_id if present, else creates a new UUID4 string."""
        if self.conversation_id and self.conversation_id.strip():
            return self.conversation_id.strip()
        return str(uuid.uuid4())


class AgentChatResponse(BaseModel):
    """
    Structured response schema returned by the LangGraph agent workflow.
    """

    conversation_id: str = Field(..., description="The conversation thread ID.")
    message: str = Field(..., description="The original user input.")
    response: str = Field(..., description="The assistant's grounded response.")
    intent: str = Field(..., description="Detected intent category.")
    confidence: float = Field(..., description="Confidence score for the detected intent (0.0 to 1.0).")
    active_property_id: Optional[str] = Field(
        default=None,
        description="Property ID currently in focus for multi-turn coreference resolution.",
    )
    property_search_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Accumulated search filters across conversation turns.",
    )
    tools_used: List[str] = Field(
        default_factory=list,
        description="List of tool identifiers executed during this turn.",
    )
    retrieved_properties: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Property listings retrieved from the property database.",
    )
    retrieved_documents: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Knowledge base document chunks retrieved via RAG.",
    )
    sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Formatted source references backing the assistant response.",
    )
    requires_followup: bool = Field(
        default=False,
        description="Indicates whether the agent is requesting clarifying information from the user.",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error details if a non-fatal failure occurred during execution.",
    )
    execution_stats: Dict[str, Any] = Field(
        default_factory=dict,
        description="Telemetry containing latency breakdown in seconds.",
    )
    tool_execution_details: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Detailed record for each tool called during this turn (status, duration, retries).",
    )
    partial_failure: bool = Field(
        default=False,
        description="Whether one or more tools in a multi-tool plan failed.",
    )
    customer_id: Optional[str] = Field(
        default=None,
        description="Linked customer profile ID if identified or registered.",
    )
    escalation_id: Optional[str] = Field(
        default=None,
        description="Logged human escalation ticket ID if escalation was triggered.",
    )
    escalation_status: Optional[str] = Field(
        default=None,
        description="Status of human escalation ticket (e.g. pending).",
    )
    appointment_id: Optional[str] = Field(
        default=None,
        description="Appointment ID if a booking was created or referenced.",
    )
    appointment_status: Optional[str] = Field(
        default=None,
        description="Status of the appointment (e.g. confirmed, cancelled).",
    )


class AgentToolInfo(BaseModel):
    """Metadata describing a registered agent tool."""

    name: str
    description: str
    is_read_only: bool = True
    is_enabled: bool = True
    timeout_seconds: float = 10.0
    max_retries: int = 2
    input_schema: Dict[str, Any] = Field(default_factory=dict)


class AgentToolsListResponse(BaseModel):
    """Response containing registered tools available to the agent."""

    total_tools: int
    tools: List[AgentToolInfo]


class AgentConversationHistoryResponse(BaseModel):
    """
    Message history and session state for a persistent conversation thread.
    """

    conversation_id: str
    messages: List[Dict[str, str]]
    active_property_id: Optional[str] = None
    property_search_params: Dict[str, Any] = Field(default_factory=dict)
    total_turns: int = 0


class AgentConversationDeleteResponse(BaseModel):
    """
    Confirmation schema when a conversation thread is cleared.
    """

    conversation_id: str
    deleted: bool
    message: str


class AgentHealthResponse(BaseModel):
    """
    Health and readiness diagnostics for the LangGraph agent subsystem.
    """

    status: str = Field(..., description="Overall status: healthy, degraded, or unhealthy.")
    graph_status: str
    checkpointer_status: str
    llm_status: str
    llm_model: str
    vector_store_status: str
    vector_points_count: int


# ---------------------------------------------------------------------------
# Structured Intent & Slot Validation (Phase 14.4)
# ---------------------------------------------------------------------------

class IntentSlots(BaseModel):
    """Validated slots extracted from user conversation."""
    location: Optional[str] = None
    property_type: Optional[str] = None
    transaction_type: Optional[str] = None
    bedrooms: Optional[int] = Field(default=None, ge=0, le=15)
    min_budget: Optional[float] = Field(default=None, ge=0)
    max_budget: Optional[float] = Field(default=None, ge=0)
    furnished: Optional[bool] = None
    property_id: Optional[str] = None
    name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    appointment_date: Optional[str] = None
    appointment_time: Optional[str] = None
    consent: Optional[bool] = None


class StructuredIntentResult(BaseModel):
    """Pydantic validated structured intent extraction from LLM or deterministic rules."""
    intent: str
    slots: IntentSlots = Field(default_factory=IntentSlots)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    knowledge_query: Optional[str] = None
    missing_information: List[str] = Field(default_factory=list)
    entities: Dict[str, Any] = Field(default_factory=dict)
    missing_slots: List[str] = Field(default_factory=list)
    requires_confirmation: bool = False

