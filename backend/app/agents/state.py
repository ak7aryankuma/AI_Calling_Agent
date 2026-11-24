"""
state.py — EstateVoice AI Phase 6

Defines the LangGraph AgentState structure for tracking conversation turns,
extracted property search parameters, retrieved records, active references,
tool plans, tool execution telemetry, and generated responses.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """
    State schema passed between nodes in the EstateVoice AI LangGraph workflow.
    """

    # Identifiers & inputs
    conversation_id: str
    user_message: str

    # Bounded conversation memory (list of {"role": "user"|"assistant", "content": str})
    messages: List[Dict[str, str]]

    # Intent & Structured Tool Planning (Phase 6)
    detected_intent: str
    intent_confidence: float
    missing_information: List[str]
    tool_plan: List[Dict[str, Any]]
    requires_tools: bool
    requires_clarification: bool
    clarification_prompt: Optional[str]
    out_of_market: bool
    out_of_market_location: Optional[str]

    # Accumulated property search filters across turns
    property_search_params: Dict[str, Any]

    # Currently focused property ID (e.g. "EV-001") for multi-turn coreference resolution ("it", "this villa")
    active_property_id: Optional[str]

    # Tool execution results & telemetry (Phase 6)
    retrieved_properties: List[Dict[str, Any]]
    total_matches: Optional[int]
    total_properties_found: Optional[int]
    retrieved_documents: List[Dict[str, Any]]
    tool_results: Dict[str, Any]
    tools_used: List[str]
    tool_execution_records: List[Dict[str, Any]]
    partial_failure: bool
    failure_explanation: Optional[str]
    sources: List[Dict[str, Any]]

    # Final outputs & signals
    assistant_response: str
    requires_followup: bool
    error: Optional[str]

    # Execution telemetry (latencies, routing details)
    execution_stats: Dict[str, Any]

    # Phase 7: Customer & Lead Management
    customer_id: Optional[str]
    customer_profile: Optional[Dict[str, Any]]
    consent_stage: Optional[str]  # "not_requested", "requested", "granted", "declined", "withdrawn"
    pending_confirmation: Optional[bool]
    collection_step: Optional[str]  # "intent", "location", "property_type", "budget", "bedrooms", "contact", "consent"
    escalation_id: Optional[str]
    escalation_status: Optional[str]

    # Phase 8: Appointment & Email Automation
    pending_appointment: Optional[Dict[str, Any]]
    appointment_id: Optional[str]
    appointment_status: Optional[str]
    booking_step: Optional[str]  # "collect_name", "collect_phone", "collect_email", "collect_property", "collect_date", "collect_time", "confirm", "done"
    call_ended: Optional[bool]

    # Phase 11: Long-Term Memory & Workflow Automation
    customer_memory: Optional[Dict[str, Any]]
    conversation_summary: Optional[str]
    workflow_id: Optional[str]
    workflow_action: Optional[str]

    # Phase 14.4: Grounding & Evidence Gate
    unsupported_evidence: Optional[bool]
    abstention_response: Optional[str]
    requires_legal_disclaimer: Optional[bool]
