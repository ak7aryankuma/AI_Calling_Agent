"""
nodes.py — EstateVoice AI Phase 6

Node definitions for the LangGraph workflow, upgraded with:
- Intelligent structured tool planning and parameter extraction.
- Validated tool execution via tool_executor with retry and timeout protection.
- Out-of-market handling and graceful degradation for partial failures.
- Detailed telemetry recording for each tool execution.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional

from app.agents.prompts import AGENT_SYSTEM_PROMPT
from app.agents.routing import (
    analyze_intent_and_update_state,
    extract_customer_entities,
    extract_search_parameters,
    has_explicit_search_constraint_tokens,
)
from app.services.property_service import filter_properties_by_constraints
from app.agents.state import AgentState
from app.agents.tool_executor import execute_single_tool, execute_tool_plan
from app.agents.tool_selector import select_tool_plan, update_search_filters
from app.agents.tools import (
    create_human_escalation_tool,
    get_customer_profile_tool,
    qualify_lead_tool,
    update_customer_profile_tool,
)
from app.services.appointment_service import (
    cancel_appointment,
    check_availability,
    confirm_appointment,
    create_appointment,
    generate_confirmation_email,
    get_appointment_by_id,
    get_appointments_by_conversation,
    parse_appointment_datetime,
    reschedule_appointment,
)
from app.models.appointment import AppointmentCreate
from app.services.customer_service import anonymize_customer, mask_pii
from app.services.llm_service import LLMError, LLMService, get_llm_service
from app.rag.evidence_gate import (
    EvidenceStatus,
    StructuredEvidence,
    classify_regulatory_query,
    ensure_legal_disclaimer,
    evaluate_evidence_gate,
    is_legal_or_tenancy_query,
    validate_answer_against_evidence,
    verify_knowledge_evidence,
    verify_property_evidence,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Node 1: Intent Analysis & Tool Planning
# ---------------------------------------------------------------------------

def analyze_intent_node(state: AgentState) -> Dict[str, Any]:
    """
    Analyzes user message, extracts parameters, merges multi-turn filters,
    and resolves active property references using the intelligent ToolSelector.
    """
    start_time = time.perf_counter()
    user_message = state.get("user_message", "")
    existing_params = state.get("property_search_params", {})
    active_prop_id = state.get("active_property_id")
    messages = state.get("messages", [])

    # Check for active conversational consent or confirmation state
    pending_conf = state.get("pending_confirmation", False)
    consent_stage = state.get("consent_stage", "not_requested")
    booking_step = state.get("booking_step")
    lower = user_message.lower().strip()

    is_conf_response = pending_conf and (
        lower in ("yes", "yep", "yeah", "correct", "looks good", "confirm", "proceed", "that is correct", "yes please", "sure")
        or "correct" in lower
        or "confirm" in lower
    )
    is_consent_response = (consent_stage == "requested") and (
        lower in ("yes", "i consent", "i agree", "sure", "proceed", "okay", "ok", "no", "i decline", "skip")
        or "consent" in lower
        or "agree" in lower
    )

    if is_conf_response or is_consent_response:
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["intent_analysis_seconds"] = round(elapsed, 3)
        return {
            "detected_intent": "customer_collection",
            "intent_confidence": 0.99,
            "requires_tools": False,
            "requires_clarification": False,
            "clarification_prompt": None,
            "out_of_market": False,
            "out_of_market_location": None,
            "tool_plan": [],
            "property_search_params": existing_params,
            "active_property_id": active_prop_id,
            "missing_information": [],
            "execution_stats": stats,
        }

    # Phase 8: Active booking context — check if user is refining search criteria first
    search_adjustment = extract_search_parameters(user_message)
    is_search_query = bool(
        search_adjustment
        and any(k in search_adjustment for k in ["max_price", "min_price", "location", "bedrooms", "bathrooms", "property_type", "transaction_type", "furnished", "availability_status"])
    )
    if is_search_query and booking_step in ("select_property", "ask_viewing"):
        booking_step = ""

    # Route active booking replies to appointment_booking node
    if booking_step and booking_step not in ("done", ""):
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["intent_analysis_seconds"] = round(elapsed, 3)
        return {
            "detected_intent": "appointment_booking",
            "intent_confidence": 0.99,
            "requires_tools": True,
            "requires_clarification": False,
            "clarification_prompt": None,
            "out_of_market": False,
            "out_of_market_location": None,
            "tool_plan": [],
            "property_search_params": existing_params,
            "active_property_id": active_prop_id,
            "missing_information": [],
            "execution_stats": stats,
        }

    retrieved_props = state.get("retrieved_properties") or []

    # 1. Select structured tool plan
    tool_plan_obj = select_tool_plan(
        user_message=user_message,
        existing_search_params=existing_params,
        active_property_id=active_prop_id,
        retrieved_properties=retrieved_props,
    )

    # 2. Extract and merge search parameters across multi-turn (deterministic extraction is authoritative)
    # Preserve existing params intact on single-property detail/pronoun follow-ups ("Is it furnished?")
    if tool_plan_obj.intent == "property_details":
        updated_search_params = dict(existing_params or {})
    else:
        updated_search_params = update_search_filters(user_message, existing_params)
        for proposal in tool_plan_obj.tool_plan:
            if proposal.tool_name == "property_search" and isinstance(proposal.parameters, dict):
                for k, v in proposal.parameters.items():
                    if v is not None and v != "" and k not in updated_search_params and k != "limit":
                        updated_search_params[k] = v

    # 3. Resolve active property ID from tool plan or conversational selection
    target_prop_id = None if tool_plan_obj.intent == "property_search" else active_prop_id
    for proposal in tool_plan_obj.tool_plan:
        if proposal.tool_name == "property_details":
            target_prop_id = proposal.parameters.get("property_id") or active_prop_id

    if not target_prop_id and retrieved_props and tool_plan_obj.intent != "property_search":
        from app.agents.routing import resolve_property_from_selection
        resolved = resolve_property_from_selection(user_message, retrieved_props)
        if resolved:
            target_prop_id = (resolved.get("property_id") or "").upper()

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["intent_analysis_seconds"] = round(elapsed, 3)

    # Phase 14.4: Check evidence gate early
    gate_decision = evaluate_evidence_gate(
        user_message=user_message,
        intent=tool_plan_obj.intent,
        property_id=target_prop_id,
        retrieved_chunks=None,
    )
    reg_info = classify_regulatory_query(user_message)
    out_of_market = tool_plan_obj.out_of_market
    clarification_prompt = tool_plan_obj.clarification_prompt
    unsupported_ev = False
    abstention_text = None
    requires_legal = bool(
        gate_decision.requires_legal_disclaimer
        or reg_info["requires_disclaimer"]
        or reg_info["is_regulatory"]
    )

    if gate_decision.status == EvidenceStatus.UNSUPPORTED and gate_decision.abstention_response:
        if gate_decision.target_type == "property" and "outside" in gate_decision.reason.lower():
            out_of_market = True
            clarification_prompt = gate_decision.abstention_response
        else:
            unsupported_ev = True
            abstention_text = ensure_legal_disclaimer(gate_decision.abstention_response, requires_legal)

    ret = {
        "detected_intent": tool_plan_obj.intent,
        "intent_confidence": 0.95,
        "requires_tools": tool_plan_obj.requires_tools and not unsupported_ev,
        "requires_clarification": tool_plan_obj.requires_clarification and not reg_info["is_regulatory"],
        "clarification_prompt": clarification_prompt,
        "out_of_market": out_of_market,
        "out_of_market_location": tool_plan_obj.out_of_market_location,
        "tool_plan": [p.model_dump() for p in tool_plan_obj.tool_plan],
        "property_search_params": updated_search_params,
        "active_property_id": target_prop_id,
        "missing_information": ["location", "property_type", "budget"] if (tool_plan_obj.requires_clarification and not reg_info["is_regulatory"]) else [],
        "execution_stats": stats,
    }
    ret["unsupported_evidence"] = unsupported_ev
    ret["abstention_response"] = abstention_text if unsupported_ev else None
    ret["requires_legal_disclaimer"] = requires_legal
    return ret


# ---------------------------------------------------------------------------
# Node 2: Property Search
# ---------------------------------------------------------------------------

def property_search_node(state: AgentState) -> Dict[str, Any]:
    """
    Executes structured property search using validated tool execution and
    enforces authoritative deterministic constraint filtering on results.
    """
    start_time = time.perf_counter()
    params = dict(state.get("property_search_params") or {})
    user_msg = state.get("user_message", "")

    has_any_filter = any(
        params.get(k) is not None and params.get(k) != ""
        for k in ("location", "property_type", "bedrooms", "bathrooms", "min_price", "max_price", "transaction_type", "furnished", "availability_status")
    )
    exec_records = list(state.get("tool_execution_records") or [])
    tool_results = dict(state.get("tool_results") or {})
    tools_used = list(state.get("tools_used") or [])
    if "property_search" not in tools_used:
        tools_used.append("property_search")

    # Never fall back to returning unfiltered mixed catalog when user expressed constraint tokens that yielded empty params
    if not has_any_filter and has_explicit_search_constraint_tokens(user_msg):
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["property_search_seconds"] = round(elapsed, 3)
        tool_results["property_search"] = {"status": "ok", "total_matches": 0, "count": 0, "properties": [], "applied_filters": {}}
        return {
            "retrieved_properties": [],
            "total_matches": 0,
            "total_properties_found": 0,
            "tools_used": tools_used,
            "tool_results": tool_results,
            "tool_execution_records": exec_records,
            "active_property_id": None,
            "execution_stats": stats,
        }

    record = execute_single_tool("property_search", params)
    exec_records.append(record.model_dump())

    properties = []
    active_id = None

    total_matches = 0
    if record.status in ("success", "retried") and record.result:
        res = record.result
        raw_props = res.get("properties", [])
        # Authoritative post-tool deterministic filtering guarantee
        properties = filter_properties_by_constraints(raw_props, params)
        raw_total = res.get("total_matches", len(properties))
        total_matches = len(properties) if len(properties) != len(raw_props) else raw_total
        res["properties"] = properties
        res["count"] = len(properties)
        res["total_matches"] = total_matches
        tool_results["property_search"] = res
        if len(properties) == 1:
            active_id = properties[0].get("property_id")
    else:
        logger.error(f"Property search tool execution failed: {record.error}")
        tool_results["property_search"] = {"status": "failed", "error": record.error, "properties": []}

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["property_search_seconds"] = round(elapsed, 3)

    return {
        "retrieved_properties": properties,
        "total_matches": total_matches,
        "total_properties_found": total_matches,
        "tools_used": tools_used,
        "tool_results": tool_results,
        "tool_execution_records": exec_records,
        "active_property_id": active_id,
        "execution_stats": stats,
    }


# ---------------------------------------------------------------------------
# Node 3: Property Details
# ---------------------------------------------------------------------------

def property_details_node(state: AgentState) -> Dict[str, Any]:
    """
    Retrieves full details for a specific property ID via validated tool executor.
    Guarded by Phase 14.4 deterministic evidence verification.
    """
    start_time = time.perf_counter()
    prop_id = state.get("active_property_id", "")
    user_msg = state.get("user_message", "")

    # Phase 14.4: Check property evidence validity
    prop_ver = verify_property_evidence(user_msg, property_id=prop_id)
    if prop_ver.status == EvidenceStatus.UNSUPPORTED and prop_ver.abstention_response:
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["property_details_seconds"] = round(elapsed, 3)
        return {
            "assistant_response": prop_ver.abstention_response,
            "retrieved_properties": [],
            "tools_used": ["property_details"],
            "tool_results": {"property_details": {"found": False, "status": "unsupported"}},
            "tool_execution_records": [],
            "execution_stats": stats,
            "unsupported_evidence": True,
            "abstention_response": prop_ver.abstention_response,
            "requires_followup": False,
            "sources": [],
        }

    record = execute_single_tool("property_details", {"property_id": prop_id})
    exec_records = list(state.get("tool_execution_records") or [])
    exec_records.append(record.model_dump())

    properties = []
    tool_results = dict(state.get("tool_results") or {})
    tools_used = list(state.get("tools_used") or [])
    if "property_details" not in tools_used:
        tools_used.append("property_details")

    if record.status in ("success", "retried") and record.result:
        res = record.result
        tool_results["property_details"] = res
        if res.get("found") and res.get("property"):
            properties = [res["property"]]
    else:
        tool_results["property_details"] = {"status": "failed", "error": record.error, "found": False}

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["property_details_seconds"] = round(elapsed, 3)

    return {
        "retrieved_properties": properties,
        "tools_used": tools_used,
        "tool_results": tool_results,
        "tool_execution_records": exec_records,
        "execution_stats": stats,
    }


# ---------------------------------------------------------------------------
# Node 4: RAG Knowledge Retrieval
# ---------------------------------------------------------------------------

def rag_retrieval_node(state: AgentState) -> Dict[str, Any]:
    """
    Queries company knowledge base via validated RAG tool executor.
    Guarded by Phase 14.4 / 14.9 evidence threshold and regulatory safety verification.
    """
    start_time = time.perf_counter()
    query = state.get("user_message", "")

    record = execute_single_tool("rag_knowledge", {"query": query, "top_k": 5})
    exec_records = list(state.get("tool_execution_records") or [])
    exec_records.append(record.model_dump())

    documents = []
    tool_results = dict(state.get("tool_results") or {})
    tools_used = list(state.get("tools_used") or [])
    if "rag_retrieval" not in tools_used:
        tools_used.append("rag_retrieval")

    if record.status in ("success", "retried") and record.result:
        res = record.result
        tool_results["rag_knowledge"] = res
        documents = res.get("chunks") or res.get("documents") or []
    else:
        tool_results["rag_knowledge"] = {"status": "failed", "error": record.error, "chunks": []}

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["rag_retrieval_seconds"] = round(elapsed, 3)

    # Phase 14.4 / 14.9: Verify knowledge evidence sufficiency & legal premises
    know_ver = verify_knowledge_evidence(query, documents)
    reg_info = classify_regulatory_query(query)
    req_disc = bool(know_ver.requires_legal_disclaimer or reg_info["requires_disclaimer"])
    ret_dict: Dict[str, Any] = {
        "retrieved_documents": documents,
        "tools_used": tools_used,
        "tool_results": tool_results,
        "tool_execution_records": exec_records,
        "execution_stats": stats,
        "requires_legal_disclaimer": req_disc,
    }
    if know_ver.status == EvidenceStatus.UNSUPPORTED and know_ver.abstention_response:
        ret_dict["unsupported_evidence"] = True
        ret_dict["abstention_response"] = ensure_legal_disclaimer(know_ver.abstention_response, req_disc)
        ret_dict["assistant_response"] = ret_dict["abstention_response"]
        ret_dict["requires_followup"] = False

    return ret_dict


# ---------------------------------------------------------------------------
# Node 5: Combined Tool Execution
# ---------------------------------------------------------------------------

def combined_tool_node(state: AgentState) -> Dict[str, Any]:
    """
    Executes simultaneous property search and knowledge retrieval with partial-failure handling.
    """
    start_time = time.perf_counter()
    search_params = state.get("property_search_params", {})
    user_msg = state.get("user_message", "")

    record = execute_single_tool(
        "combined_retrieval",
        {
            "search_params": search_params,
            "knowledge_query": user_msg,
            "limit_properties": 3,
            "rag_top_k": 5,
        },
    )
    exec_records = list(state.get("tool_execution_records") or [])
    exec_records.append(record.model_dump())

    properties = []
    documents = []
    tool_results = dict(state.get("tool_results") or {})
    tools_used = list(state.get("tools_used") or [])
    if "combined_tool" not in tools_used:
        tools_used.append("combined_tool")

    active_id = state.get("active_property_id")

    if record.status in ("success", "retried") and record.result:
        res = record.result
        tool_results["combined_tool"] = res
        properties = filter_properties_by_constraints(res.get("properties", []), search_params)
        documents = res.get("knowledge_chunks") or res.get("documents") or []
        active_id = properties[0].get("property_id") if len(properties) == 1 else None
    else:
        tool_results["combined_tool"] = {"status": "failed", "error": record.error}
        active_id = None

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["combined_tool_seconds"] = round(elapsed, 3)

    return {
        "retrieved_properties": properties,
        "retrieved_documents": documents,
        "tools_used": tools_used,
        "tool_results": tool_results,
        "tool_execution_records": exec_records,
        "active_property_id": active_id,
        "execution_stats": stats,
    }


# ---------------------------------------------------------------------------
# Node 6: Ask Clarification
# ---------------------------------------------------------------------------

def _handle_cross_intent_regulatory_override(state: AgentState) -> Dict[str, Any]:
    """
    Executes regulatory RAG verification and response generation independently
    when a regulatory/legal question enters a non-RAG route (e.g. clarification or direct response).
    """
    rag_res = rag_retrieval_node(state)
    merged_state = {
        **state,
        **rag_res,
        "retrieved_properties": [],
    }
    if merged_state.get("unsupported_evidence") and merged_state.get("assistant_response"):
        return {
            "assistant_response": merged_state["assistant_response"],
            "requires_followup": False,
            "call_ended": False,
            "tools_used": merged_state.get("tools_used", []),
            "sources": [],
            "requires_legal_disclaimer": merged_state.get("requires_legal_disclaimer", True),
        }
    return generate_response_node(merged_state)


def ask_clarification_node(state: AgentState) -> Dict[str, Any]:
    """
    Generates clarifying follow-up question when request is underspecified.
    Guarded so regulatory/legal questions are never swallowed by property clarification.
    """
    user_msg = state.get("user_message", "")
    if classify_regulatory_query(user_msg)["is_regulatory"]:
        return _handle_cross_intent_regulatory_override(state)

    prompt = state.get("clarification_prompt")
    if not prompt:
        params = state.get("property_search_params", {}) or {}
        profile = state.get("customer_profile", {}) or {}

        # Priority order: Intent -> Location -> Property Type -> Budget -> Bedrooms
        if not params.get("transaction_type") and not profile.get("intent"):
            prompt = "Are you looking to buy or rent a property in Dubai today?"
        elif not params.get("location") and not profile.get("preferred_location"):
            prompt = "Which location or community in Dubai do you prefer, such as Dubai Marina, Downtown Dubai, or Palm Jumeirah?"
        elif not params.get("property_type") and not profile.get("property_type"):
            prompt = "What type of property are you interested in — an apartment, villa, or townhouse?"
        elif not params.get("max_price") and not profile.get("max_budget"):
            prompt = "What is your target budget or maximum price in AED?"
        elif params.get("bedrooms") is None and profile.get("bedrooms") is None:
            prompt = "How many bedrooms are you looking for?"
        else:
            prompt = "Could you please clarify your preferred location, property type, or budget in AED?"

    tools_used = list(state.get("tools_used") or [])
    tools_used.append("clarification")

    return {
        "assistant_response": prompt,
        "requires_followup": True,
        "tools_used": tools_used,
        "sources": [],
    }


# ---------------------------------------------------------------------------
# Node 7: Direct Conversational Response
# ---------------------------------------------------------------------------

def direct_response_node(state: AgentState) -> Dict[str, Any]:
    """
    Handles greetings, capabilities, out-of-market inquiries, and general conversation.
    Supports conversational phone-call controls: repeat, speak slower, and end call.
    Protected by Phase 14.9 cross-intent regulatory safety override.
    """
    raw_user_msg = state.get("user_message", "")
    reg_info = classify_regulatory_query(raw_user_msg)
    req_disclaimer = bool(reg_info["requires_disclaimer"] or state.get("requires_legal_disclaimer"))

    # 0. Unsupported evidence abstention (Phase 14.4 / 14.9)
    if state.get("unsupported_evidence") and state.get("abstention_response"):
        reply = ensure_legal_disclaimer(state["abstention_response"], req_disclaimer)
        return {
            "assistant_response": reply,
            "requires_followup": False,
            "call_ended": False,
            "tools_used": [],
            "sources": [],
        }

    if state.get("detected_intent") == "unsupported_request":
        reply = state.get("abstention_response") or (
            "I checked our verified guidelines, and I cannot verify or fulfill that request. "
            "EstateVoice AI assists exclusively with verified residential real estate listings, standard rental and purchase procedures, and regulatory guidance in Dubai."
        )
        reply = ensure_legal_disclaimer(reply, req_disclaimer)
        return {
            "assistant_response": reply,
            "requires_followup": False,
            "call_ended": False,
            "tools_used": [],
            "sources": [],
        }

    # 1. Out-of-market location handling
    if state.get("out_of_market"):
        reply = state.get("clarification_prompt") or (
            "EstateVoice Realty operates exclusively within Dubai, UAE. "
            "We currently do not hold property listings outside of Dubai."
        )
        return {
            "assistant_response": reply,
            "requires_followup": False,
            "call_ended": False,
            "tools_used": [],
            "sources": [],
        }

    # 1.5 Cross-intent guard (Phase 14.9): never return greeting or exit for regulatory inquiries
    if reg_info["is_regulatory"]:
        return _handle_cross_intent_regulatory_override(state)

    # 2. General greetings and capabilities
    msg_lower = raw_user_msg.strip().lower()
    call_ended = False

    # Extract customer entities (e.g. name, phone, etc.) if introduced in greeting
    from app.services.contact_extractor import extract_customer_entities
    entities = extract_customer_entities(raw_user_msg)
    profile = dict(state.get("customer_profile") or {})
    if entities:
        profile.update({k: v for k, v in entities.items() if v is not None})
        if entities.get("full_name"):
            profile["name"] = entities["full_name"]

    # Repeat request
    if any(w in msg_lower for w in ["repeat that", "what did you say", "say that again", "could you repeat", "pardon"]):
        messages = state.get("messages", [])
        last_asst = ""
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                last_asst = m["content"].strip()
                break
        if last_asst:
            reply = f"I said: {last_asst}\n\nWould you like me to clarify anything further?"
        else:
            reply = "I said: Welcome to EstateVoice Realty! Are you looking to buy or rent a property in Dubai today?"
    # Speak slower request
    elif any(w in msg_lower for w in ["speak slower", "speak more slowly", "talk slower", "slow down", "too fast"]):
        reply = "Certainly. I will speak more slowly and clearly for you. Are you looking to buy or rent a property in Dubai?"
    # End call / goodbye (strict phrase match — avoids overriding substantive topics)
    elif (
        any(w in msg_lower for w in ["end call", "hang up", "end the call", "disconnect the call", "disconnect call", "that's all", "that is all"])
        or re.search(r"\b(bye|goodbye)\b", msg_lower)
        or msg_lower.strip("!?. ") == "disconnect"
    ):
        reply = "Thank you for contacting EstateVoice Realty! Have a wonderful day. Goodbye!"
        call_ended = True
    elif any(w in msg_lower for w in ["who are you", "what can you do", "help"]):
        reply = (
            "Hello! I am EstateVoice AI, your real estate assistant for EstateVoice Realty. "
            "I can help you search properties in Dubai (apartments, villas, townhouses), "
            "check property details and pricing, explain buying and rental procedures, "
            "and schedule viewing appointments. Are you looking to buy or rent a property today?"
        )
    elif any(w in msg_lower for w in ["thank", "thanks"]):
        reply = "You're very welcome! Would you like more information about our properties, or shall we arrange a viewing?"
    else:
        # Natural proactive greeting with opening question, acknowledging user name if provided
        name_greet = f" {profile.get('name')}" if profile.get("name") else ""
        reply = (
            f"Hello{name_greet}! Welcome to EstateVoice Realty. Are you looking to buy or rent a property in Dubai today?"
        )

    ret = {
        "assistant_response": reply,
        "requires_followup": False,
        "call_ended": call_ended,
        "tools_used": [],
        "sources": [],
    }
    if profile:
        ret["customer_profile"] = profile
    return ret


# ---------------------------------------------------------------------------
# Node 8: Generate Grounded Response
# ---------------------------------------------------------------------------

def _format_no_match_property_response(search_params: Dict[str, Any]) -> str:
    """Returns an honest constraint-preserving empty-result response with zero fallback inventory."""
    parts: List[str] = []
    if search_params.get("bedrooms") is not None:
        b = int(search_params["bedrooms"])
        if b == 0 or search_params.get("property_type") == "studio":
            parts.append("studio")
        else:
            parts.append(f"{b}-bedroom")
    if search_params.get("property_type") and search_params.get("property_type") != "studio":
        parts.append(str(search_params["property_type"]))
    elif not parts and search_params.get("property_type") == "studio":
        parts.append("studio")
    else:
        parts.append("properties")

    criteria = " ".join(parts)
    if search_params.get("transaction_type"):
        criteria += f" to {search_params['transaction_type']}"
    if search_params.get("location"):
        criteria += f" in {search_params['location']}"
    if search_params.get("max_price") is not None:
        criteria += f" under AED {float(search_params['max_price']):,.0f}"
    if search_params.get("min_price") is not None:
        criteria += f" above AED {float(search_params['min_price']):,.0f}"
    if search_params.get("furnished") is True:
        criteria += " (furnished)"
    elif search_params.get("furnished") is False:
        criteria += " (unfurnished)"

    return (
        f"I searched our listings for {criteria}, and found 0 matching properties. "
        f"I will not suggest unrelated property types that do not match your criteria. "
        f"Would you like to adjust your budget, location, or bedroom preferences?"
    )


def _validate_property_search_response(
    answer: str,
    properties: List[Dict[str, Any]],
    search_params: Dict[str, Any],
) -> tuple[bool, str]:
    """
    Deterministically verifies that an LLM-generated property search response:
    1. Matches the exact presented property count (no missing/extra items).
    2. Includes every presented listing's location and exact price.
    3. Never introduces forbidden property types, mismatched bedroom counts,
       inverted buy/rent transaction wording, or hallucinated AED prices.
    """
    if not answer or not properties:
        return True, "No properties to check"

    lower = answer.lower()
    presented_count = len(properties)
    word_to_int = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    }

    # 1. Stated count must equal len(properties)
    count_matches = re.findall(
        r"\b(?:found|here\s+are|showing|have|matched)\s+(?:all\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:matching\s+)?(?:options?|properties|apartments?|villas?|townhouses?|penthouses?|studios?|listings?|results?|matches?)\b",
        lower,
    )
    for cm in count_matches:
        val = word_to_int.get(cm, int(cm) if cm.isdigit() else -1)
        if val != presented_count:
            return False, f"Response stated {val} properties but actually presented {presented_count}."

    if not count_matches and presented_count >= 2:
        return False, "Multi-property response did not explicitly state exact presented count."

    # Numbered list count check if formatted as numbered items
    numbered = re.findall(r"(?:^|\n)\s*(\d+)\.\s", answer)
    if numbered and len(numbered) != presented_count:
        return False, f"Numbered list contained {len(numbered)} items instead of {presented_count}."

    # 2. Verify every presented listing is actually represented (location + exact price)
    allowed_prices = set()
    for p in properties:
        price_num = int(round(float(p.get("price", 0))))
        allowed_prices.add(price_num)
        p_fmt = f"{price_num:,}"
        p_raw = str(price_num)
        loc = str(p.get("location", "")).strip().lower()
        if (p_fmt not in answer and p_raw not in answer) or (loc and loc not in lower):
            return False, f"Response omitted or altered presented property in '{p.get('location')}' at AED {p_fmt}."

    # 3. Verify constrained property_type is never broadened
    target_ptype = str(search_params.get("property_type") or "").strip().lower()
    if target_ptype:
        all_ptypes = {"apartment", "villa", "townhouse", "penthouse", "studio"}
        forbidden_ptypes = all_ptypes - {target_ptype}
        for fp in forbidden_ptypes:
            if re.search(rf"\b{fp}s?\b", lower):
                return False, f"Response mentioned disallowed property type '{fp}' when filtered to '{target_ptype}'."

    # 4. Verify constrained bedrooms count is never violated
    if search_params.get("bedrooms") is not None:
        target_beds = int(search_params["bedrooms"])
        if target_beds != 0 and re.search(r"\bstudios?\b", lower):
            return False, f"Response mentioned studio when filtered to {target_beds} bedrooms."
        for m in re.finditer(r"\b(\d+|one|two|three|four|five|six|seven)\s*[-\s]*(?:br|bed|bedroom|bedrooms)\b", lower):
            tok = m.group(1)
            val = word_to_int.get(tok, int(tok) if tok.isdigit() else -1)
            if val != target_beds:
                return False, f"Response mentioned {val}-bedroom when filtered to {target_beds}-bedroom."

    # 5. Verify transaction type consistency (exclude scheduling CTA words)
    ttypes = {str(p.get("transaction_type", "")).lower() for p in properties}
    if ttypes == {"rent"} and re.search(r"\b(?:for\s+sale|to\s+buy|can\s+be\s+bought|for\s+purchase|for\s+buy)\b", lower):
        return False, "Response described rental properties as for sale/purchase."
    if ttypes == {"buy"} and re.search(r"\b(?:for\s+rent|to\s+rent|per\s+year)\b", lower):
        return False, "Response described sale properties as for rent."

    # 6. Verify no hallucinated AED prices
    max_p_val = int(round(float(search_params["max_price"]))) if search_params.get("max_price") is not None else None
    min_p_val = int(round(float(search_params["min_price"]))) if search_params.get("min_price") is not None else None
    for m in re.finditer(r"(?:aed|dirhams?)\s*([0-9][0-9,]{2,})|([0-9][0-9,]{2,})\s*(?:aed|dirhams?)", lower):
        num_str = (m.group(1) or m.group(2) or "").replace(",", "")
        if not num_str.isdigit():
            continue
        amt = int(num_str)
        if amt in allowed_prices or amt == max_p_val or amt == min_p_val:
            continue
        return False, f"Response cited unverified price AED {amt:,}."

    return True, "Valid property search response."


def generate_response_node(state: AgentState) -> Dict[str, Any]:
    """
    Combines retrieved property data and RAG documents to generate a grounded LLM answer.
    Guarded by Phase 14.9 independent cross-intent regulatory safety layer and
    claim-level post-generation verification.
    """
    start_time = time.perf_counter()
    user_message = state.get("user_message", "")
    properties = list(state.get("retrieved_properties") or [])
    documents = list(state.get("retrieved_documents") or [])
    messages = state.get("messages", [])
    detected_intent = state.get("detected_intent", "general_conversation")

    sources: List[Dict[str, Any]] = []

    # Independent cross-intent regulatory safety assessment (Phase 14.9)
    reg_info = classify_regulatory_query(user_message)
    req_disclaimer_base = bool(
        reg_info["requires_disclaimer"]
        or state.get("requires_legal_disclaimer")
        or reg_info["is_regulatory"]
    )

    # Check for preset unsupported evidence abstention
    if state.get("unsupported_evidence") and state.get("abstention_response"):
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["llm_generation_seconds"] = round(elapsed, 3)
        abst_resp = ensure_legal_disclaimer(state["abstention_response"], req_disclaimer_base)
        return {
            "assistant_response": abst_resp,
            "sources": [],
            "requires_followup": False,
            "execution_stats": stats,
        }

    # Cross-intent regulatory enrichment: if a regulatory question entered via property_search / property_details / other route
    if reg_info["is_regulatory"]:
        if not documents:
            try:
                rag_rec = execute_single_tool("rag_knowledge", {"query": user_message, "top_k": 5})
                if rag_rec.status in ("success", "retried") and rag_rec.result:
                    documents = rag_rec.result.get("chunks") or rag_rec.result.get("documents") or []
            except Exception as exc:
                logger.warning(f"Cross-intent regulatory RAG fallback failed: {exc}")

        # Strip unrequested property listings if the turn is purely regulatory rather than a hybrid property search
        is_explicit_hybrid = (
            detected_intent == "combined_request"
            or bool(re.search(r"\bEV[\s\-]*0*\d+\b", user_message, re.I))
            or bool(re.search(r"\b(find|show\s+me|search|list|browse)\b", user_message.lower()))
        )
        if not is_explicit_hybrid:
            properties = []

    # Final Evidence Gate Check before LLM Generation
    gate_decision = evaluate_evidence_gate(
        user_message=user_message,
        intent=detected_intent,
        property_id=state.get("active_property_id"),
        active_property=properties[0] if len(properties) == 1 else None,
        retrieved_chunks=documents,
    )
    legal_disclaimer_required = bool(
        gate_decision.requires_legal_disclaimer
        or req_disclaimer_base
    )

    if gate_decision.status != EvidenceStatus.SUPPORTED and gate_decision.abstention_response:
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["llm_generation_seconds"] = round(elapsed, 3)
        abst_resp = ensure_legal_disclaimer(gate_decision.abstention_response, legal_disclaimer_required)
        return {
            "assistant_response": abst_resp,
            "sources": sources,
            "requires_followup": False,
            "execution_stats": stats,
        }

    context_blocks: List[str] = []
    search_params = state.get("property_search_params") or {}

    # Defensive authoritative filter check before presentation/LLM prompt construction
    if detected_intent in ("property_search", "property_comparison", "combined_request") and properties and search_params:
        properties = filter_properties_by_constraints(properties, search_params)

    # Zero-match constrained search: respond deterministically without LLM hallucination or broad fallback
    if detected_intent in ("property_search", "property_comparison") and not properties and not documents:
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["llm_generation_seconds"] = round(elapsed, 3)
        return {
            "assistant_response": _format_no_match_property_response(search_params),
            "retrieved_properties": [],
            "total_matches": 0,
            "sources": [],
            "requires_followup": True,
            "execution_stats": stats,
        }

    # 1. Format Property Context (Streamlined for fast, spoken conversation)
    presented_properties = properties[:5]
    presented_count = len(presented_properties)
    total_matches = state.get("total_matches", presented_count)
    if presented_properties:
        context_blocks.append(
            f"### MATCHING PROPERTIES FOUND ({presented_count} exact matching options shown; report exact count {presented_count}):"
        )
        for p in presented_properties:
            pid = p.get("property_id", "N/A")
            title = p.get("title", "")
            loc = p.get("location", "")
            ptype = p.get("property_type", "")
            ttype = p.get("transaction_type", "")
            price = p.get("price", 0)
            beds = p.get("bedrooms", 0)
            status = p.get("availability_status", "available")
            furn = "Furnished" if p.get("furnished") else "Unfurnished"

            if presented_count == 1:
                baths = p.get("bathrooms", 0)
                sqft = p.get("size_sqft", 0)
                desc = p.get("description", "")
                features = ", ".join(p.get("property_features", []))
                viewing = p.get("viewing_hours", "")
                block = (
                    f"- Listing Details:\n"
                    f"  Title: {title} in {loc} ({beds}-bedroom {ptype}, for {ttype})\n"
                    f"  Price: AED {price:,.0f} | Bedrooms: {beds} | Bathrooms: {baths} | Size: {sqft:,.0f} sqft\n"
                    f"  Furnished: {furn} | Viewing Hours: {viewing}\n"
                    f"  Features: {features}\n"
                    f"  Description: {desc}"
                )
            else:
                block = f"- Listing Option: {title} in {loc} | {beds}-bedroom {ptype} for {ttype} | Price: AED {price:,.0f} ({furn})"

            context_blocks.append(block)

            sources.append({
                "source": "data/properties.json",
                "doc_type": "property",
                "property_id": pid,
                "content": f"{title} | {loc} | AED {price:,.0f}",
            })

    # 2. Format Document Context
    if documents:
        context_blocks.append("### RELEVANT COMPANY DOCUMENTS & POLICIES:")
        for idx, doc in enumerate(documents, 1):
            text = doc.get("text") or doc.get("content", "")
            meta = doc.get("metadata", {})
            src = meta.get("source", "knowledge_base")
            dtype = meta.get("doc_type", "document")
            context_blocks.append(f"[{idx}] Source: {src} ({dtype})\n{text.strip()}")

            sources.append({
                "source": src,
                "doc_type": dtype,
                "property_id": meta.get("property_id"),
                "content": text[:150] + "..." if len(text) > 150 else text,
                "score": doc.get("score"),
            })

    full_context = "\n\n".join(context_blocks)
    if not full_context:
        full_context = "No direct listings or documents found for this query in the database."

    # 3. Conversation history snippet
    conversation_history: List[str] = []
    if messages:
        for m in messages[-4:]:
            conversation_history.append(f"{m['role'].capitalize()}: {m['content']}")

    history_str = "\n".join(conversation_history)
    if history_str:
        history_str = f"Previous conversation:\n{history_str}\n\n"

    # Phase 11: Long-term customer memory & conversation summary injection
    memory_note = ""
    cust_id = state.get("customer_id")
    conv_id = state.get("conversation_id")
    from app.services.memory_service import get_memory_context_for_agent, get_conversation_summary
    if cust_id:
        mem_ctx = get_memory_context_for_agent(cust_id)
        if mem_ctx:
            memory_note += f"Remembered Customer Context: {mem_ctx}\n"
    if conv_id:
        c_summary = get_conversation_summary(conv_id)
        if c_summary and c_summary.summary:
            memory_note += f"Previous Conversation Summary: {c_summary.summary}\n"
    if memory_note:
        memory_note = f"\n{memory_note}\n"

    # Partial failure note
    partial_note = ""
    if state.get("partial_failure"):
        partial_note = f"\nNote to assistant: {state.get('failure_explanation')}\n"

    legal_rule = ""
    if legal_disclaimer_required:
        legal_rule = (
            "- This inquiry involves Dubai real-estate regulations, contracts, fees, or tenancy rules.\n"
            "- Answer ONLY using explicit facts, percentages, and timelines present in the Retrieved Information above.\n"
            "- Verify that every percentage, deposit rate, fee, LTV ratio, and notice or refund timeframe matches the exact subject and clause stated in Retrieved Information—never swap numbers between separate rules or invent section identifiers.\n"
            "- NEVER invent or cite statute numbers, law numbers, decrees, or articles unless literally written verbatim above.\n"
            "- If any requested legal nuance is not covered above, state clearly that it cannot be verified from our records.\n"
        )

    struct_evidence_str = (
        f"STRUCTURED EVIDENCE OBJECT:\n"
        f"- Question: {gate_decision.question}\n"
        f"- Status: {gate_decision.status.value.upper()}\n"
        f"- Supported Fields: {', '.join(gate_decision.supported_fields) if gate_decision.supported_fields else 'None'}\n"
        f"- Unsupported/Unverified Fields: {', '.join(gate_decision.unsupported_fields) if gate_decision.unsupported_fields else 'None'}\n"
        f"- Answerable: {gate_decision.answerable}\n"
    )

    if presented_properties:
        spoken_closing_rule = (
            f"- State the exact count of presented options: {presented_count} (say 'I found {presented_count}...'). Never misstate the count.\n"
            f"- Summarize ALL {presented_count} listed properties in order, preserving exact property type, bedroom count, buy/rent status, location, AED price, and furnished status.\n"
            f"- NEVER mention unrelated property types, bedroom counts, or properties not listed above.\n"
            f"- Conclude by asking which property the customer prefers, or if they would like to schedule a viewing.\n"
        )
    else:
        spoken_closing_rule = "- Conclude concisely by asking if they have further questions or need assistance with Dubai properties.\n"

    user_prompt = (
        f"{history_str}"
        f"{memory_note}"
        f"{struct_evidence_str}\n"
        f"Retrieved Information from EstateVoice Realty:\n"
        f"-----------------------------------------\n"
        f"{full_context}\n"
        f"-----------------------------------------\n"
        f"{partial_note}\n"
        f"User Question: {user_message}\n\n"
        f"Please provide a grounded, professional response based strictly on the above information.\n"
        f"STRICT EVIDENCE GROUNDING RULES (PHASE 14.9):\n"
        f"- Answer ONLY from supplied verified evidence above.\n"
        f"- Do NOT fill missing fields or infer unavailable property facts.\n"
        f"- Do NOT invent prices, percentages, availability, policies, laws, or legal rules.\n"
        f"- Do NOT cite nonexistent documents, statutes, or external sources.\n"
        f"- If evidence is insufficient, state clearly that the specific detail cannot be verified from official records.\n"
        f"{legal_rule}"
        f"Instructions for Spoken Conversation:\n"
        f"- Speak naturally like an experienced, warm human real-estate advisor on a phone call.\n"
        f"- Never recite internal property IDs (e.g. EV-025) or raw database fields (e.g. 'status available').\n"
        f"- Convert abbreviations to natural speech (say 'two-bedroom', never '2BR'; 'three-bedroom', never '3BR'; 'square feet', never 'sqft').\n"
        f"- Keep your response concise ({'2-6 sentences' if presented_count >= 3 else '2-4 sentences'} max).\n"
        f"{spoken_closing_rule}"
    )

    llm = get_llm_service()
    generation_mode = "LLM_SUCCESS"

    try:
        raw_res = llm.generate_chat_completion(
            messages=[
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.15 if reg_info["is_regulatory"] else 0.2,
            max_tokens=450 if presented_properties else 240,
        )
        answer = raw_res["choices"][0]["message"]["content"].strip()

        # Validate property search response strictly against filtered results & presented count
        if detected_intent in ("property_search", "property_comparison") and presented_properties and not documents and not reg_info["is_regulatory"]:
            prop_ok, prop_reason = _validate_property_search_response(answer, presented_properties, search_params)
            if not prop_ok:
                logger.warning(f"Property search response failed deterministic verification ({prop_reason}); using verified structured summary.")
                from app.services.voice_formatter import format_property_summary
                answer = format_property_summary(
                    presented_properties,
                    user_message=user_message,
                    total_matches=presented_count,
                )
                generation_mode = "DETERMINISTIC_FALLBACK"

        # Phase 14.9: Validate factual claims FIRST (before attaching statutory disclaimer)
        # so useful, factual answers are preserved rather than discarded over missing boilerplate.
        is_valid, val_reason = validate_answer_against_evidence(
            answer, gate_decision, check_legal_disclaimer=False
        )
        if not is_valid:
            logger.warning(f"Draft answer failed grounding validation: {val_reason}. Regenerating once with stricter constraints...")
            stricter_prompt = (
                f"{user_prompt}\n\n"
                f"CRITICAL GROUNDING ERROR IN PREVIOUS DRAFT:\n"
                f"{val_reason}\n"
                f"You MUST answer strictly and ONLY what is supported verbatim by the verified evidence above. "
                f"Never invent numbers, percentages, statute citations, or scope generalizations. "
                f"If any aspect is absent, state explicitly that our records cannot verify it."
            )
            raw_res_2 = llm.generate_chat_completion(
                messages=[
                    {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": stricter_prompt},
                ],
                temperature=0.0,
                max_tokens=450 if presented_properties else 240,
            )
            answer_2 = raw_res_2["choices"][0]["message"]["content"].strip()
            is_valid_2, val_reason_2 = validate_answer_against_evidence(
                answer_2, gate_decision, check_legal_disclaimer=False
            )
            if is_valid_2:
                answer = answer_2
                if detected_intent in ("property_search", "property_comparison") and presented_properties and not documents and not reg_info["is_regulatory"]:
                    prop_ok_2, _ = _validate_property_search_response(answer, presented_properties, search_params)
                    if not prop_ok_2:
                        from app.services.voice_formatter import format_property_summary
                        answer = format_property_summary(
                            presented_properties,
                            user_message=user_message,
                            total_matches=presented_count,
                        )
                        generation_mode = "DETERMINISTIC_FALLBACK"
            else:
                logger.warning(f"Second generation failed grounding: {val_reason_2}. Returning deterministic safe response.")
                generation_mode = "LLM_GROUNDING_FAILURE"
                answer = gate_decision.abstention_response or (
                    "I checked our official records, and I cannot verify that specific claim accurately. "
                    "Our team can assist you with verified Dubai listings and standard rental and purchase procedures."
                )

        # Clean any accidental property IDs generated by LLM unless user asked for ID
        from app.services.voice_formatter import strip_and_rephrase_property_ids, is_asking_for_id
        if not is_asking_for_id(user_message):
            answer = strip_and_rephrase_property_ids(answer, user_asked_id=False)

        # Ensure proactive follow-up ONLY when recommending properties
        if presented_properties and not any(q in answer.lower() for q in ["?", "viewing", "details", "arrange", "schedule", "prefer", "like to"]):
            answer += "\n\nWhich property do you prefer, or would you like to schedule a viewing to see one in person?"

        # Deterministically enforce statutory disclaimer after factual claims are verified
        answer = ensure_legal_disclaimer(answer, legal_disclaimer_required)

        # Final end-to-end validation check before delivery
        final_ok, final_reason = validate_answer_against_evidence(
            answer, gate_decision, check_legal_disclaimer=True
        )
        if not final_ok:
            logger.warning(f"Final pre-delivery regulatory check failed ({final_reason}); returning safe abstention.")
            generation_mode = "LLM_GROUNDING_FAILURE"
            safe_fallback = gate_decision.abstention_response or (
                "I cannot verify that specific information reliably from EstateVoice Realty's official records."
            )
            answer = ensure_legal_disclaimer(safe_fallback, legal_disclaimer_required)

    except LLMError as exc:
        logger.error(f"LLM generation failed in agent node: {exc}")
        generation_mode = "DETERMINISTIC_FALLBACK"
        if presented_properties:
            from app.services.voice_formatter import format_property_summary
            answer = format_property_summary(presented_properties, user_message=user_message, total_matches=presented_count)
        elif documents:
            answer = (
                f"Information from our knowledge base:\n"
                f"{documents[0].get('text', '')[:300]}...\n\n"
                f"(Source: {documents[0].get('metadata', {}).get('source', '')})\n\n"
                f"Would you like more information or help finding a property?"
            )
        else:
            answer = "I cannot verify matching information in our database for your request. Would you like to adjust your question?"

        answer = ensure_legal_disclaimer(answer, legal_disclaimer_required)

    # Record generation mode telemetry
    try:
        from app.services.observability_service import record_event
        record_event(
            category="llm",
            event_type="generation_mode",
            duration_ms=(time.perf_counter() - start_time) * 1000.0,
            status="success" if generation_mode == "LLM_SUCCESS" else "fallback",
            payload={"mode": generation_mode, "status": gate_decision.status.value},
        )
    except Exception:
        pass

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["llm_generation_seconds"] = round(elapsed, 3)

    ret_dict = {
        "assistant_response": answer,
        "sources": sources,
        "requires_followup": False,
        "execution_stats": stats,
    }
    if presented_properties:
        ret_dict["retrieved_properties"] = presented_properties
        ret_dict["booking_step"] = "select_property" if presented_count > 1 else "ask_viewing"
        if presented_count == 1 and not state.get("active_property_id"):
            ret_dict["active_property_id"] = presented_properties[0].get("property_id")
    return ret_dict


# ---------------------------------------------------------------------------
# Node 9: Human Escalation (Phase 7)
# ---------------------------------------------------------------------------

def human_escalation_node(state: AgentState) -> Dict[str, Any]:
    """
    Handles escalation to human support agents. Enqueues a local ticket in SQLite
    with priority assessment and conversation summary.
    """
    start_time = time.perf_counter()
    conv_id = state.get("conversation_id", "default_thread")
    user_msg = state.get("user_message", "")
    cust_id = state.get("customer_id")
    lower = user_msg.lower()

    # Determine escalation reason
    if any(w in lower for w in ["complaint", "manager", "unhappy", "frustrated", "dispute"]):
        reason_val = "customer_complaint"
    elif any(w in lower for w in ["investor", "commercial", "bulk", "portfolio"]) or (
        state.get("property_search_params", {}).get("max_price", 0) >= 10000000
    ):
        reason_val = "high_value_transaction"
    else:
        reason_val = "human_requested"

    # Determine priority
    if any(w in lower for w in ["urgent", "emergency", "immediately", "asap", "complaint"]):
        prio_val = "urgent"
    elif reason_val == "high_value_transaction":
        prio_val = "high"
    else:
        prio_val = "medium"

    summary = f"Customer requested human assistance: '{user_msg}'"
    res = create_human_escalation_tool(
        conversation_id=conv_id,
        reason=reason_val,
        conversation_summary=summary,
        customer_id=cust_id,
        priority=prio_val,
    )

    esc_id = res["escalation_id"]
    prio_display = res["priority"].capitalize()

    # Phase 11: Trigger Human Escalation Follow-up Workflow
    try:
        from app.models.workflow import WorkflowAction, WorkflowCreate, WorkflowTrigger
        from app.services.workflow_service import create_workflow, init_workflow_db
        init_workflow_db()
        create_workflow(WorkflowCreate(
            customer_id=cust_id,
            trigger=WorkflowTrigger.escalated_to_human,
            action=WorkflowAction.create_escalation_follow_up,
            payload={
                "customer_id": cust_id,
                "conversation_id": conv_id,
                "escalation_id": esc_id,
                "reason": user_msg,
            },
        ))
    except Exception as wf_exc:
        logger.warning(f"Failed to create escalation workflow: {wf_exc}")

    reply = (
        f"I have connected your request with our human support team. "
        f"A senior property specialist has been assigned to your inquiry "
        f"(Ticket ID: {esc_id}, Priority: {prio_display}). "
        f"An agent will review your conversation notes and contact you shortly. "
        f"In the meantime, feel free to let me know if you would like to browse properties or ask any questions!"
    )

    tools_used = list(state.get("tools_used") or [])
    tools_used.append("create_human_escalation")

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["escalation_seconds"] = round(elapsed, 3)

    return {
        "assistant_response": reply,
        "escalation_id": esc_id,
        "escalation_status": res["escalation_status"],
        "requires_followup": False,
        "tools_used": tools_used,
        "sources": [],
        "execution_stats": stats,
    }


# ---------------------------------------------------------------------------
# Node 10: Customer Collection & Consent Management (Phase 7)
# ---------------------------------------------------------------------------

def customer_collection_node(state: AgentState) -> Dict[str, Any]:
    """
    Handles conversational customer profile collection, consent request,
    confirmation, and GDPR data anonymization.
    """
    start_time = time.perf_counter()
    conv_id = state.get("conversation_id", "default_thread")
    user_msg = state.get("user_message", "")
    lower = user_msg.lower()
    cust_id = state.get("customer_id")
    consent_stage = state.get("consent_stage", "not_requested")
    pending_conf = state.get("pending_confirmation", False)
    existing_profile = state.get("customer_profile") or {}
    existing_params = state.get("property_search_params") or {}
    collection_step = state.get("collection_step")

    tools_used = list(state.get("tools_used") or [])

    # 1. Check for Consent Withdrawal / GDPR Deletion
    if state.get("detected_intent") == "consent_withdrawal" or any(
        w in lower for w in ["delete my data", "delete my profile", "remove my information", "withdraw consent", "forget my data"]
    ):
        if cust_id:
            anonymize_customer(cust_id)
        reply = (
            "In compliance with data privacy regulations, all your personal contact information has been "
            "permanently deleted and anonymized in our records. Your search preferences for this session "
            "have been cleared. You are welcome to continue exploring properties freely anytime."
        )
        return {
            "assistant_response": reply,
            "consent_stage": "withdrawn",
            "pending_confirmation": False,
            "customer_profile": None,
            "customer_id": None,
            "requires_followup": False,
            "tools_used": tools_used,
            "sources": [],
        }

    # 2. Check for Decline / Skip
    if any(w in lower for w in ["i do not consent", "don't save", "do not save", "i decline", "skip", "pass", "prefer not to"]):
        reply = (
            "Understood! We respect your privacy. No personal contact details have been stored. "
            "How else may I assist you with your property search today?"
        )
        return {
            "assistant_response": reply,
            "consent_stage": "declined",
            "pending_confirmation": False,
            "requires_followup": False,
            "tools_used": tools_used,
            "sources": [],
        }

    # 3. Extract any customer entities from message
    from app.services.contact_extractor import extract_customer_entities
    entities = extract_customer_entities(user_msg, current_step=collection_step)
    merged_profile = dict(existing_profile)
    merged_profile.update({k: v for k, v in entities.items() if v is not None})
    if entities.get("full_name"):
        merged_profile["name"] = entities["full_name"]

    # Populate preferences from ongoing search filters if not already set
    if "intent" not in merged_profile and existing_params.get("transaction_type"):
        merged_profile["intent"] = existing_params["transaction_type"]
    if "preferred_location" not in merged_profile and existing_params.get("location"):
        merged_profile["preferred_location"] = existing_params["location"]
    if "property_type" not in merged_profile and existing_params.get("property_type"):
        merged_profile["property_type"] = existing_params["property_type"]
    if "max_budget" not in merged_profile and existing_params.get("max_price"):
        merged_profile["max_budget"] = existing_params["max_price"]
    if "bedrooms" not in merged_profile and existing_params.get("bedrooms") is not None:
        merged_profile["bedrooms"] = existing_params["bedrooms"]

    has_contact = bool(merged_profile.get("email") or merged_profile.get("phone"))

    # 4. Handle Pending Confirmation
    # If we asked user to confirm their details and they confirm
    if pending_conf and (
        lower in ("yes", "yep", "yeah", "correct", "looks good", "confirm", "proceed", "that is correct", "yes please", "sure")
        or "correct" in lower
        or "confirm" in lower
    ):
        merged_profile["consent_status"] = "granted"
        clean_updates = dict(merged_profile)
        cid = cust_id or clean_updates.pop("customer_id", None)
        conv = conv_id or clean_updates.pop("conversation_id", None)
        clean_updates.pop("customer_id", None)
        clean_updates.pop("conversation_id", None)
        save_res = update_customer_profile_tool(
            customer_id=cid,
            conversation_id=conv,
            updates=clean_updates,
        )
        tools_used.append("update_customer_profile")
        new_cid = save_res.get("customer_id")

        # Phase 11: Sync durable preferences to long-term memory & trigger Lead Follow-up workflow
        if new_cid:
            try:
                from app.services.memory_service import update_customer_memory
                memory_prefs = {}
                if clean_updates.get("intent"):
                    memory_prefs["buy_rent_intent"] = clean_updates["intent"]
                if clean_updates.get("preferred_location"):
                    memory_prefs["preferred_locations"] = [clean_updates["preferred_location"]]
                if clean_updates.get("property_type"):
                    memory_prefs["property_type"] = clean_updates["property_type"]
                if clean_updates.get("bedrooms") is not None:
                    memory_prefs["bedrooms"] = clean_updates["bedrooms"]
                if clean_updates.get("max_budget") is not None:
                    memory_prefs["budget_max"] = clean_updates["max_budget"]
                if clean_updates.get("min_budget") is not None:
                    memory_prefs["budget_min"] = clean_updates["min_budget"]
                if memory_prefs:
                    update_customer_memory(new_cid, {"preferences": memory_prefs})
            except Exception as mem_exc:
                logger.warning(f"Failed to update customer memory: {mem_exc}")

            # Trigger Lead Follow-up workflow if qualified
            try:
                from app.models.workflow import WorkflowAction, WorkflowCreate, WorkflowTrigger
                from app.services.workflow_service import create_workflow, init_workflow_db
                init_workflow_db()
                create_workflow(WorkflowCreate(
                    customer_id=new_cid,
                    trigger=WorkflowTrigger.lead_qualified,
                    action=WorkflowAction.create_follow_up_task,
                    payload={
                        "customer_id": new_cid,
                        "conversation_id": conv,
                        "note": f"Lead profile registered for {new_cid}",
                    },
                ))
            except Exception as wf_exc:
                logger.warning(f"Failed to create lead follow-up workflow: {wf_exc}")

        reply = (
            f"Thank you! Your profile and property preferences have been successfully registered "
            f"(Customer ID: {new_cid}). Our Dubai advisory team will contact you with curated options matching your criteria."
        )
        return {
            "assistant_response": reply,
            "customer_id": new_cid,
            "customer_profile": save_res.get("profile"),
            "consent_stage": "granted",
            "pending_confirmation": False,
            "requires_followup": False,
            "tools_used": tools_used,
            "sources": [],
        }

    # 5. Handle Consent Request
    user_granted_consent = (entities.get("consent_status") == "granted") or (
        consent_stage == "requested"
        and any(w in lower for w in ["yes", "i consent", "i agree", "sure", "proceed", "okay", "ok"])
    )

    if has_contact and not user_granted_consent:
        reply = (
            "Thank you! Before I record your contact details and connect you with our property advisors, "
            "do you consent to EstateVoice Realty storing your name and contact information for the purpose "
            "of assisting with your property inquiry?"
        )
        return {
            "assistant_response": reply,
            "consent_stage": "requested",
            "customer_profile": merged_profile,
            "pending_confirmation": False,
            "requires_followup": True,
            "tools_used": tools_used,
            "sources": [],
        }

    # 6. User granted consent -> Provide summary confirmation before saving
    if user_granted_consent and has_contact:
        name_str = merged_profile.get("full_name", "Valued Client")
        phone_str = mask_pii(merged_profile.get("phone", "Not provided"))
        email_str = mask_pii(merged_profile.get("email", "Not provided"))
        loc_str = merged_profile.get("preferred_location", "Dubai")
        intent_str = str(merged_profile.get("intent", "real estate")).capitalize()
        budget_str = (
            f"AED {merged_profile.get('max_budget', 0):,.0f}"
            if merged_profile.get("max_budget")
            else "Flexible"
        )

        reply = (
            f"Thank you! Your consent has been recorded. Please confirm your details before I save them to our system:\n"
            f"- Full Name: {name_str}\n"
            f"- Phone: {phone_str}\n"
            f"- Email: {email_str}\n"
            f"- Looking to: {intent_str} in {loc_str}\n"
            f"- Budget: {budget_str}\n\n"
            f"Is this information correct?"
        )
        return {
            "assistant_response": reply,
            "consent_stage": "granted",
            "pending_confirmation": True,
            "customer_profile": merged_profile,
            "requires_followup": True,
            "tools_used": tools_used,
            "sources": [],
        }

    # 7. General fallback: Prompt for the next prioritized piece of information
    # Priority order: Intent -> Location -> Property Type -> Budget -> Bedrooms -> Contact info
    if not merged_profile.get("intent"):
        reply = "Are you looking to buy, rent, or invest in property in Dubai?"
    elif not merged_profile.get("preferred_location"):
        reply = "Which location or community in Dubai do you prefer (e.g., Dubai Marina, Downtown Dubai, Palm Jumeirah)?"
    elif not merged_profile.get("property_type"):
        reply = "What property type are you looking for (apartment, villa, townhouse, or studio)?"
    elif not merged_profile.get("max_budget"):
        reply = "What is your target budget or price range in AED?"
    elif merged_profile.get("bedrooms") is None:
        reply = "How many bedrooms are you looking for?"
    else:
        reply = "Would you like our property advisors to follow up with you? If so, please share your full name, phone number, and email."

    elapsed = time.perf_counter() - start_time
    stats = dict(state.get("execution_stats") or {})
    stats["customer_collection_seconds"] = round(elapsed, 3)

    return {
        "assistant_response": reply,
        "customer_profile": merged_profile,
        "requires_followup": True,
        "tools_used": tools_used,
        "sources": [],
        "execution_stats": stats,
    }


# ---------------------------------------------------------------------------
# Node 11: Appointment Booking (Phase 8)
# ---------------------------------------------------------------------------

def appointment_booking_node(state: AgentState) -> Dict[str, Any]:
    """
    Multi-turn conversational appointment booking, rescheduling, and cancellation.
    State machine driven by ``booking_step``.
    """
    start_time = time.perf_counter()
    conv_id = state.get("conversation_id", "default_thread")
    user_msg = state.get("user_message", "")
    lower = user_msg.lower().strip()
    intent = state.get("detected_intent", "appointment_booking")
    cust_id = state.get("customer_id")
    active_prop = state.get("active_property_id")
    booking_step = state.get("booking_step") or ""
    pending_appt: Dict[str, Any] = dict(state.get("pending_appointment") or {})
    appt_id = state.get("appointment_id")
    tools_used = list(state.get("tools_used") or [])
    cust_prof = state.get("customer_profile")

    def _finish(reply: str, **extra) -> Dict[str, Any]:
        elapsed = time.perf_counter() - start_time
        stats = dict(state.get("execution_stats") or {})
        stats["appointment_booking_seconds"] = round(elapsed, 3)
        base = {
            "assistant_response": reply,
            "tools_used": tools_used,
            "sources": [],
            "requires_followup": False,
            "execution_stats": stats,
        }
        if cust_prof and "customer_profile" not in extra:
            base["customer_profile"] = cust_prof
        base.update(extra)
        return base

    # --- Appointment Check ---
    if intent == "appointment_check":
        appts = get_appointments_by_conversation(conv_id)
        if not appts:
            return _finish("You don't have any scheduled appointments at the moment. Would you like to book a viewing?")
        lines = []
        for a in appts:
            lines.append(
                f"• {a.appointment_id} — Property {a.property_id} on {a.appointment_date} "
                f"at {a.appointment_time} ({a.status.value})"
            )
        return _finish("Here are your appointments:\n" + "\n".join(lines))

    # --- Cancel ---
    if intent == "appointment_cancel":
        if appt_id:
            record = cancel_appointment(appt_id)
            tools_used.append("cancel_appointment")
            if record:
                # Phase 11: Cancel related pending workflows
                try:
                    from app.services.workflow_service import cancel_workflows_for_cancelled_appointment, init_workflow_db
                    init_workflow_db()
                    cancel_workflows_for_cancelled_appointment(record.appointment_id)
                except Exception as cwf_exc:
                    logger.warning(f"Failed to cancel workflows for appointment: {cwf_exc}")
                return _finish(
                    f"Your appointment {record.appointment_id} for property {record.property_id} "
                    f"on {record.appointment_date} has been cancelled.",
                    appointment_id=record.appointment_id,
                    appointment_status="cancelled",
                    booking_step="done",
                    pending_appointment=None,
                )
        # Try to find from conversation
        appts = get_appointments_by_conversation(conv_id)
        active = [a for a in appts if a.status.value not in ("cancelled", "completed")]
        if len(active) == 1:
            record = cancel_appointment(active[0].appointment_id)
            tools_used.append("cancel_appointment")
            try:
                from app.services.workflow_service import cancel_workflows_for_cancelled_appointment, init_workflow_db
                init_workflow_db()
                cancel_workflows_for_cancelled_appointment(record.appointment_id)
            except Exception as cwf_exc:
                logger.warning(f"Failed to cancel workflows for appointment: {cwf_exc}")
            return _finish(
                f"Your appointment {record.appointment_id} for property {record.property_id} "
                f"on {record.appointment_date} has been cancelled.",
                appointment_id=record.appointment_id,
                appointment_status="cancelled",
                booking_step="done",
                pending_appointment=None,
            )
        if not active:
            return _finish("You don't have any active appointments to cancel.")
        lines = [f"• {a.appointment_id} — {a.property_id} on {a.appointment_date}" for a in active]
        return _finish(
            "Which appointment would you like to cancel?\n" + "\n".join(lines),
            requires_followup=True,
        )

    # --- Reschedule ---
    if intent == "appointment_reschedule":
        parsed = parse_appointment_datetime(user_msg)
        target_appt = None
        if appt_id:
            target_appt = get_appointment_by_id(appt_id)
        if not target_appt:
            appts = get_appointments_by_conversation(conv_id)
            active = [a for a in appts if a.status.value not in ("cancelled", "completed")]
            if len(active) == 1:
                target_appt = active[0]
            elif not active:
                return _finish("You don't have any active appointments to reschedule.")
            else:
                lines = [f"• {a.appointment_id} — {a.property_id} on {a.appointment_date}" for a in active]
                return _finish(
                    "Which appointment would you like to reschedule?\n" + "\n".join(lines),
                    requires_followup=True,
                )

        if parsed["date"] and parsed["time"]:
            record = reschedule_appointment(target_appt.appointment_id, parsed["date"], parsed["time"])
            tools_used.append("reschedule_appointment")
            if record:
                return _finish(
                    f"Your appointment {record.appointment_id} has been rescheduled to "
                    f"{record.appointment_date} at {record.appointment_time}.",
                    appointment_id=record.appointment_id,
                    appointment_status=record.status.value,
                    booking_step="done",
                    pending_appointment=None,
                )
            return _finish(
                "Sorry, that slot is not available. Could you suggest a different date and time?",
                requires_followup=True,
            )

        return _finish(
            f"When would you like to reschedule appointment {target_appt.appointment_id}? "
            f"Please provide the new date and time (e.g., 'next Monday at 10 AM').",
            requires_followup=True,
            booking_step="collect_reschedule",
            appointment_id=target_appt.appointment_id,
        )

    # --- Booking State Machine ---
    retrieved_props = state.get("retrieved_properties") or []

    from app.agents.routing import PROPERTY_ID_PATTERN, resolve_property_from_selection
    from app.services.contact_extractor import (
        extract_customer_entities,
        extract_name,
        extract_phone_number,
        validate_phone_number,
    )
    entities = extract_customer_entities(user_msg, current_step=booking_step)
    cust_prof = state.get("customer_profile")
    if not isinstance(cust_prof, dict):
        cust_prof = {}
        state["customer_profile"] = cust_prof

    if entities.get("full_name"):
        pending_appt["full_name"] = entities["full_name"]
        pending_appt["name"] = entities["full_name"]
        cust_prof["full_name"] = entities["full_name"]
        cust_prof["name"] = entities["full_name"]
    if entities.get("phone"):
        pending_appt["phone"] = entities["phone"]
        cust_prof["phone"] = entities["phone"]
    if entities.get("email"):
        pending_appt["email"] = entities["email"]
        cust_prof["email"] = entities["email"]

    # Handle user cancellation / decline at any point
    if any(phrase in lower for phrase in ["please cancel", "cancel that", "don't book", "dont book", "cancel the viewing", "cancel booking", "cancel my", "no, cancel", "no cancel"]):
        return _finish(
            "No problem at all! The appointment has not been booked. Please let me know if you would like to explore any other properties or have any other questions.",
            booking_step="done",
            pending_appointment=None,
        )

    # Check for property ID in current user message
    prop_match_init = PROPERTY_ID_PATTERN.search(user_msg)
    if prop_match_init:
        pending_appt["property_id"] = prop_match_init.group(1).upper()
        active_prop = pending_appt["property_id"]
    elif retrieved_props and not pending_appt.get("property_id") and not active_prop:
        resolved_init = resolve_property_from_selection(user_msg, retrieved_props)
        if resolved_init:
            pending_appt["property_id"] = resolved_init["property_id"]
            pending_appt["property_title"] = resolved_init.get("title")
            pending_appt["property_location"] = resolved_init.get("location")
            active_prop = resolved_init["property_id"]

    # Check for date / time in current message early
    parsed_early = parse_appointment_datetime(user_msg)
    if parsed_early.get("date") and not pending_appt.get("date"):
        pending_appt["date"] = parsed_early["date"]
    if parsed_early.get("time") and not pending_appt.get("time"):
        pending_appt["time"] = parsed_early["time"]

    # Step: Collect Name (Step 1)
    if booking_step == "collect_name":
        # Check if user is confirming directly
        if "confirm" in lower or (lower.startswith("yes") and not entities.get("full_name")):
            booking_step = "confirm"
        else:
            name_val = entities.get("full_name") or extract_name(user_msg, is_name_step=True)
            if name_val:
                pending_appt["full_name"] = name_val
                pending_appt["name"] = name_val
                cust_prof["full_name"] = name_val
                cust_prof["name"] = name_val
                if not pending_appt.get("phone"):
                    name_str = f", {name_val}"
                    return _finish(
                        f"Thank you{name_str}! What is your phone number?",
                        requires_followup=True,
                        booking_step="collect_phone",
                        pending_appointment=pending_appt,
                    )
                elif pending_appt.get("property_id") and pending_appt.get("date") and pending_appt.get("time"):
                    booking_step = "check_availability"
                elif not pending_appt.get("email"):
                    return _finish(
                        "Thank you! And what is your email address so we can send you the confirmation details?",
                        requires_followup=True,
                        booking_step="collect_email",
                        pending_appointment=pending_appt,
                    )
            elif not pending_appt.get("full_name"):
                return _finish(
                    f"That slot on {pending_appt.get('date', 'your requested date')} at {pending_appt.get('time', 'that time')} is available! "
                    f"Before I can confirm your viewing, could you please share your full name?",
                    requires_followup=True,
                    booking_step="collect_name",
                    pending_appointment=pending_appt,
                )

    # Step: Collect Phone (Step 2)
    if booking_step == "collect_phone":
        phone_candidate = entities.get("phone") or extract_phone_number(user_msg, is_phone_step=True)
        is_valid, code, msg = validate_phone_number(phone_candidate or "")
        if not is_valid:
            return _finish(
                "I want to make sure I got that right. Could you repeat your phone number one digit at a time?",
                requires_followup=True,
                booking_step="collect_phone",
                pending_appointment=pending_appt,
            )

        pending_appt["phone"] = phone_candidate
        cust_prof["phone"] = phone_candidate

        if not pending_appt.get("email") and not (pending_appt.get("phone") and pending_appt.get("full_name") and pending_appt.get("date") and pending_appt.get("time")):
            return _finish(
                "Thank you! And what is your email address so we can send you the confirmation details?",
                requires_followup=True,
                booking_step="collect_email",
                pending_appointment=pending_appt,
            )

    # Step: Collect Email (Step 3)
    if booking_step == "collect_email":
        email_val = entities.get("email")
        if not email_val:
            email_match = re.search(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,})\b", user_msg)
            email_val = email_match.group(1).strip() if email_match else user_msg.strip()
        pending_appt["email"] = email_val

        # If property and date/time are already known, proceed to availability / confirmation summary!
        if (pending_appt.get("property_id") or active_prop) and pending_appt.get("date") and pending_appt.get("time"):
            target_id = pending_appt.get("property_id") or active_prop
            pending_appt["property_id"] = target_id
            booking_step = "check_availability"
        elif pending_appt.get("property_id") or active_prop:
            target_id = pending_appt.get("property_id") or active_prop
            pending_appt["property_id"] = target_id
            return _finish(
                f"Thank you! What date and time works best for your viewing? Our viewing hours are Monday to Saturday, 09:00 to 18:00.",
                requires_followup=True,
                booking_step="collect_date_time",
                pending_appointment=pending_appt,
                active_property_id=target_id,
            )
        elif retrieved_props:
            opt_summaries = []
            for idx, p in enumerate(retrieved_props[:3], 1):
                opt_summaries.append(f"option {idx} in {p.get('location', 'Dubai')} ({p.get('property_id')})")
            opts_str = ", ".join(opt_summaries)
            return _finish(
                f"Thank you! Which apartment would you like to book your appointment for? We have {opts_str}, or you can provide a property reference code.",
                requires_followup=True,
                booking_step="collect_property",
                pending_appointment=pending_appt,
            )
        else:
            return _finish(
                "Thank you! Which apartment would you like to book your appointment for? You can tell me a community name (e.g. Dubai Marina, Downtown) or a reference code like EV-001.",
                requires_followup=True,
                booking_step="collect_property",
                pending_appointment=pending_appt,
            )

    # Step: Collect Property (Step 4)
    if booking_step == "collect_property":
        prop_match = PROPERTY_ID_PATTERN.search(user_msg)
        if prop_match:
            pending_appt["property_id"] = prop_match.group(1).upper()
            active_prop = pending_appt["property_id"]
        elif retrieved_props:
            resolved = resolve_property_from_selection(user_msg, retrieved_props)
            if resolved:
                pending_appt["property_id"] = resolved["property_id"]
                pending_appt["property_title"] = resolved.get("title")
                pending_appt["property_location"] = resolved.get("location")
                active_prop = resolved["property_id"]
        elif active_prop:
            pending_appt["property_id"] = active_prop

        # Check if user also gave date/time in the same message
        parsed = parse_appointment_datetime(user_msg)
        if parsed["date"]:
            pending_appt["date"] = parsed["date"]
        if parsed["time"]:
            pending_appt["time"] = parsed["time"]

        if pending_appt.get("property_id"):
            if pending_appt.get("date") and pending_appt.get("time"):
                booking_step = "check_availability"
            else:
                title_str = pending_appt.get("property_title") or f"property {pending_appt['property_id']}"
                loc_str = f" in {pending_appt['property_location']}" if pending_appt.get("property_location") else ""
                return _finish(
                    f"Great choice! What date and time works best for your viewing of {title_str}{loc_str}? Our viewing hours are Monday to Saturday, 09:00 to 18:00.",
                    requires_followup=True,
                    booking_step="collect_date_time",
                    active_property_id=active_prop,
                    pending_appointment=pending_appt,
                )

    # Step-by-step trigger: user requests to book an appointment and no property is selected yet
    is_booking_request = any(w in lower for w in ["book", "appointment", "appoinment", "apointment", "viewing", "visit"])
    if is_booking_request and not pending_appt.get("property_id") and not active_prop and booking_step not in ("ask_viewing", "collect_date_time", "confirm"):
        if entities.get("full_name"):
            pending_appt["full_name"] = entities["full_name"]
            if entities.get("phone"):
                pending_appt["phone"] = entities["phone"]
                if entities.get("email"):
                    pending_appt["email"] = entities["email"]
                    return _finish(
                        "Thank you! Which apartment would you like to book your appointment for?",
                        requires_followup=True,
                        booking_step="collect_property",
                        pending_appointment=pending_appt,
                    )
                else:
                    return _finish(
                        "Thank you! And what is your email address?",
                        requires_followup=True,
                        booking_step="collect_email",
                        pending_appointment=pending_appt,
                    )
            else:
                return _finish(
                    f"Thank you, {pending_appt['full_name']}! What is your phone number?",
                    requires_followup=True,
                    booking_step="collect_phone",
                    pending_appointment=pending_appt,
                )
        else:
            return _finish(
                "I would be delighted to help you book an appointment! Could you please share your full name?",
                requires_followup=True,
                booking_step="collect_name",
                pending_appointment=pending_appt,
            )

    # Step 2 -> Step 3: Handle Property Selection from previous recommendations
    if booking_step == "select_property" or (not pending_appt.get("property_id") and not active_prop and retrieved_props):
        resolved = resolve_property_from_selection(user_msg, retrieved_props)
        if resolved:
            pending_appt["property_id"] = resolved["property_id"]
            pending_appt["property_title"] = resolved.get("title")
            pending_appt["property_location"] = resolved.get("location")
            active_prop = resolved["property_id"]

            # Check if user also asked to view or gave date/time in the same turn
            wants_view = any(w in lower for w in ["view", "see", "visit", "tour", "book", "schedule", "appointment"])
            parsed = parse_appointment_datetime(user_msg)
            if parsed["date"]:
                pending_appt["date"] = parsed["date"]
            if parsed["time"]:
                pending_appt["time"] = parsed["time"]

            if pending_appt.get("date") and pending_appt.get("time"):
                # Proceed to availability check below
                booking_step = "check_availability"
            elif wants_view:
                # Step 3 already answered; ask for date and time (Step 4)
                title_str = pending_appt.get("property_title") or f"Property {pending_appt['property_id']}"
                loc_str = f" in {pending_appt['property_location']}" if pending_appt.get("property_location") else ""
                return _finish(
                    f"Great choice! The {title_str}{loc_str} is available. What date and time works best for your viewing? Our viewing hours are 09:00 to 18:00.",
                    requires_followup=True,
                    booking_step="collect_date_time",
                    active_property_id=active_prop,
                    pending_appointment=pending_appt,
                )
            else:
                # Step 3: Ask whether they want to schedule a viewing
                title_str = pending_appt.get("property_title") or f"Property {pending_appt['property_id']}"
                loc_str = f" in {pending_appt['property_location']}" if pending_appt.get("property_location") else ""
                return _finish(
                    f"The {title_str}{loc_str} is a wonderful choice! Would you like to schedule a viewing to visit this property in person?",
                    requires_followup=True,
                    booking_step="ask_viewing",
                    active_property_id=active_prop,
                    pending_appointment=pending_appt,
                )

    # Step 3 -> Step 4: Handle response to "Would you like to schedule a viewing?"
    if booking_step == "ask_viewing":
        affirmatives = {"yes", "yep", "yeah", "sure", "proceed", "yes please", "please", "i would", "i'd love to", "let's do it", "definitely", "ok", "okay", "certainly", "why not", "book it", "sounds good"}
        if lower in affirmatives or any(w in lower for w in ["yes", "sure", "please", "view", "schedule", "visit", "love to", "do that"]):
            parsed = parse_appointment_datetime(user_msg)
            if parsed["date"]:
                pending_appt["date"] = parsed["date"]
            if parsed["time"]:
                pending_appt["time"] = parsed["time"]
            if pending_appt.get("date") and pending_appt.get("time"):
                # Proceed to availability check below
                booking_step = "check_availability"
            else:
                return _finish(
                    "Great! What date and time works best for you? Our viewing hours are Monday to Saturday, 09:00 to 18:00.",
                    requires_followup=True,
                    booking_step="collect_date_time",
                    pending_appointment=pending_appt,
                )
        elif any(w in lower for w in ["no", "not now", "not right now", "just looking", "maybe later", "cancel", "pass", "no thanks"]):
            return _finish(
                "No problem at all! Feel free to let me know if you would like more details about any other properties or have questions about renting or buying in Dubai.",
                booking_step="done",
                pending_appointment=None,
            )

    # Step: Collect property if still missing
    if not pending_appt.get("property_id") and not active_prop:
        prop_match = PROPERTY_ID_PATTERN.search(user_msg)
        if prop_match:
            pending_appt["property_id"] = prop_match.group(1).upper()
            active_prop = pending_appt["property_id"]
        elif retrieved_props:
            resolved = resolve_property_from_selection(user_msg, retrieved_props)
            if resolved:
                pending_appt["property_id"] = resolved["property_id"]
                pending_appt["property_title"] = resolved.get("title")
                pending_appt["property_location"] = resolved.get("location")
                active_prop = resolved["property_id"]
            elif len(retrieved_props) == 1:
                p0 = retrieved_props[0]
                pending_appt["property_id"] = p0["property_id"]
                pending_appt["property_title"] = p0.get("title")
                pending_appt["property_location"] = p0.get("location")
                active_prop = p0["property_id"]
            else:
                opt_summaries = []
                for idx, p in enumerate(retrieved_props[:3], 1):
                    opt_summaries.append(f"option {idx} in {p.get('location', 'Dubai')} ({p.get('property_id')})")
                opts_str = ", ".join(opt_summaries)
                return _finish(
                    f"Which apartment would you like to book your appointment for? We have {opts_str}, or you can provide a property reference code.",
                    requires_followup=True,
                    booking_step="collect_property",
                    pending_appointment=pending_appt,
                )
        else:
            return _finish(
                "Which apartment would you like to book your appointment for? You can tell me a community name (e.g. Dubai Marina, Downtown) or a reference code like EV-001.",
                requires_followup=True,
                booking_step="collect_property",
                pending_appointment=pending_appt,
            )

    # Ensure property_id is set from active_property_id fallback
    if not pending_appt.get("property_id") and active_prop:
        pending_appt["property_id"] = active_prop

    # Parse date/time from current message
    parsed = parse_appointment_datetime(user_msg)
    if parsed["date"] and not pending_appt.get("date"):
        pending_appt["date"] = parsed["date"]
    if parsed["time"] and not pending_appt.get("time"):
        pending_appt["time"] = parsed["time"]

    # Step: Collect date
    if not pending_appt.get("date"):
        prop_name = pending_appt.get("property_title") or f"property {pending_appt.get('property_id')}"
        return _finish(
            f"When would you like to visit {prop_name}? "
            f"Please provide your preferred date and time (e.g., 'tomorrow at 11 AM').",
            requires_followup=True,
            booking_step="collect_date_time",
            pending_appointment=pending_appt,
        )

    # Step: Collect time
    alt_slots = pending_appt.get("alternative_slots") or []
    if alt_slots and any(w in lower for w in ["any", "first", "either", "whichever", "option 1", "choice 1", "available"]):
        pending_appt["date"] = alt_slots[0]["date"]
        pending_appt["time"] = alt_slots[0]["time"]

    if not pending_appt.get("time"):
        prop_name = pending_appt.get("property_title") or f"property {pending_appt.get('property_id')}"
        return _finish(
            f"What time would you prefer on {pending_appt['date']} for {prop_name}? "
            f"Our viewing hours are 09:00–18:00 (e.g., '10 AM', '14:00').",
            requires_followup=True,
            booking_step="collect_time",
            pending_appointment=pending_appt,
        )

    # Step 5 & 6: Check availability & offer alternatives
    if booking_step != "confirm":
        avail = check_availability(
            pending_appt["property_id"],
            pending_appt["date"],
            pending_appt["time"],
        )
        tools_used.append("check_appointment_availability")
        if not avail.available:
            alt_text = ""
            if avail.alternative_slots:
                alt_lines = [f"• {s.date} at {s.time}" for s in avail.alternative_slots]
                alt_text = "\n\nAvailable alternatives:\n" + "\n".join(alt_lines)
                pending_appt["alternative_slots"] = [{"date": s.date, "time": s.time} for s in avail.alternative_slots]
            # Reset only time so the chosen date is preserved
            pending_appt.pop("time", None)
            return _finish(
                f"Sorry, that slot is not available: {avail.conflict_reason}{alt_text}\n\n"
                f"Please choose one of the available times or suggest another time on {pending_appt.get('date', 'that day')}.",
                requires_followup=True,
                booking_step="collect_time",
                pending_appointment=pending_appt,
            )

        # Before presenting confirmation, collect missing contact details
        if not pending_appt.get("full_name"):
            return _finish(
                f"Great! The slot on {pending_appt['date']} at {pending_appt['time']} is available. "
                f"Before I can confirm your viewing, could you please share your full name?",
                requires_followup=True,
                booking_step="collect_name",
                pending_appointment=pending_appt,
            )
        if not pending_appt.get("phone"):
            return _finish(
                f"Thank you, {pending_appt['full_name']}! What is your phone number?",
                requires_followup=True,
                booking_step="collect_phone",
                pending_appointment=pending_appt,
            )
        if not pending_appt.get("email") and not (pending_appt.get("phone") and pending_appt.get("full_name") and pending_appt.get("date") and pending_appt.get("time")):
            return _finish(
                "Thank you! And what is your email address so we can send you the confirmation details?",
                requires_followup=True,
                booking_step="collect_email",
                pending_appointment=pending_appt,
            )

        # Step 8: Present confirmation summary
        prop_label = pending_appt.get("property_title") or f"Property {pending_appt['property_id']}"
        loc_label = f" in {pending_appt['property_location']}" if pending_appt.get("property_location") else ""
        cust_name = pending_appt.get("full_name") or "Valued Client"
        cust_phone = pending_appt.get("phone") or "Provided on call"
        cust_email = pending_appt.get("email") or "Provided on call"

        return _finish(
            f"I'd like to confirm your viewing appointment:\n\n"
            f"  Property : {prop_label}{loc_label} ({pending_appt['property_id']})\n"
            f"  Date     : {pending_appt['date']}\n"
            f"  Time     : {pending_appt['time']}\n"
            f"  Name     : {cust_name}\n"
            f"  Phone    : {cust_phone}\n"
            f"  Email    : {cust_email}\n"
            f"  Duration : 30 minutes\n\n"
            f"Would you like me to confirm this booking? (Yes/No)",
            requires_followup=True,
            booking_step="confirm",
            pending_appointment=pending_appt,
        )

    # Step 9, 10, 11: Confirm, Create after confirmation, Verify backend
    if booking_step == "confirm":
        affirmatives = {"yes", "yep", "yeah", "confirm", "sure", "proceed", "book it", "yes please", "go ahead", "confirmed", "please confirm", "that works"}
        if lower in affirmatives or "confirm" in lower or lower.startswith("yes"):
            appt_in = AppointmentCreate(
                customer_id=cust_id,
                conversation_id=conv_id,
                property_id=pending_appt["property_id"],
                appointment_date=pending_appt["date"],
                appointment_time=pending_appt["time"],
            )
            record = create_appointment(appt_in)
            confirmed = confirm_appointment(record.appointment_id)
            tools_used.extend(["create_appointment", "confirm_appointment"])

            # Backend verification: verify booking confirmed in database
            if not confirmed or confirmed.status.value != "confirmed":
                return _finish(
                    "We encountered an issue confirming your appointment in our system. Please try again or speak with an agent.",
                    booking_step="done",
                    pending_appointment=None,
                )

            # Generate confirmation email
            email = generate_confirmation_email(confirmed.appointment_id)
            email_note = ""
            if email:
                email_note = f"\n\nA confirmation email has been generated (Email ID: {email.email_id}) [local demo — no real email sent]."

            # Phase 11: Trigger Appointment Follow-up Workflow & update memory
            try:
                from app.models.workflow import WorkflowAction, WorkflowCreate, WorkflowTrigger
                from app.services.workflow_service import create_workflow, init_workflow_db
                init_workflow_db()
                create_workflow(WorkflowCreate(
                    customer_id=cust_id,
                    trigger=WorkflowTrigger.appointment_confirmed,
                    action=WorkflowAction.create_follow_up_task,
                    payload={
                        "customer_id": cust_id,
                        "appointment_id": confirmed.appointment_id,
                        "property_id": confirmed.property_id,
                        "appointment_date": confirmed.appointment_date,
                        "appointment_time": confirmed.appointment_time,
                        "note": f"Viewing follow-up for appointment {confirmed.appointment_id}",
                    },
                ))
            except Exception as wf_exc:
                logger.warning(f"Failed to create appointment workflow: {wf_exc}")

            if cust_id:
                try:
                    from app.services.memory_service import update_customer_memory
                    update_customer_memory(cust_id, {
                        "preferences": {
                            "appointment_history": [f"{confirmed.appointment_date} {confirmed.appointment_time}"],
                            "previously_discussed_properties": [confirmed.property_id],
                        }
                    })
                except Exception as mem_exc:
                    logger.warning(f"Failed to record appointment in memory: {mem_exc}")

            cust_name = pending_appt.get("full_name") or "Valued Client"
            return _finish(
                f"Thank you for calling EstateVoice Realty! Your viewing appointment has been confirmed!\n\n"
                f"  Appointment ID : {confirmed.appointment_id}\n"
                f"  Property       : {confirmed.property_id}\n"
                f"  Date           : {confirmed.appointment_date}\n"
                f"  Time           : {confirmed.appointment_time}\n"
                f"  Name           : {cust_name}\n"
                f"  Status         : Confirmed{email_note}\n\n"
                f"Please arrive 5 minutes early with a valid Emirates ID or passport. Thank you for calling, and have a wonderful day! Goodbye.",
                appointment_id=confirmed.appointment_id,
                appointment_status="confirmed",
                booking_step="done",
                pending_appointment=None,
                call_ended=True,
            )
        else:
            # Declined
            return _finish(
                "No problem! The appointment has not been booked. "
                "Let me know if you'd like to choose a different time or if there's anything else I can help with.",
                booking_step="done",
                pending_appointment=None,
            )

    # Fallback
    return _finish(
        "I can help you book, reschedule, or cancel a property viewing. What would you like to do?",
        booking_step="",
        pending_appointment=None,
    )
