"""
tools.py — EstateVoice AI Phase 5

Wraps existing Phase 2 property services and Phase 3 RAG retriever into
clean, reusable agent tools. Does NOT recreate data or duplicate search logic.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.models.property import AvailabilityStatus, PropertyFilter, PropertyType, TransactionType
from app.rag.retriever import retrieve
from app.services.property_service import (
    filter_properties_by_constraints,
    get_property_by_id,
    hybrid_search_properties,
    search_properties,
)
from app.services.customer_service import (
    create_customer,
    create_escalation,
    get_customer_by_conversation_id,
    get_customer_by_id,
    update_customer,
)
from app.models.customer import (
    CustomerCreate,
    CustomerUpdate,
    EscalationCreate,
    EscalationPriority,
    EscalationReason,
)
from app.services.appointment_service import (
    cancel_appointment,
    check_availability,
    confirm_appointment,
    create_appointment,
    generate_confirmation_email,
    get_appointment_by_id,
    get_appointments_by_conversation,
    reschedule_appointment,
)
from app.models.appointment import AppointmentCreate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool A: Property Search
# ---------------------------------------------------------------------------

def property_search_tool(params: Dict[str, Any], limit: int = 10, offset: int = 0) -> Dict[str, Any]:
    """
    Search the existing Phase 2 property database using structured filters.
    Retrieves all matching records internally, tracks total_matches separately from
    displayed results, and prevents duplicate listings.

    Supports:
      - location (case-insensitive substring)
      - min_price, max_price (float)
      - transaction_type ("buy" or "rent")
      - property_type ("apartment", "villa", "townhouse", "penthouse", "studio")
      - bedrooms (int, 0 for studio)
      - furnished (bool)
      - availability_status ("available", "rented", "sold", "under_offer")

    Returns:
      {
        "status": "ok",
        "total_matches": int,
        "count": int,
        "properties": list[dict],
        "all_matching_ids": list[str],
        "applied_filters": dict
      }
    """
    clean_params: Dict[str, Any] = {}
    valid_property_types = {"apartment", "villa", "townhouse", "penthouse", "studio"}
    valid_transaction_types = {"buy", "rent"}
    valid_statuses = {"available", "rented", "sold", "under_offer"}

    def _empty_result(applied: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "ok",
            "total_matches": 0,
            "count": 0,
            "properties": [],
            "all_matching_ids": [],
            "applied_filters": {k: str(v) for k, v in applied.items()},
        }

    if params.get("location"):
        clean_params["location"] = str(params["location"]).strip()
    if params.get("min_price") is not None:
        try:
            clean_params["min_price"] = float(params["min_price"])
        except (ValueError, TypeError):
            pass
    if params.get("max_price") is not None:
        try:
            clean_params["max_price"] = float(params["max_price"])
        except (ValueError, TypeError):
            pass
    if params.get("transaction_type") is not None and str(params.get("transaction_type")).strip():
        tt = str(params["transaction_type"]).strip().lower()
        if tt not in valid_transaction_types:
            return _empty_result({**clean_params, "transaction_type": tt})
        clean_params["transaction_type"] = TransactionType(tt)
    if params.get("property_type") is not None and str(params.get("property_type")).strip():
        pt = str(params["property_type"]).strip().lower()
        if pt not in valid_property_types:
            return _empty_result({**clean_params, "property_type": pt})
        clean_params["property_type"] = PropertyType(pt)
    if params.get("bedrooms") is not None:
        try:
            clean_params["bedrooms"] = int(params["bedrooms"])
        except (ValueError, TypeError):
            pass
    if params.get("furnished") is not None:
        if isinstance(params["furnished"], bool):
            clean_params["furnished"] = params["furnished"]
        elif str(params["furnished"]).lower() in ("true", "yes", "1"):
            clean_params["furnished"] = True
        elif str(params["furnished"]).lower() in ("false", "no", "0"):
            clean_params["furnished"] = False
    if params.get("availability_status") is not None and str(params.get("availability_status")).strip():
        st = str(params["availability_status"]).strip().lower()
        if st not in valid_statuses:
            return _empty_result({**clean_params, "availability_status": st})
        clean_params["availability_status"] = AvailabilityStatus(st)

    extra_constraints: Dict[str, Any] = {}
    if params.get("bathrooms") is not None:
        try:
            extra_constraints["bathrooms"] = int(params["bathrooms"])
        except (ValueError, TypeError):
            pass

    filter_obj = PropertyFilter(**clean_params)
    all_matching = search_properties(filter_obj)
    if extra_constraints:
        all_matching = filter_properties_by_constraints(all_matching, extra_constraints)

    raw_query = params.get("query") or params.get("user_query")
    if raw_query and all_matching:
        ranked = hybrid_search_properties(filter_obj, query=str(raw_query), limit=len(all_matching))
        if extra_constraints:
            ranked = filter_properties_by_constraints(ranked, extra_constraints)
        unique_results = filter_properties_by_constraints(ranked, {**clean_params, **extra_constraints})
    else:
        unique_results = filter_properties_by_constraints(all_matching, {**clean_params, **extra_constraints})

    total_matches = len(unique_results)
    start_idx = max(0, offset)
    slice_end = start_idx + limit if limit > 0 else total_matches
    displayed = [p.model_dump() for p in unique_results[start_idx:slice_end]]

    applied_all = {**clean_params, **extra_constraints}
    return {
        "status": "ok",
        "total_matches": total_matches,
        "count": len(displayed),
        "properties": displayed,
        "all_matching_ids": [p.property_id for p in unique_results],
        "applied_filters": {k: (v.value if hasattr(v, "value") else str(v)) for k, v in applied_all.items()},
    }


# ---------------------------------------------------------------------------
# Tool B: Property Details
# ---------------------------------------------------------------------------

def property_details_tool(property_id: str) -> Dict[str, Any]:
    """
    Retrieve full details for an existing property by its identifier (e.g. "EV-001").

    Returns:
      {
        "status": "ok" | "not_found",
        "found": bool,
        "property_id": str,
        "property": dict | None,
        "message": str
      }
    """
    clean_id = (property_id or "").strip().upper()
    prop = get_property_by_id(clean_id)

    if prop is None:
        return {
            "status": "not_found",
            "found": False,
            "property_id": clean_id,
            "property": None,
            "message": f"No property found in database with ID '{clean_id}'.",
        }

    return {
        "status": "ok",
        "found": True,
        "property_id": clean_id,
        "property": prop.model_dump(),
        "message": f"Successfully retrieved property {clean_id}.",
    }


# ---------------------------------------------------------------------------
# Tool C: RAG Knowledge Retrieval
# ---------------------------------------------------------------------------

def rag_knowledge_tool(
    query: str,
    top_k: int = 3,
    doc_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Query the Phase 3 RAG knowledge base for company documents, procedures, FAQs,
    and policies.

    Returns:
      {
        "status": "ok" | "error",
        "total_chunks": int,
        "chunks": list[dict],
        "documents": list[dict],
        "query": str
      }
    """
    try:
        results = retrieve(query=query, top_k=top_k, doc_type_filter=doc_type)
        return {
            "status": "ok",
            "total_chunks": len(results),
            "chunks": results,
            "documents": results,
            "query": query,
        }
    except Exception as exc:
        logger.error(f"RAG retrieval error in agent tool: {exc}")
        return {
            "status": "error",
            "total_chunks": 0,
            "chunks": [],
            "documents": [],
            "query": query,
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Tool D: Combined Execution
# ---------------------------------------------------------------------------

def combined_execution_tool(
    search_params: Dict[str, Any],
    knowledge_query: Optional[str] = None,
    rag_query: Optional[str] = None,
    rag_doc_type: Optional[str] = None,
    limit_properties: int = 3,
    rag_top_k: int = 2,
) -> Dict[str, Any]:
    """
    Executes both property search and company knowledge retrieval for multi-part requests.
    Supports either `knowledge_query` or `rag_query`.
    """
    target_query = knowledge_query or rag_query or ""
    prop_res = property_search_tool(search_params, limit=limit_properties)
    rag_res = rag_knowledge_tool(target_query, top_k=rag_top_k, doc_type=rag_doc_type)

    return {
        "status": "ok",
        "properties": prop_res["properties"],
        "total_properties_found": prop_res["total_matches"],
        "applied_property_filters": prop_res["applied_filters"],
        "documents": rag_res.get("documents", []),
        "chunks": rag_res.get("chunks", []),
        "knowledge_chunks": rag_res.get("chunks", []),
        "knowledge_query": target_query,
    }


# ---------------------------------------------------------------------------
# Tool E: Customer Profile Lookup (Phase 7)
# ---------------------------------------------------------------------------

def get_customer_profile_tool(
    customer_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Look up customer profile information and stored preferences from SQLite.
    Can be retrieved by customer_id or linked conversation_id.
    """
    profile = None
    if customer_id:
        profile = get_customer_by_id(customer_id.strip())
    elif conversation_id:
        profile = get_customer_by_conversation_id(conversation_id.strip())

    if not profile:
        return {
            "status": "not_found",
            "found": False,
            "customer_id": customer_id,
            "profile": None,
            "message": "Customer profile not found.",
        }

    return {
        "status": "ok",
        "found": True,
        "customer_id": profile.customer_id,
        "profile": profile.model_dump(),
        "message": f"Retrieved profile for customer {profile.customer_id}.",
    }


# ---------------------------------------------------------------------------
# Tool F: Customer Profile Update / Creation (Phase 7)
# ---------------------------------------------------------------------------

def update_customer_profile_tool(
    customer_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    updates: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Creates or updates customer profile and preferences. Automatically recalculates
    lead qualification score and category.
    """
    merged_data = dict(updates or {})
    merged_data.update(kwargs)

    existing = None
    if customer_id:
        existing = get_customer_by_id(customer_id.strip())
    elif conversation_id:
        existing = get_customer_by_conversation_id(conversation_id.strip())

    if existing:
        update_in = CustomerUpdate(**merged_data)
        updated = update_customer(existing.customer_id, update_in)
        if not updated:
            return {
                "status": "error",
                "customer_id": existing.customer_id,
                "profile": None,
                "lead_score": 0,
                "lead_category": "Low",
                "message": f"Failed to update customer {existing.customer_id}.",
            }
        return {
            "status": "ok",
            "customer_id": updated.customer_id,
            "profile": updated.model_dump(),
            "lead_score": updated.lead_score,
            "lead_category": updated.lead_category.value,
            "message": f"Updated profile for customer {updated.customer_id}.",
        }
    else:
        # Create new customer
        if conversation_id and "linked_conversation_id" not in merged_data:
            merged_data["linked_conversation_id"] = conversation_id
        create_in = CustomerCreate(**merged_data)
        created = create_customer(create_in)
        return {
            "status": "ok",
            "customer_id": created.customer_id,
            "profile": created.model_dump(),
            "lead_score": created.lead_score,
            "lead_category": created.lead_category.value,
            "message": f"Created new profile {created.customer_id}.",
        }


# ---------------------------------------------------------------------------
# Tool G: Lead Qualification (Phase 7)
# ---------------------------------------------------------------------------

def qualify_lead_tool(
    customer_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieves transparent 0–100 lead qualification score, category, and factor breakdown.
    """
    profile = None
    if customer_id:
        profile = get_customer_by_id(customer_id.strip())
    elif conversation_id:
        profile = get_customer_by_conversation_id(conversation_id.strip())

    if not profile:
        return {
            "status": "not_found",
            "customer_id": customer_id,
            "lead_score": 0,
            "lead_category": "Low",
            "breakdown": {},
            "message": "Customer profile not found for qualification.",
        }

    return {
        "status": "ok",
        "customer_id": profile.customer_id,
        "lead_score": profile.lead_score,
        "lead_category": profile.lead_category.value,
        "breakdown": profile.lead_score_breakdown or {},
        "message": f"Lead qualified: Score {profile.lead_score}/100 ({profile.lead_category.value}).",
    }


# ---------------------------------------------------------------------------
# Tool H: Human Escalation Creation (Phase 7)
# ---------------------------------------------------------------------------

def create_human_escalation_tool(
    conversation_id: str,
    reason: str,
    conversation_summary: str,
    customer_id: Optional[str] = None,
    priority: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Enqueues a human escalation ticket with priority assessment and context summary.
    """
    clean_prio = None
    if priority and priority.lower() in ("low", "medium", "high", "urgent"):
        clean_prio = EscalationPriority(priority.lower())

    clean_reason = EscalationReason.human_requested
    for r in EscalationReason:
        if r.value == reason or r.name == reason:
            clean_reason = r
            break

    escalation_in = EscalationCreate(
        conversation_id=conversation_id,
        customer_id=customer_id,
        reason=clean_reason,
        priority=clean_prio,
        conversation_summary=conversation_summary,
    )
    record = create_escalation(escalation_in)

    return {
        "status": "ok",
        "escalation_id": record.escalation_id,
        "conversation_id": record.conversation_id,
        "priority": record.priority.value,
        "escalation_status": record.status.value,
        "message": f"Human escalation ticket {record.escalation_id} created with priority {record.priority.value}.",
    }



# ---------------------------------------------------------------------------
# Tool I: Check Appointment Availability (Phase 8)
# ---------------------------------------------------------------------------

def check_appointment_availability_tool(
    property_id: str,
    date: str,
    time: str,
    duration: int = 30,
) -> Dict[str, Any]:
    """Check if a viewing slot is available for a property."""
    res = check_availability(property_id, date, time, duration)
    return res.model_dump()


# ---------------------------------------------------------------------------
# Tool J: Create Appointment (Phase 8)
# ---------------------------------------------------------------------------

def create_appointment_tool(
    property_id: str,
    date: str,
    time: str,
    customer_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    duration: int = 30,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a new viewing appointment (pending confirmation)."""
    appt_in = AppointmentCreate(
        customer_id=customer_id,
        conversation_id=conversation_id,
        property_id=property_id,
        appointment_date=date,
        appointment_time=time,
        duration=duration,
        customer_notes=notes,
    )
    record = create_appointment(appt_in)
    return {
        "status": "ok",
        "appointment": record.model_dump(),
        "appointment_id": record.appointment_id,
        "message": f"Appointment {record.appointment_id} created (pending confirmation).",
    }


# ---------------------------------------------------------------------------
# Tool K: Reschedule Appointment (Phase 8)
# ---------------------------------------------------------------------------

def reschedule_appointment_tool(
    appointment_id: str,
    new_date: str,
    new_time: str,
) -> Dict[str, Any]:
    """Reschedule an existing appointment to a new date/time."""
    record = reschedule_appointment(appointment_id, new_date, new_time)
    if not record:
        return {
            "status": "error",
            "appointment_id": appointment_id,
            "message": "Could not reschedule: appointment not found or new slot unavailable.",
        }
    return {
        "status": "ok",
        "appointment": record.model_dump(),
        "appointment_id": record.appointment_id,
        "message": f"Appointment {record.appointment_id} rescheduled to {new_date} at {new_time}.",
    }


# ---------------------------------------------------------------------------
# Tool L: Cancel Appointment (Phase 8)
# ---------------------------------------------------------------------------

def cancel_appointment_tool(appointment_id: str) -> Dict[str, Any]:
    """Cancel an appointment (preserves record with status=cancelled)."""
    record = cancel_appointment(appointment_id)
    if not record:
        return {
            "status": "error",
            "appointment_id": appointment_id,
            "message": "Appointment not found.",
        }
    return {
        "status": "ok",
        "appointment": record.model_dump(),
        "appointment_id": record.appointment_id,
        "message": f"Appointment {record.appointment_id} has been cancelled.",
    }


# ---------------------------------------------------------------------------
# Tool M: Get Appointment Details (Phase 8)
# ---------------------------------------------------------------------------

def get_appointment_tool(
    appointment_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve appointment details by ID or list appointments for a conversation."""
    if appointment_id:
        record = get_appointment_by_id(appointment_id.strip())
        if not record:
            return {
                "status": "not_found",
                "found": False,
                "appointment_id": appointment_id,
                "appointments": [],
                "message": "No appointment found with that ID.",
            }
        return {
            "status": "ok",
            "found": True,
            "appointment_id": record.appointment_id,
            "appointments": [record.model_dump()],
            "message": f"Found appointment {record.appointment_id}.",
        }
    elif conversation_id:
        records = get_appointments_by_conversation(conversation_id.strip())
        return {
            "status": "ok",
            "found": len(records) > 0,
            "appointment_id": records[0].appointment_id if records else None,
            "appointments": [r.model_dump() for r in records],
            "message": f"Found {len(records)} appointment(s).",
        }
    return {
        "status": "error",
        "found": False,
        "appointment_id": None,
        "appointments": [],
        "message": "Either appointment_id or conversation_id is required.",
    }
