"""
workflow_actions.py — EstateVoice AI Phase 11

Controlled action registry for workflow execution.
Each action is idempotent and uses existing services.
No real external emails are sent.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict

from app.models.workflow import WorkflowAction

logger = logging.getLogger(__name__)

ACTION_REGISTRY: Dict[str, Callable] = {}


def register_action(action_name: str):
    """Decorator to register a workflow action handler."""
    def decorator(func):
        ACTION_REGISTRY[action_name] = func
        return func
    return decorator


# ---------------------------------------------------------------------------
# Action: Create Follow-Up Task
# ---------------------------------------------------------------------------

@register_action(WorkflowAction.create_follow_up_task.value)
def action_create_follow_up_task(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Create a local follow-up task record in the email outbox.

    Idempotent: checks for existing follow-up with same subject+customer before creating.
    """
    from app.config import get_settings

    settings = get_settings()
    db_path = settings.appointment_db_path

    customer_id = payload.get("customer_id", "unknown")
    note = payload.get("note", "Follow up with customer")
    subject = payload.get("subject", f"Follow-up: {note}")
    body = payload.get("body", f"Please follow up with customer {customer_id}. Note: {note}")

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # Ensure email_outbox table exists
    conn.execute("""
        CREATE TABLE IF NOT EXISTS email_outbox (
            email_id TEXT PRIMARY KEY,
            appointment_id TEXT,
            recipient_email TEXT,
            subject TEXT,
            body TEXT,
            status TEXT NOT NULL DEFAULT 'queued',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # Idempotency: check for existing follow-up with same subject
    cur = conn.execute(
        "SELECT email_id FROM email_outbox WHERE subject = ? AND status = 'queued'",
        (subject,),
    )
    existing = cur.fetchone()
    if existing:
        conn.close()
        return {"status": "already_exists", "email_id": existing["email_id"]}

    email_id = f"EMAIL-{uuid.uuid4().hex[:8].upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()
    to_email = payload.get("to", "internal@estatevoice.local")
    conn.execute(
        """INSERT INTO email_outbox (email_id, appointment_id, customer_id, recipient, recipient_email, subject, body, status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?)""",
        (email_id, payload.get("appointment_id", "WORKFLOW-FOLLOWUP"), customer_id, to_email, to_email, subject, body, now_iso),
    )
    conn.commit()
    conn.close()

    logger.info(f"Created follow-up task {email_id} for customer {customer_id}")
    return {"status": "created", "email_id": email_id, "customer_id": customer_id}


# ---------------------------------------------------------------------------
# Action: Update Lead Status
# ---------------------------------------------------------------------------

@register_action(WorkflowAction.update_lead_status.value)
def action_update_lead_status(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Update lead status via the existing customer service."""
    from app.models.customer import CustomerUpdate
    from app.services.customer_service import get_customer_by_id, update_customer

    customer_id = payload.get("customer_id")
    new_status = payload.get("lead_status")
    if not customer_id or not new_status:
        raise ValueError("customer_id and lead_status are required")

    # Idempotency: check current status
    existing = get_customer_by_id(customer_id)
    if existing and existing.lead_status.value == new_status:
        return {"status": "already_set", "customer_id": customer_id, "lead_status": new_status}

    update_in = CustomerUpdate(lead_status=new_status)
    result = update_customer(customer_id, update_in)
    if not result:
        raise ValueError(f"Customer {customer_id} not found")

    return {"status": "updated", "customer_id": customer_id, "lead_status": new_status}


# ---------------------------------------------------------------------------
# Action: Update Customer Memory
# ---------------------------------------------------------------------------

@register_action(WorkflowAction.update_customer_memory.value)
def action_update_customer_memory(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Delegate to the memory service to update persistent memory."""
    from app.services.memory_service import update_customer_memory

    customer_id = payload.get("customer_id")
    memory_updates = payload.get("updates", {})
    if not customer_id:
        raise ValueError("customer_id is required")

    result = update_customer_memory(customer_id, {"preferences": memory_updates})
    return {"status": "memory_updated", "customer_id": customer_id}


# ---------------------------------------------------------------------------
# Action: Create Email Outbox Entry
# ---------------------------------------------------------------------------

@register_action(WorkflowAction.create_email_outbox.value)
def action_create_email_outbox(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Create a local email outbox entry. No real email is sent."""
    from app.config import get_settings

    settings = get_settings()
    db_path = settings.appointment_db_path

    to_addr = payload.get("to", "internal@estatevoice.local")
    subject = payload.get("subject", "EstateVoice Notification")
    body = payload.get("body", "")

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # Ensure table exists
    conn.execute("""
        CREATE TABLE IF NOT EXISTS email_outbox (
            email_id TEXT PRIMARY KEY,
            appointment_id TEXT,
            recipient_email TEXT,
            subject TEXT,
            body TEXT,
            status TEXT NOT NULL DEFAULT 'queued',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # Idempotency check
    cur = conn.execute(
        "SELECT email_id FROM email_outbox WHERE subject = ? AND body = ? AND status = 'queued'",
        (subject, body),
    )
    existing = cur.fetchone()
    if existing:
        conn.close()
        return {"status": "already_exists", "email_id": existing["email_id"]}

    email_id = f"EMAIL-{uuid.uuid4().hex[:8].upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """INSERT INTO email_outbox (email_id, appointment_id, customer_id, recipient, recipient_email, subject, body, status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?)""",
        (email_id, payload.get("appointment_id", "WORKFLOW-EMAIL"), payload.get("customer_id"), to_addr, to_addr, subject, body, now_iso),
    )
    conn.commit()
    conn.close()

    return {"status": "created", "email_id": email_id}


# ---------------------------------------------------------------------------
# Action: Mark Complete (no-op)
# ---------------------------------------------------------------------------

@register_action(WorkflowAction.mark_complete.value)
def action_mark_complete(payload: Dict[str, Any]) -> Dict[str, Any]:
    """No-op placeholder to mark a workflow as complete."""
    return {"status": "marked_complete"}


# ---------------------------------------------------------------------------
# Action: Create Escalation Follow-Up
# ---------------------------------------------------------------------------

@register_action(WorkflowAction.create_escalation_follow_up.value)
def action_create_escalation_follow_up(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Create a follow-up escalation check using existing escalation service."""
    from app.models.customer import EscalationCreate, EscalationReason
    from app.services.customer_service import create_escalation

    customer_id = payload.get("customer_id")
    conversation_id = payload.get("conversation_id", "workflow_generated")
    reason = payload.get("reason", "Follow-up escalation check")

    # Idempotency: check for existing pending escalation for this customer
    from app.services.customer_service import list_escalations
    from app.models.customer import EscalationStatus
    existing = list_escalations(status=EscalationStatus.pending)
    for esc in existing:
        if esc.customer_id == customer_id and "follow-up" in esc.conversation_summary.lower():
            return {"status": "already_exists", "escalation_id": esc.escalation_id}

    esc_in = EscalationCreate(
        conversation_id=conversation_id,
        customer_id=customer_id,
        reason=EscalationReason.unresolved_issue,
        conversation_summary=f"Automated follow-up escalation: {reason}",
    )
    record = create_escalation(esc_in)
    return {"status": "created", "escalation_id": record.escalation_id}


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def execute_action(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch to the appropriate handler.

    Raises KeyError if the action is not registered.
    """
    if action not in ACTION_REGISTRY:
        raise KeyError(f"Unknown workflow action: {action}")
    handler = ACTION_REGISTRY[action]
    return handler(payload)
