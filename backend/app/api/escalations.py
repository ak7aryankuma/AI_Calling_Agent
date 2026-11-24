"""
escalations.py — EstateVoice AI Phase 7

FastAPI router for local human escalation queue management:
- POST /escalations: Create an escalation record (ticket) for human handoff.
- GET /escalations: List escalation tickets, optionally filtered by status.
- GET /escalations/{escalation_id}: Retrieve an escalation ticket by ID.
- PATCH /escalations/{escalation_id}: Update escalation status (assigned, resolved, closed) or priority.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, status

from app.models.customer import (
    EscalationCreate,
    EscalationRecord,
    EscalationStatus,
    EscalationUpdate,
)
from app.services.customer_service import (
    create_escalation,
    get_escalation_by_id,
    list_escalations,
    update_escalation,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/escalations", tags=["Escalations"])


@router.post(
    "",
    response_model=EscalationRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Create Escalation Ticket",
    description="Logs a new human escalation record when automated resolution is insufficient or requested.",
)
async def create_new_escalation(payload: EscalationCreate) -> EscalationRecord:
    try:
        record = create_escalation(payload)
        return record
    except Exception as exc:
        logger.exception(f"Error creating escalation: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create escalation ticket: {str(exc)}",
        )


@router.get(
    "",
    response_model=List[EscalationRecord],
    summary="List Escalation Tickets",
    description="Returns all logged escalation records, optionally filtered by status (pending, assigned, resolved, closed).",
)
async def get_all_escalations(
    status_filter: Optional[EscalationStatus] = Query(default=None, alias="status"),
) -> List[EscalationRecord]:
    try:
        return list_escalations(status=status_filter)
    except Exception as exc:
        logger.exception(f"Error listing escalations: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list escalations: {str(exc)}",
        )


@router.get(
    "/{escalation_id}",
    response_model=EscalationRecord,
    summary="Get Escalation Ticket",
    description="Retrieves a specific escalation ticket by ID.",
)
async def get_escalation(escalation_id: str) -> EscalationRecord:
    clean_id = (escalation_id or "").strip()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="escalation_id cannot be empty.",
        )

    record = get_escalation_by_id(clean_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Escalation ticket '{clean_id}' was not found.",
        )
    return record


@router.patch(
    "/{escalation_id}",
    response_model=EscalationRecord,
    summary="Update Escalation Ticket",
    description="Updates the status (assigned, resolved, closed) or priority of an escalation ticket.",
)
async def update_escalation_ticket(
    escalation_id: str,
    payload: EscalationUpdate,
) -> EscalationRecord:
    clean_id = (escalation_id or "").strip()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="escalation_id cannot be empty.",
        )

    updated = update_escalation(clean_id, payload)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Escalation ticket '{clean_id}' was not found.",
        )
    return updated
