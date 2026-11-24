"""
appointments.py — EstateVoice AI Phase 8

FastAPI router for local appointment scheduling, availability verification,
and simulated local email outbox inspection.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, status

from app.models.appointment import (
    AppointmentCreate,
    AppointmentRecord,
    AppointmentUpdate,
    AvailabilityCheckResponse,
    EmailRecord,
)
from app.services.appointment_service import (
    cancel_appointment,
    check_availability,
    confirm_appointment,
    create_appointment,
    generate_confirmation_email,
    get_appointment_by_id,
    get_appointments_by_conversation,
    get_appointments_by_customer,
    get_email_by_id,
    get_emails_by_appointment,
    reschedule_appointment,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Appointments & Email Outbox"])


# ---------------------------------------------------------------------------
# Availability Checking Endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/appointments/availability",
    response_model=AvailabilityCheckResponse,
    summary="Check Viewing Availability",
    description="Check whether a proposed viewing slot is available or retrieve alternative slots.",
)
async def check_viewing_availability(
    property_id: str = Query(..., description="Target property identifier (e.g. EV-001)."),
    date: str = Query(..., description="Target date in YYYY-MM-DD format."),
    time: str = Query(..., description="Target time in HH:MM format (24-hour)."),
    duration: int = Query(default=30, ge=15, le=120, description="Duration in minutes."),
) -> AvailabilityCheckResponse:
    try:
        return check_availability(property_id, date, time, duration)
    except Exception as exc:
        logger.exception(f"Error checking availability: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to check availability: {str(exc)}",
        )


# ---------------------------------------------------------------------------
# Appointments CRUD Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/appointments",
    response_model=AppointmentRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Create Viewing Appointment",
    description="Creates a local viewing appointment. Requires subsequent confirmation before finalization.",
)
async def create_new_appointment(payload: AppointmentCreate) -> AppointmentRecord:
    try:
        record = create_appointment(payload)
        return record
    except Exception as exc:
        logger.exception(f"Error creating appointment: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create appointment: {str(exc)}",
        )


@router.get(
    "/appointments/{appointment_id}",
    response_model=AppointmentRecord,
    summary="Get Appointment Details",
    description="Retrieves a specific appointment record by its unique ID.",
)
async def get_appointment_details(appointment_id: str) -> AppointmentRecord:
    record = get_appointment_by_id(appointment_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Appointment '{appointment_id}' not found.",
        )
    return record


@router.patch(
    "/appointments/{appointment_id}",
    response_model=AppointmentRecord,
    summary="Update or Reschedule Appointment",
    description="Updates or reschedules an appointment to a new date/time if available.",
)
async def update_or_reschedule_appointment(
    appointment_id: str,
    payload: AppointmentUpdate,
) -> AppointmentRecord:
    existing = get_appointment_by_id(appointment_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Appointment '{appointment_id}' not found.",
        )

    if payload.appointment_date and payload.appointment_time:
        rescheduled = reschedule_appointment(
            appointment_id,
            payload.appointment_date,
            payload.appointment_time,
        )
        if not rescheduled:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Proposed slot is unavailable or outside business hours.",
            )
        return rescheduled

    if payload.status:
        if payload.status.value == "confirmed":
            confirmed = confirm_appointment(appointment_id)
            if confirmed:
                generate_confirmation_email(appointment_id)
                return confirmed
        elif payload.status.value == "cancelled":
            cancelled = cancel_appointment(appointment_id)
            if cancelled:
                return cancelled

    record = get_appointment_by_id(appointment_id)
    return record  # type: ignore[return-value]


@router.delete(
    "/appointments/{appointment_id}",
    response_model=AppointmentRecord,
    summary="Cancel Appointment",
    description="Cancels an appointment while preserving historical records (status=cancelled).",
)
async def cancel_existing_appointment(appointment_id: str) -> AppointmentRecord:
    record = cancel_appointment(appointment_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Appointment '{appointment_id}' not found.",
        )
    return record


@router.get(
    "/appointments/customer/{customer_id}",
    response_model=List[AppointmentRecord],
    summary="List Customer Appointments",
    description="Retrieves all appointment records associated with a specific customer ID.",
)
async def list_customer_appointments(customer_id: str) -> List[AppointmentRecord]:
    return get_appointments_by_customer(customer_id)


@router.get(
    "/appointments/conversation/{conversation_id}",
    response_model=List[AppointmentRecord],
    summary="List Conversation Appointments",
    description="Retrieves all appointment records linked to a specific conversation thread.",
)
async def list_conversation_appointments(conversation_id: str) -> List[AppointmentRecord]:
    return get_appointments_by_conversation(conversation_id)


# ---------------------------------------------------------------------------
# Email Outbox Endpoints (Simulated Local Demo)
# ---------------------------------------------------------------------------

@router.get(
    "/email-outbox/{email_id}",
    response_model=EmailRecord,
    summary="Get Outbox Email Record",
    description="Inspect a simulated email confirmation record from the local outbox table.",
)
async def get_outbox_email(email_id: str) -> EmailRecord:
    record = get_email_by_id(email_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Email '{email_id}' not found in local outbox.",
        )
    return record


@router.get(
    "/email-outbox/appointment/{appointment_id}",
    response_model=List[EmailRecord],
    summary="List Outbox Emails for Appointment",
    description="List all simulated email notifications generated for an appointment.",
)
async def list_appointment_emails(appointment_id: str) -> List[EmailRecord]:
    return get_emails_by_appointment(appointment_id)
