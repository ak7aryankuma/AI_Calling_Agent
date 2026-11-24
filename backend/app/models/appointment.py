"""
appointment.py — EstateVoice AI Phase 8

Pydantic models and enums for appointment scheduling, availability checking,
and local email outbox.
"""

from __future__ import annotations

import enum
from datetime import date, datetime, time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AppointmentStatus(str, enum.Enum):
    requested = "requested"
    pending_confirmation = "pending_confirmation"
    confirmed = "confirmed"
    cancelled = "cancelled"
    completed = "completed"


class EmailOutboxStatus(str, enum.Enum):
    queued = "queued"
    previewed = "previewed"
    sent_simulated = "sent_simulated"
    failed = "failed"


# ---------------------------------------------------------------------------
# Appointment Models
# ---------------------------------------------------------------------------

class AppointmentCreate(BaseModel):
    """Input schema for creating a new appointment."""
    customer_id: Optional[str] = None
    conversation_id: Optional[str] = None
    property_id: str = Field(..., min_length=1)
    appointment_date: str = Field(..., description="Date in YYYY-MM-DD format.")
    appointment_time: str = Field(..., description="Time in HH:MM format (24h).")
    duration: int = Field(default=30, ge=15, le=120)
    customer_notes: Optional[str] = None


class AppointmentUpdate(BaseModel):
    """Input schema for updating an appointment (reschedule/cancel)."""
    appointment_date: Optional[str] = None
    appointment_time: Optional[str] = None
    duration: Optional[int] = Field(default=None, ge=15, le=120)
    status: Optional[AppointmentStatus] = None
    customer_notes: Optional[str] = None


class AppointmentRecord(BaseModel):
    """Full appointment record as persisted in SQLite."""
    appointment_id: str
    customer_id: Optional[str] = None
    conversation_id: Optional[str] = None
    property_id: str
    appointment_date: str
    appointment_time: str
    duration: int = 30
    status: AppointmentStatus = AppointmentStatus.pending_confirmation
    customer_notes: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


# ---------------------------------------------------------------------------
# Availability Models
# ---------------------------------------------------------------------------

class AvailabilitySlot(BaseModel):
    """A single available time slot."""
    date: str
    time: str
    duration: int = 30


class AvailabilityCheckResponse(BaseModel):
    """Response from an availability check."""
    available: bool
    property_id: str
    requested_date: str
    requested_time: str
    duration: int = 30
    conflict_reason: Optional[str] = None
    alternative_slots: List[AvailabilitySlot] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Email Outbox Models
# ---------------------------------------------------------------------------

class EmailRecord(BaseModel):
    """Local email outbox record — no real SMTP."""
    email_id: str
    appointment_id: str
    recipient_email: Optional[str] = None
    subject: str = ""
    body: str = ""
    status: EmailOutboxStatus = EmailOutboxStatus.queued
    created_at: str = ""
