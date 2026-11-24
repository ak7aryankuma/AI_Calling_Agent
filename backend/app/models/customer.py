"""
customer.py — EstateVoice AI Phase 7

Pydantic schemas and enums for customer profile management, privacy consent,
lead qualification scoring, and human escalation records.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class CustomerIntent(str, Enum):
    buy = "buy"
    rent = "rent"
    investment = "investment"
    general = "general"


class PreferredContactMethod(str, Enum):
    phone = "phone"
    email = "email"
    whatsapp = "whatsapp"
    any = "any"


class ConsentStatus(str, Enum):
    not_requested = "not_requested"
    granted = "granted"
    declined = "declined"
    withdrawn = "withdrawn"


class LeadCategory(str, Enum):
    low = "Low"
    medium = "Medium"
    high = "High"
    very_high = "Very High"


class LeadStatus(str, Enum):
    new = "new"
    contacted = "contacted"
    qualified = "qualified"
    escalated = "escalated"
    closed = "closed"


class EscalationReason(str, Enum):
    human_requested = "human_requested"
    high_priority_lead = "high_priority_lead"
    customer_complaint = "customer_complaint"
    unresolved_issue = "unresolved_issue"
    other = "other"


class EscalationPriority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    urgent = "urgent"


class EscalationStatus(str, Enum):
    pending = "pending"
    assigned = "assigned"
    in_progress = "in_progress"
    resolved = "resolved"
    cancelled = "cancelled"
    closed = "closed"


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
PHONE_REGEX = re.compile(r"^\+?[0-9\s\-()]{7,20}$")


def validate_email_str(value: Optional[str]) -> Optional[str]:
    """Validates email format if provided."""
    if value is None:
        return None
    val = value.strip().lower()
    if not val:
        return None
    if not EMAIL_REGEX.match(val):
        raise ValueError(f"Invalid email address format: '{val}'")
    return val


def validate_phone_str(value: Optional[str]) -> Optional[str]:
    """Validates international/local phone number format."""
    if value is None:
        return None
    val = value.strip()
    if not val:
        return None
    digits = re.sub(r"\D", "", val)
    if len(digits) < 7 or len(digits) > 16:
        raise ValueError(f"Phone number must contain between 7 and 16 digits (got {len(digits)}): '{val}'")
    if not PHONE_REGEX.match(val):
        raise ValueError(f"Invalid phone number format: '{val}'")
    return val


# ---------------------------------------------------------------------------
# Customer Models
# ---------------------------------------------------------------------------

class CustomerCreate(BaseModel):
    """Schema for creating a customer record."""

    full_name: Optional[str] = Field(default=None, max_length=120)
    phone: Optional[str] = Field(default=None)
    email: Optional[str] = Field(default=None)
    preferred_contact_method: Optional[PreferredContactMethod] = Field(default=PreferredContactMethod.any)

    intent: Optional[CustomerIntent] = Field(default=None)
    property_type: Optional[str] = Field(default=None)
    preferred_location: Optional[str] = Field(default=None)
    min_budget: Optional[float] = Field(default=None, ge=0)
    max_budget: Optional[float] = Field(default=None, ge=0)
    bedrooms: Optional[int] = Field(default=None, ge=0, le=15)
    additional_requirements: Optional[str] = Field(default=None)
    timeline: Optional[str] = Field(default=None)

    consent_status: ConsentStatus = Field(default=ConsentStatus.not_requested)
    linked_conversation_id: Optional[str] = Field(default=None)

    @field_validator("email")
    @classmethod
    def check_email(cls, v: Optional[str]) -> Optional[str]:
        return validate_email_str(v)

    @field_validator("phone")
    @classmethod
    def check_phone(cls, v: Optional[str]) -> Optional[str]:
        return validate_phone_str(v)

    @model_validator(mode="after")
    def validate_budget_range(self) -> CustomerCreate:
        if self.min_budget is not None and self.max_budget is not None:
            if self.min_budget > self.max_budget:
                raise ValueError(
                    f"min_budget ({self.min_budget:,.0f}) cannot exceed max_budget ({self.max_budget:,.0f})."
                )
        return self


class CustomerUpdate(BaseModel):
    """Schema for updating an existing customer record (partial updates)."""

    full_name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    preferred_contact_method: Optional[PreferredContactMethod] = None

    intent: Optional[CustomerIntent] = None
    property_type: Optional[str] = None
    preferred_location: Optional[str] = None
    min_budget: Optional[float] = Field(default=None, ge=0)
    max_budget: Optional[float] = Field(default=None, ge=0)
    bedrooms: Optional[int] = Field(default=None, ge=0, le=15)
    additional_requirements: Optional[str] = None
    timeline: Optional[str] = None

    consent_status: Optional[ConsentStatus] = None
    lead_status: Optional[LeadStatus] = None

    @field_validator("email")
    @classmethod
    def check_email(cls, v: Optional[str]) -> Optional[str]:
        return validate_email_str(v)

    @field_validator("phone")
    @classmethod
    def check_phone(cls, v: Optional[str]) -> Optional[str]:
        return validate_phone_str(v)

    @model_validator(mode="after")
    def validate_budget_range(self) -> CustomerUpdate:
        if self.min_budget is not None and self.max_budget is not None:
            if self.min_budget > self.max_budget:
                raise ValueError(
                    f"min_budget ({self.min_budget:,.0f}) cannot exceed max_budget ({self.max_budget:,.0f})."
                )
        return self


class CustomerProfile(BaseModel):
    """Complete customer representation with lead score and timestamps."""

    customer_id: str
    full_name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    preferred_contact_method: PreferredContactMethod = PreferredContactMethod.any

    intent: Optional[CustomerIntent] = None
    property_type: Optional[str] = None
    preferred_location: Optional[str] = None
    min_budget: Optional[float] = None
    max_budget: Optional[float] = None
    bedrooms: Optional[int] = None
    additional_requirements: Optional[str] = None
    timeline: Optional[str] = None

    consent_status: ConsentStatus = ConsentStatus.not_requested
    consent_timestamp: Optional[str] = None
    linked_conversation_id: Optional[str] = None

    lead_status: LeadStatus = LeadStatus.new
    lead_score: int = 0
    lead_category: LeadCategory = LeadCategory.low
    lead_score_breakdown: Optional[Dict[str, Any]] = None

    created_at: str
    updated_at: str


class CustomerAnonymizeResponse(BaseModel):
    """Response when customer personal data is deleted or anonymized upon consent withdrawal."""

    customer_id: str
    status: str
    message: str
    anonymized_at: str


# ---------------------------------------------------------------------------
# Lead Scoring Models
# ---------------------------------------------------------------------------

class LeadScoreFactor(BaseModel):
    factor: str
    points_awarded: int
    max_points: int
    verified: bool
    reason: str


class LeadScoreBreakdown(BaseModel):
    customer_id: str
    total_score: int
    category: LeadCategory
    factors: List[LeadScoreFactor]
    calculated_at: str


class LeadResponse(BaseModel):
    customer_id: str
    lead_status: LeadStatus
    lead_score: int
    lead_category: LeadCategory
    intent: Optional[CustomerIntent] = None
    max_budget: Optional[float] = None
    preferred_location: Optional[str] = None
    linked_conversation_id: Optional[str] = None
    created_at: str
    updated_at: str


# ---------------------------------------------------------------------------
# Escalation Models
# ---------------------------------------------------------------------------

class EscalationCreate(BaseModel):
    conversation_id: str = Field(..., description="Active conversation thread ID.")
    customer_id: Optional[str] = Field(default=None, description="Optional linked customer ID.")
    reason: EscalationReason = Field(..., description="Trigger reason for human escalation.")
    priority: Optional[EscalationPriority] = Field(default=None, description="Optional explicit priority override.")
    conversation_summary: str = Field(..., min_length=5, description="Brief summary of the context requiring escalation.")


class EscalationUpdate(BaseModel):
    status: Optional[EscalationStatus] = None
    priority: Optional[EscalationPriority] = None
    notes: Optional[str] = None


class EscalationRecord(BaseModel):
    escalation_id: str
    customer_id: Optional[str] = None
    conversation_id: str
    reason: EscalationReason
    priority: EscalationPriority
    conversation_summary: str
    status: EscalationStatus
    created_at: str
    updated_at: str
