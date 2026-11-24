"""
memory.py — EstateVoice AI Phase 11

Pydantic schemas for persistent long-term customer memory and conversation summarization.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class CustomerPreferences(BaseModel):
    """Structured customer preferences stored in long-term memory."""

    model_config = ConfigDict(extra="allow")

    buy_rent_intent: Optional[str] = None
    preferred_locations: List[str] = Field(default_factory=list)
    property_type: Optional[str] = None
    bedrooms: Optional[int] = None
    budget_min: Optional[float] = None
    budget_max: Optional[float] = None
    requirements: List[str] = Field(default_factory=list)
    previously_discussed_properties: List[str] = Field(default_factory=list)
    appointment_history: List[str] = Field(default_factory=list)
    conversation_preferences: Dict[str, Any] = Field(default_factory=dict)


class CustomerMemory(BaseModel):
    """Persistent long-term memory for a single customer across conversations."""

    customer_id: str = Field(..., description="Unique customer ID linked to customer profile")
    preferences: Dict[str, Any] = Field(
        default_factory=dict,
        description="Persistent preferences dictionary",
    )
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CustomerMemoryUpdate(BaseModel):
    """Schema for updating customer memory."""

    preferences: Optional[Dict[str, Any]] = None


class ConversationSummary(BaseModel):
    """Compact local summary of a conversation for bounding LLM context."""

    conversation_id: str = Field(..., description="Conversation thread ID")
    customer_id: Optional[str] = None
    summary: str = Field(..., description="Concise summary of customer intent, decisions, and preferences")
    customer_intent: Optional[str] = None
    unresolved_questions: Optional[List[str]] = None
    properties_discussed: Optional[List[str]] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
