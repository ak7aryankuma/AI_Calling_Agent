"""
tool_registry.py — EstateVoice AI Phase 6

Formal registry for all agent tools. Defines validated Pydantic input and output schemas,
execution metadata, timeouts, and read-only security flags.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Literal, Optional, Type
from pydantic import BaseModel, Field, model_validator

from app.agents.tool_errors import ToolNotFoundError
from app.agents.tools import (
    cancel_appointment_tool,
    check_appointment_availability_tool,
    combined_execution_tool,
    create_appointment_tool,
    create_human_escalation_tool,
    get_appointment_tool,
    get_customer_profile_tool,
    property_details_tool,
    property_search_tool,
    qualify_lead_tool,
    rag_knowledge_tool,
    reschedule_appointment_tool,
    update_customer_profile_tool,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool Input Schemas
# ---------------------------------------------------------------------------

class PropertySearchInput(BaseModel):
    """Input parameters for searching the Phase 2 property database."""

    location: Optional[str] = Field(
        default=None,
        description="Location name in Dubai (e.g. Dubai Marina, Downtown Dubai, Palm Jumeirah).",
    )
    min_price: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum price in AED.",
    )
    max_price: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum price budget in AED.",
    )
    transaction_type: Optional[Literal["buy", "rent"]] = Field(
        default=None,
        description="Transaction type: buy or rent.",
    )
    property_type: Optional[Literal["apartment", "villa", "townhouse", "penthouse", "studio"]] = Field(
        default=None,
        description="Property classification.",
    )
    bedrooms: Optional[int] = Field(
        default=None,
        ge=0,
        le=15,
        description="Number of bedrooms (0 for studio).",
    )
    bathrooms: Optional[int] = Field(
        default=None,
        ge=0,
        le=15,
        description="Number of bathrooms.",
    )
    furnished: Optional[bool] = Field(
        default=None,
        description="Whether the property is furnished.",
    )
    availability_status: Optional[Literal["available", "rented", "sold", "under_offer"]] = Field(
        default=None,
        description="Availability status.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of listings to return.",
    )

    @model_validator(mode="after")
    def validate_price_range(self) -> PropertySearchInput:
        if self.min_price is not None and self.max_price is not None:
            if self.min_price > self.max_price:
                raise ValueError(
                    f"min_price ({self.min_price:,.0f} AED) cannot exceed max_price ({self.max_price:,.0f} AED)."
                )
        return self


class PropertyDetailsInput(BaseModel):
    """Input parameters for looking up specific property specifications."""

    property_id: str = Field(
        ...,
        min_length=2,
        max_length=20,
        description="Fictional property identifier (e.g. EV-001, EV-004).",
    )


class RAGKnowledgeInput(BaseModel):
    """Input parameters for querying company documents and procedures."""

    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Natural language question regarding procedures, fees, Ejari, DEWA, or policies.",
    )
    doc_type: Optional[str] = Field(
        default=None,
        description="Optional filter for specific document type (buying_process, rental_process, etc.).",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of relevant knowledge chunks to retrieve.",
    )


class CombinedRetrievalInput(BaseModel):
    """Input parameters for executing simultaneous property search and knowledge retrieval."""

    search_params: PropertySearchInput = Field(
        default_factory=PropertySearchInput,
        description="Filters to search the property database.",
    )
    knowledge_query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Natural language question to query company documents and procedures.",
    )
    rag_doc_type: Optional[str] = Field(
        default=None,
        description="Optional filter for specific document type.",
    )
    limit_properties: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of matching properties to return.",
    )
    rag_top_k: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Number of knowledge chunks to return.",
    )


# ---------------------------------------------------------------------------
# Tool Output Schemas
# ---------------------------------------------------------------------------

class PropertySearchOutput(BaseModel):
    status: str = "ok"
    total_matches: int = 0
    count: int = 0
    properties: List[Dict[str, Any]] = Field(default_factory=list)
    applied_filters: Dict[str, Any] = Field(default_factory=dict)


class PropertyDetailsOutput(BaseModel):
    status: str = "ok"
    found: bool = False
    property_id: str
    property: Optional[Dict[str, Any]] = None
    message: str = ""


class RAGKnowledgeOutput(BaseModel):
    status: str = "ok"
    total_chunks: int = 0
    chunks: List[Dict[str, Any]] = Field(default_factory=list)
    documents: List[Dict[str, Any]] = Field(default_factory=list)
    query: str
    error: Optional[str] = None


class CombinedRetrievalOutput(BaseModel):
    status: str = "ok"
    properties: List[Dict[str, Any]] = Field(default_factory=list)
    total_properties_found: int = 0
    applied_property_filters: Dict[str, Any] = Field(default_factory=dict)
    documents: List[Dict[str, Any]] = Field(default_factory=list)
    chunks: List[Dict[str, Any]] = Field(default_factory=list)
    knowledge_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    knowledge_query: str


class GetCustomerProfileInput(BaseModel):
    """Input parameters for retrieving customer profile by customer_id or conversation_id."""

    customer_id: Optional[str] = Field(default=None, description="Unique customer ID (e.g. CUST-1234ABCD).")
    conversation_id: Optional[str] = Field(default=None, description="Linked conversation thread ID.")

    @model_validator(mode="after")
    def validate_identifier(self) -> GetCustomerProfileInput:
        if not self.customer_id and not self.conversation_id:
            raise ValueError("Either customer_id or conversation_id must be provided.")
        return self


class GetCustomerProfileOutput(BaseModel):
    status: str = "ok"
    found: bool = False
    customer_id: Optional[str] = None
    profile: Optional[Dict[str, Any]] = None
    message: str = ""


class UpdateCustomerProfileInput(BaseModel):
    """Input parameters for updating or creating customer profile attributes."""

    customer_id: Optional[str] = Field(default=None, description="Customer ID if updating existing.")
    conversation_id: Optional[str] = Field(default=None, description="Linked conversation ID.")
    full_name: Optional[str] = Field(default=None, max_length=150)
    phone: Optional[str] = Field(default=None, max_length=50)
    email: Optional[str] = Field(default=None, max_length=150)
    preferred_contact_method: Optional[Literal["phone", "email", "whatsapp", "any"]] = Field(default=None)
    intent: Optional[Literal["buy", "rent", "investment", "general"]] = Field(default=None)
    property_type: Optional[str] = Field(default=None)
    preferred_location: Optional[str] = Field(default=None)
    min_budget: Optional[float] = Field(default=None, ge=0)
    max_budget: Optional[float] = Field(default=None, ge=0)
    bedrooms: Optional[int] = Field(default=None, ge=0)
    additional_requirements: Optional[str] = Field(default=None)
    timeline: Optional[str] = Field(default=None)
    consent_status: Optional[Literal["not_requested", "requested", "granted", "declined", "withdrawn"]] = Field(default=None)


class UpdateCustomerProfileOutput(BaseModel):
    status: str = "ok"
    customer_id: Optional[str] = None
    profile: Optional[Dict[str, Any]] = None
    lead_score: int = 0
    lead_category: str = "Low"
    message: str = ""


class QualifyLeadInput(BaseModel):
    """Input parameters for evaluating customer lead score and qualification tier."""

    customer_id: Optional[str] = Field(default=None, description="Customer unique ID.")
    conversation_id: Optional[str] = Field(default=None, description="Linked conversation thread ID.")

    @model_validator(mode="after")
    def validate_identifier(self) -> QualifyLeadInput:
        if not self.customer_id and not self.conversation_id:
            raise ValueError("Either customer_id or conversation_id must be provided.")
        return self


class QualifyLeadOutput(BaseModel):
    status: str = "ok"
    customer_id: Optional[str] = None
    lead_score: int = 0
    lead_category: str = "Low"
    breakdown: Dict[str, Any] = Field(default_factory=dict)
    message: str = ""


class CreateEscalationInput(BaseModel):
    """Input parameters for logging a human escalation ticket."""

    conversation_id: str = Field(..., min_length=1, description="Active conversation thread ID.")
    reason: str = Field(..., description="Escalation trigger reason.")
    conversation_summary: str = Field(..., min_length=5, description="Brief summary of interaction context.")
    customer_id: Optional[str] = Field(default=None, description="Linked customer ID if known.")
    priority: Optional[Literal["low", "medium", "high", "urgent"]] = Field(default=None)


class CreateEscalationOutput(BaseModel):
    status: str = "ok"
    escalation_id: str
    conversation_id: str
    priority: str
    escalation_status: str
    message: str = ""


# ---------------------------------------------------------------------------
# Phase 8: Appointment & Email Tool Schemas
# ---------------------------------------------------------------------------

class CheckAvailabilityInput(BaseModel):
    """Input parameters for checking appointment slot availability."""
    property_id: str = Field(..., min_length=2, description="Property ID to check (e.g. EV-001).")
    date: str = Field(..., description="Date in YYYY-MM-DD format.")
    time: str = Field(..., description="Time in HH:MM 24-hour format.")
    duration: int = Field(default=30, ge=15, le=120, description="Duration in minutes.")


class CheckAvailabilityOutput(BaseModel):
    available: bool = False
    property_id: str = ""
    requested_date: str = ""
    requested_time: str = ""
    duration: int = 30
    conflict_reason: Optional[str] = None
    alternative_slots: List[Dict[str, Any]] = Field(default_factory=list)


class CreateAppointmentInput(BaseModel):
    """Input parameters for creating a viewing appointment."""
    property_id: str = Field(..., min_length=2, description="Property to view.")
    date: str = Field(..., description="Date in YYYY-MM-DD format.")
    time: str = Field(..., description="Time in HH:MM 24-hour format.")
    customer_id: Optional[str] = Field(default=None)
    conversation_id: Optional[str] = Field(default=None)
    duration: int = Field(default=30, ge=15, le=120)
    notes: Optional[str] = Field(default=None, max_length=500)


class CreateAppointmentOutput(BaseModel):
    status: str = "ok"
    appointment: Optional[Dict[str, Any]] = None
    appointment_id: Optional[str] = None
    message: str = ""


class RescheduleAppointmentInput(BaseModel):
    """Input parameters for rescheduling an existing appointment."""
    appointment_id: str = Field(..., min_length=2, description="Appointment ID to reschedule.")
    new_date: str = Field(..., description="New date in YYYY-MM-DD format.")
    new_time: str = Field(..., description="New time in HH:MM 24-hour format.")


class RescheduleAppointmentOutput(BaseModel):
    status: str = "ok"
    appointment: Optional[Dict[str, Any]] = None
    appointment_id: Optional[str] = None
    message: str = ""


class CancelAppointmentInput(BaseModel):
    """Input parameters for cancelling an appointment."""
    appointment_id: str = Field(..., min_length=2, description="Appointment ID to cancel.")


class CancelAppointmentOutput(BaseModel):
    status: str = "ok"
    appointment: Optional[Dict[str, Any]] = None
    appointment_id: Optional[str] = None
    message: str = ""


class GetAppointmentInput(BaseModel):
    """Input parameters for retrieving appointment details."""
    appointment_id: Optional[str] = Field(default=None, description="Specific appointment ID.")
    conversation_id: Optional[str] = Field(default=None, description="Conversation thread ID.")

    @model_validator(mode="after")
    def validate_identifier(self) -> GetAppointmentInput:
        if not self.appointment_id and not self.conversation_id:
            raise ValueError("Either appointment_id or conversation_id must be provided.")
        return self


class GetAppointmentOutput(BaseModel):
    status: str = "ok"
    found: bool = False
    appointment_id: Optional[str] = None
    appointments: List[Dict[str, Any]] = Field(default_factory=list)
    message: str = ""



# ---------------------------------------------------------------------------
# Tool Definition & Registry
# ---------------------------------------------------------------------------

class ToolDefinition(BaseModel):
    """Metadata and execution specification for an agent tool."""

    name: str
    description: str
    input_schema: Type[BaseModel]
    output_schema: Type[BaseModel]
    func: Callable[..., Any]
    is_read_only: bool = True
    is_enabled: bool = True
    timeout_seconds: float = 10.0
    max_retries: int = 2

    model_config = {"arbitrary_types_allowed": True}


class ToolRegistry:
    """Central registry for discovering, inspecting, and validating agent tools."""

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool_def: ToolDefinition) -> None:
        """Registers a tool definition in the registry."""
        self._tools[tool_def.name] = tool_def
        logger.info(f"Registered agent tool: {tool_def.name}")

    def get(self, name: str) -> ToolDefinition:
        """Retrieves a tool definition by name or raises ToolNotFoundError."""
        clean_name = (name or "").strip().lower()
        if clean_name not in self._tools:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.", tool_name=name)
        return self._tools[clean_name]

    def has_tool(self, name: str) -> bool:
        """Returns True if the tool name is registered."""
        return (name or "").strip().lower() in self._tools

    def list_tools(self) -> List[Dict[str, Any]]:
        """Returns read-only diagnostic metadata for all registered tools."""
        result = []
        for name, tool in self._tools.items():
            result.append(
                {
                    "name": name,
                    "description": tool.description,
                    "is_read_only": tool.is_read_only,
                    "is_enabled": tool.is_enabled,
                    "timeout_seconds": tool.timeout_seconds,
                    "max_retries": tool.max_retries,
                    "input_schema": tool.input_schema.model_json_schema(),
                }
            )
        return result


# Singleton instance
_registry_instance: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    """Returns the singleton ToolRegistry with standard Phase 6 tools pre-registered."""
    global _registry_instance
    if _registry_instance is not None:
        return _registry_instance

    reg = ToolRegistry()

    # 1. Property Search Tool
    def _run_property_search(**kwargs) -> Dict[str, Any]:
        limit = kwargs.pop("limit", 5)
        return property_search_tool(kwargs, limit=limit)

    reg.register(
        ToolDefinition(
            name="property_search",
            description=(
                "Search the fictional Dubai property database using structured criteria "
                "(location, budget ceiling, transaction type buy/rent, bedrooms, property type, furnished)."
            ),
            input_schema=PropertySearchInput,
            output_schema=PropertySearchOutput,
            func=_run_property_search,
            is_read_only=True,
            timeout_seconds=8.0,
            max_retries=2,
        )
    )

    # 2. Property Details Tool
    def _run_property_details(**kwargs) -> Dict[str, Any]:
        return property_details_tool(kwargs.get("property_id", ""))

    reg.register(
        ToolDefinition(
            name="property_details",
            description=(
                "Retrieve full specifications, amenities, size, and viewing hours for a specific "
                "property ID (e.g. EV-001, EV-002)."
            ),
            input_schema=PropertyDetailsInput,
            output_schema=PropertyDetailsOutput,
            func=_run_property_details,
            is_read_only=True,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 3. RAG Knowledge Tool
    def _run_rag_knowledge(**kwargs) -> Dict[str, Any]:
        return rag_knowledge_tool(
            query=kwargs.get("query", ""),
            top_k=kwargs.get("top_k", 3),
            doc_type=kwargs.get("doc_type"),
        )

    reg.register(
        ToolDefinition(
            name="rag_knowledge",
            description=(
                "Query company procedures and legal documents for Dubai real estate: "
                "buying steps, rental steps, required documents, Ejari registration, DEWA deposits, "
                "cancellation and viewing policy, or company background."
            ),
            input_schema=RAGKnowledgeInput,
            output_schema=RAGKnowledgeOutput,
            func=_run_rag_knowledge,
            is_read_only=True,
            timeout_seconds=10.0,
            max_retries=2,
        )
    )

    # 4. Combined Retrieval Tool
    def _run_combined_retrieval(**kwargs) -> Dict[str, Any]:
        search_params = kwargs.get("search_params", {})
        if isinstance(search_params, BaseModel):
            search_params = search_params.model_dump()
        return combined_execution_tool(
            search_params=search_params,
            knowledge_query=kwargs.get("knowledge_query", ""),
            rag_doc_type=kwargs.get("rag_doc_type"),
            limit_properties=kwargs.get("limit_properties", 3),
            rag_top_k=kwargs.get("rag_top_k", 2),
        )

    reg.register(
        ToolDefinition(
            name="combined_retrieval",
            description=(
                "Simultaneously search matching property listings AND retrieve relevant company "
                "procedures or documentation guides in a coordinated multi-part retrieval."
            ),
            input_schema=CombinedRetrievalInput,
            output_schema=CombinedRetrievalOutput,
            func=_run_combined_retrieval,
            is_read_only=True,
            timeout_seconds=12.0,
            max_retries=2,
        )
    )

    # Alias combined_tool -> combined_retrieval for backward compatibility
    reg.register(
        ToolDefinition(
            name="combined_tool",
            description="Alias for combined_retrieval.",
            input_schema=CombinedRetrievalInput,
            output_schema=CombinedRetrievalOutput,
            func=_run_combined_retrieval,
            is_read_only=True,
            timeout_seconds=12.0,
            max_retries=2,
        )
    )

    # 5. Customer Profile Lookup (Phase 7)
    def _run_get_customer_profile(**kwargs) -> Dict[str, Any]:
        return get_customer_profile_tool(
            customer_id=kwargs.get("customer_id"),
            conversation_id=kwargs.get("conversation_id"),
        )

    reg.register(
        ToolDefinition(
            name="get_customer_profile",
            description="Look up persistent customer profile and stored property preferences.",
            input_schema=GetCustomerProfileInput,
            output_schema=GetCustomerProfileOutput,
            func=_run_get_customer_profile,
            is_read_only=True,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 6. Customer Profile Update / Creation (Phase 7)
    def _run_update_customer_profile(**kwargs) -> Dict[str, Any]:
        cid = kwargs.pop("customer_id", None)
        conv_id = kwargs.pop("conversation_id", None)
        return update_customer_profile_tool(
            customer_id=cid,
            conversation_id=conv_id,
            updates=kwargs,
        )

    reg.register(
        ToolDefinition(
            name="update_customer_profile",
            description="Create or update customer profile preferences, contact info, and recalculate lead score.",
            input_schema=UpdateCustomerProfileInput,
            output_schema=UpdateCustomerProfileOutput,
            func=_run_update_customer_profile,
            is_read_only=False,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 7. Qualify Lead (Phase 7)
    def _run_qualify_lead(**kwargs) -> Dict[str, Any]:
        return qualify_lead_tool(
            customer_id=kwargs.get("customer_id"),
            conversation_id=kwargs.get("conversation_id"),
        )

    reg.register(
        ToolDefinition(
            name="qualify_lead",
            description="Assess lead qualification score (0-100), category (Low/Medium/High/Very High), and scoring factors.",
            input_schema=QualifyLeadInput,
            output_schema=QualifyLeadOutput,
            func=_run_qualify_lead,
            is_read_only=True,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 8. Human Escalation (Phase 7)
    def _run_create_escalation(**kwargs) -> Dict[str, Any]:
        return create_human_escalation_tool(
            conversation_id=kwargs.get("conversation_id", ""),
            reason=kwargs.get("reason", "human_requested"),
            conversation_summary=kwargs.get("conversation_summary", ""),
            customer_id=kwargs.get("customer_id"),
            priority=kwargs.get("priority"),
        )

    reg.register(
        ToolDefinition(
            name="create_human_escalation",
            description="Enqueues a human escalation ticket when customer requests human agent, has complaints, or high-value requirements.",
            input_schema=CreateEscalationInput,
            output_schema=CreateEscalationOutput,
            func=_run_create_escalation,
            is_read_only=False,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # ----- Phase 8: Appointment & Email Tools --------------------------------

    # 9. Check Availability
    def _run_check_availability(**kwargs) -> Dict[str, Any]:
        return check_appointment_availability_tool(
            property_id=kwargs.get("property_id", ""),
            date=kwargs.get("date", ""),
            time=kwargs.get("time", ""),
            duration=kwargs.get("duration", 30),
        )

    reg.register(
        ToolDefinition(
            name="check_appointment_availability",
            description="Check whether a viewing time slot is available for a specific property.",
            input_schema=CheckAvailabilityInput,
            output_schema=CheckAvailabilityOutput,
            func=_run_check_availability,
            is_read_only=True,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 10. Create Appointment
    def _run_create_appointment(**kwargs) -> Dict[str, Any]:
        return create_appointment_tool(
            property_id=kwargs.get("property_id", ""),
            date=kwargs.get("date", ""),
            time=kwargs.get("time", ""),
            customer_id=kwargs.get("customer_id"),
            conversation_id=kwargs.get("conversation_id"),
            duration=kwargs.get("duration", 30),
            notes=kwargs.get("notes"),
        )

    reg.register(
        ToolDefinition(
            name="create_appointment",
            description="Create a new property viewing appointment (pending confirmation).",
            input_schema=CreateAppointmentInput,
            output_schema=CreateAppointmentOutput,
            func=_run_create_appointment,
            is_read_only=False,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 11. Reschedule Appointment
    def _run_reschedule_appointment(**kwargs) -> Dict[str, Any]:
        return reschedule_appointment_tool(
            appointment_id=kwargs.get("appointment_id", ""),
            new_date=kwargs.get("new_date", ""),
            new_time=kwargs.get("new_time", ""),
        )

    reg.register(
        ToolDefinition(
            name="reschedule_appointment",
            description="Reschedule an existing appointment to a new date and time.",
            input_schema=RescheduleAppointmentInput,
            output_schema=RescheduleAppointmentOutput,
            func=_run_reschedule_appointment,
            is_read_only=False,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 12. Cancel Appointment
    def _run_cancel_appointment(**kwargs) -> Dict[str, Any]:
        return cancel_appointment_tool(
            appointment_id=kwargs.get("appointment_id", ""),
        )

    reg.register(
        ToolDefinition(
            name="cancel_appointment",
            description="Cancel an existing appointment (preserves record with cancelled status).",
            input_schema=CancelAppointmentInput,
            output_schema=CancelAppointmentOutput,
            func=_run_cancel_appointment,
            is_read_only=False,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    # 13. Get Appointment Details
    def _run_get_appointment(**kwargs) -> Dict[str, Any]:
        return get_appointment_tool(
            appointment_id=kwargs.get("appointment_id"),
            conversation_id=kwargs.get("conversation_id"),
        )

    reg.register(
        ToolDefinition(
            name="get_appointment",
            description="Retrieve appointment details by appointment ID or list appointments for a conversation.",
            input_schema=GetAppointmentInput,
            output_schema=GetAppointmentOutput,
            func=_run_get_appointment,
            is_read_only=True,
            timeout_seconds=5.0,
            max_retries=1,
        )
    )

    _registry_instance = reg
    return reg
