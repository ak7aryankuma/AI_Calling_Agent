from enum import Enum
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field

class WorkflowStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"

class WorkflowTrigger(str, Enum):
    lead_qualified = "lead_qualified"
    appointment_confirmed = "appointment_confirmed"
    appointment_cancelled = "appointment_cancelled"
    escalated_to_human = "escalated_to_human"
    inactive_lead = "inactive_lead"
    manual = "manual"

class WorkflowAction(str, Enum):
    create_follow_up_task = "create_follow_up_task"
    update_lead_status = "update_lead_status"
    update_customer_memory = "update_customer_memory"
    create_email_outbox = "create_email_outbox"
    mark_complete = "mark_complete"
    create_escalation_follow_up = "create_escalation_follow_up"

class WorkflowCreate(BaseModel):
    customer_id: Optional[str] = Field(None, description="Customer identifier, if applicable")
    trigger: WorkflowTrigger
    action: WorkflowAction
    payload: Dict[str, Any] = Field(default_factory=dict)
    scheduled_at: Optional[str] = Field(None, description="ISO datetime string; defaults to now if omitted")

class WorkflowRecord(BaseModel):
    workflow_id: str
    customer_id: Optional[str] = None
    trigger: WorkflowTrigger
    status: WorkflowStatus
    action: WorkflowAction
    payload: Dict[str, Any]
    scheduled_at: str
    retry_count: int = 0
    max_retries: int = 3
    last_error: Optional[str] = None
    created_at: str
    updated_at: str

class WorkflowHistoryEntry(BaseModel):
    id: int
    workflow_id: str
    execution_time: str
    result: str
    success: bool
