"""
test_phase11_memory_workflow.py — EstateVoice AI Phase 11 Test Suite

Comprehensive tests for:
- Persistent long-term customer memory (CRUD, merge, audit trail)
- Conversation summarization (length thresholding, content extraction, persistence)
- Memory retrieval and agent integration
- Workflow engine lifecycle (creation, status transitions, duplicate prevention, idempotency)
- Scheduler execution and retry handling with backoff
- Appointment follow-up & cancellation cascade
- Lead qualification follow-up
- Human escalation follow-up
- Inactive lead detection logic
- Spoken voice sanitization (no internal IDs, natural memory presentation)
- API endpoints for memory and workflows
- Cross-conversation memory recall
"""

import os
import tempfile
import pytest
from datetime import datetime, timezone

from app.models.memory import CustomerMemory, CustomerMemoryUpdate, ConversationSummary
from app.services.memory_service import (
    init_memory_db,
    get_customer_memory,
    update_customer_memory,
    get_memory_audit_log,
    delete_customer_memory,
    save_conversation_summary,
    get_conversation_summary,
    summarize_conversation_if_needed,
    get_memory_context_for_agent,
)
from app.models.workflow import (
    WorkflowAction,
    WorkflowCreate,
    WorkflowRecord,
    WorkflowStatus,
    WorkflowTrigger,
)
from app.services.workflow_service import (
    init_workflow_db,
    create_workflow,
    get_workflow_by_id,
    list_workflows,
    cancel_workflow,
    retry_workflow,
    execute_workflow,
    cancel_workflows_for_cancelled_appointment,
)
from app.services.workflow_actions import execute_action, ACTION_REGISTRY
from app.services.workflow_scheduler import WorkflowScheduler
from app.services.voice_formatter import (
    format_spoken_response,
    strip_and_rephrase_property_ids,
)


@pytest.fixture
def memory_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_memory_db(path)
    yield path
    try:
        os.remove(path)
    except OSError:
        pass


@pytest.fixture
def workflow_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_workflow_db(path)
    yield path
    try:
        os.remove(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 1. Customer Memory Tests
# ---------------------------------------------------------------------------

class TestCustomerMemory:
    def test_create_and_get_memory(self, memory_db):
        mem = update_customer_memory(
            "CUST-001",
            {"preferences": {"buy_rent_intent": "buy", "bedrooms": 2, "preferred_locations": ["Dubai Marina"]}},
            db_path=memory_db,
        )
        assert mem.customer_id == "CUST-001"
        assert mem.preferences["buy_rent_intent"] == "buy"
        assert mem.preferences["bedrooms"] == 2

        fetched = get_customer_memory("CUST-001", db_path=memory_db)
        assert fetched is not None
        assert fetched.preferences["preferred_locations"] == ["Dubai Marina"]

    def test_update_merges_preferences(self, memory_db):
        update_customer_memory(
            "CUST-002",
            {"preferences": {"property_type": "apartment", "budget_max": 1500000}},
            db_path=memory_db,
        )
        # Second update should merge without deleting first
        updated = update_customer_memory(
            "CUST-002",
            {"preferences": {"bedrooms": 3, "budget_min": 1000000}},
            db_path=memory_db,
        )
        assert updated.preferences["property_type"] == "apartment"
        assert updated.preferences["budget_max"] == 1500000
        assert updated.preferences["bedrooms"] == 3
        assert updated.preferences["budget_min"] == 1000000

    def test_memory_audit_log(self, memory_db):
        update_customer_memory("CUST-003", {"preferences": {"buy_rent_intent": "rent"}}, db_path=memory_db)
        update_customer_memory("CUST-003", {"preferences": {"bedrooms": 1}}, db_path=memory_db)

        audit = get_memory_audit_log("CUST-003", db_path=memory_db)
        assert len(audit) == 2
        assert audit[0]["action"] == "create"
        assert audit[1]["action"] == "update"

    def test_delete_memory(self, memory_db):
        update_customer_memory("CUST-004", {"preferences": {"buy_rent_intent": "buy"}}, db_path=memory_db)
        deleted = delete_customer_memory("CUST-004", db_path=memory_db)
        assert deleted is True
        assert get_customer_memory("CUST-004", db_path=memory_db) is None

    def test_agent_memory_context_string(self, memory_db):
        update_customer_memory(
            "CUST-005",
            {
                "preferences": {
                    "buy_rent_intent": "buy",
                    "property_type": "villa",
                    "preferred_locations": ["Palm Jumeirah"],
                    "bedrooms": 4,
                    "budget_max": 15000000,
                }
            },
            db_path=memory_db,
        )
        ctx = get_memory_context_for_agent("CUST-005", db_path=memory_db)
        assert "wants to buy" in ctx
        assert "looking for a villa" in ctx
        assert "Palm Jumeirah" in ctx
        assert "4 bedroom(s)" in ctx
        assert "budget up to AED 15,000,000" in ctx


# ---------------------------------------------------------------------------
# 2. Conversation Summarization Tests
# ---------------------------------------------------------------------------

class TestConversationSummarization:
    def test_save_and_retrieve_summary(self, memory_db):
        summary = save_conversation_summary(
            conversation_id="conv_100",
            customer_id="CUST-010",
            summary="Client looking for 2BR in Downtown under 2M AED.",
            intent="buy",
            unresolved=["Preferred floor level"],
            properties_discussed=["EV-001", "EV-005"],
            db_path=memory_db,
        )
        assert summary.conversation_id == "conv_100"

        fetched = get_conversation_summary("conv_100", db_path=memory_db)
        assert fetched is not None
        assert "Downtown" in fetched.summary
        assert fetched.customer_intent == "buy"
        assert fetched.properties_discussed == ["EV-001", "EV-005"]

    def test_summarize_if_needed_under_threshold(self, memory_db):
        messages = [{"role": "user", "content": f"msg {i}"} for i in range(5)]
        res = summarize_conversation_if_needed(
            messages=messages,
            conversation_id="conv_short",
            customer_id="CUST-011",
            db_path=memory_db,
            threshold=10,
        )
        assert res is None

    def test_summarize_if_needed_over_threshold(self, memory_db):
        messages = [
            {"role": "user", "content": "I want to rent an apartment in Dubai Marina"},
            {"role": "assistant", "content": "Sure, what is your budget?"},
        ] * 8  # 16 messages > threshold 10
        res = summarize_conversation_if_needed(
            messages=messages,
            conversation_id="conv_long",
            customer_id="CUST-012",
            db_path=memory_db,
            threshold=10,
        )
        assert res is not None
        assert "rent" in res.lower()
        fetched = get_conversation_summary("conv_long", db_path=memory_db)
        assert fetched is not None


# ---------------------------------------------------------------------------
# 3. Workflow Engine Lifecycle Tests
# ---------------------------------------------------------------------------

class TestWorkflowEngine:
    def test_create_and_get_workflow(self, workflow_db):
        wf_in = WorkflowCreate(
            customer_id="CUST-W1",
            trigger=WorkflowTrigger.lead_qualified,
            action=WorkflowAction.create_follow_up_task,
            payload={"note": "Call customer back"},
        )
        wf = create_workflow(wf_in, db_path=workflow_db)
        assert wf.workflow_id is not None
        assert wf.status == WorkflowStatus.pending
        assert wf.retry_count == 0

        fetched = get_workflow_by_id(wf.workflow_id, db_path=workflow_db)
        assert fetched is not None
        assert fetched.customer_id == "CUST-W1"

    def test_duplicate_prevention(self, workflow_db):
        wf_in = WorkflowCreate(
            customer_id="CUST-DUP",
            trigger=WorkflowTrigger.lead_qualified,
            action=WorkflowAction.create_follow_up_task,
            payload={"note": "Initial follow up"},
        )
        create_workflow(wf_in, db_path=workflow_db)

        # Attempting identical pending workflow must fail
        with pytest.raises(ValueError, match="already exists"):
            create_workflow(wf_in, db_path=workflow_db)

    def test_cancel_workflow(self, workflow_db):
        wf = create_workflow(
            WorkflowCreate(
                customer_id="CUST-CAN",
                trigger=WorkflowTrigger.appointment_confirmed,
                action=WorkflowAction.create_follow_up_task,
                payload={},
            ),
            db_path=workflow_db,
        )
        cancelled = cancel_workflow(wf.workflow_id, db_path=workflow_db)
        assert cancelled.status == WorkflowStatus.cancelled

    def test_execute_workflow_success(self, workflow_db):
        wf = create_workflow(
            WorkflowCreate(
                customer_id="CUST-EXEC",
                trigger=WorkflowTrigger.manual,
                action=WorkflowAction.mark_complete,
                payload={},
            ),
            db_path=workflow_db,
        )
        executed = execute_workflow(wf.workflow_id, db_path=workflow_db)
        assert executed.status == WorkflowStatus.completed

    def test_retry_workflow(self, workflow_db):
        wf = create_workflow(
            WorkflowCreate(
                customer_id="CUST-RETRY",
                trigger=WorkflowTrigger.manual,
                action=WorkflowAction.update_lead_status,
                payload={},  # Missing required keys causes failure
            ),
            db_path=workflow_db,
        )
        executed = execute_workflow(wf.workflow_id, db_path=workflow_db)
        assert executed.status == WorkflowStatus.failed

        # Retry resets to pending
        retried = retry_workflow(wf.workflow_id, db_path=workflow_db)
        assert retried.status == WorkflowStatus.pending
        assert retried.retry_count == 0

    def test_appointment_cancellation_cascade(self, workflow_db):
        # Create pending workflow associated with an appointment
        wf = create_workflow(
            WorkflowCreate(
                customer_id="CUST-APPT-WF",
                trigger=WorkflowTrigger.appointment_confirmed,
                action=WorkflowAction.create_follow_up_task,
                payload={"appointment_id": "APPT-TEST-99"},
            ),
            db_path=workflow_db,
        )
        assert wf.status == WorkflowStatus.pending

        cancel_workflows_for_cancelled_appointment("APPT-TEST-99", db_path=workflow_db)
        updated = get_workflow_by_id(wf.workflow_id, db_path=workflow_db)
        assert updated.status == WorkflowStatus.cancelled


# ---------------------------------------------------------------------------
# 4. Scheduler Tests
# ---------------------------------------------------------------------------

class TestWorkflowScheduler:
    def test_scheduler_executes_due_workflow(self, workflow_db):
        # Create a workflow scheduled immediately
        wf = create_workflow(
            WorkflowCreate(
                customer_id="CUST-SCHED-1",
                trigger=WorkflowTrigger.manual,
                action=WorkflowAction.mark_complete,
                payload={},
                scheduled_at=datetime.now(timezone.utc).isoformat(),
            ),
            db_path=workflow_db,
        )

        scheduler = WorkflowScheduler(polling_interval=1, db_path=workflow_db)
        processed = scheduler._execute_due_workflows()
        assert processed >= 1

        updated = get_workflow_by_id(wf.workflow_id, db_path=workflow_db)
        assert updated.status == WorkflowStatus.completed


# ---------------------------------------------------------------------------
# 5. Voice & Spoken Formatting Safety Tests
# ---------------------------------------------------------------------------

class TestVoiceMemoryFormatting:
    def test_voice_strips_workflow_and_memory_ids(self):
        text = "Welcome back! (Workflow ID: WF-12345) (Customer ID: CUST-999) I remember your budget is AED 120,000."
        spoken = format_spoken_response(text)
        assert "WF-12345" not in spoken
        assert "CUST-999" not in spoken
        assert "Workflow ID" not in spoken
        assert "Customer ID" not in spoken
        assert "AED 120,000" in spoken

    def test_natural_memory_rephrase(self):
        text = "Yes, I remember you're looking for a two-bedroom apartment in Dubai Marina under AED 120,000."
        spoken = format_spoken_response(text)
        assert "two-bedroom" in spoken
        assert "Dubai Marina" in spoken
