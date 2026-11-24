"""
test_phase11_api.py — EstateVoice AI Phase 11 API Endpoints Test Suite

Tests for:
- GET  /customers/{customer_id}/memory
- PATCH /customers/{customer_id}/memory
- GET  /workflows
- GET  /workflows/{workflow_id}
- POST /workflows
- POST /workflows/{workflow_id}/cancel
- POST /workflows/{workflow_id}/retry
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.memory import CustomerMemory
from app.models.workflow import WorkflowStatus, WorkflowTrigger, WorkflowAction
from app.services.memory_service import init_memory_db, update_customer_memory
from app.services.workflow_service import init_workflow_db, create_workflow
from app.models.workflow import WorkflowCreate


@pytest.fixture(autouse=True)
def setup_dbs():
    init_memory_db()
    init_workflow_db()


@pytest.fixture
def client():
    return TestClient(app)


class TestMemoryAPI:
    def test_get_memory_404_if_not_found(self, client):
        res = client.get("/customers/NONEXISTENT-999/memory")
        assert res.status_code == 404

    def test_patch_and_get_memory(self, client):
        # Patch memory for a customer
        patch_res = client.patch(
            "/customers/CUST-API-1/memory",
            json={
                "preferences": {
                    "buy_rent_intent": "buy",
                    "preferred_locations": ["Downtown Dubai"],
                    "budget_max": 3000000,
                }
            },
        )
        assert patch_res.status_code == 200
        data = patch_res.json()
        assert data["customer_id"] == "CUST-API-1"
        assert data["preferences"]["buy_rent_intent"] == "buy"

        # Now get it
        get_res = client.get("/customers/CUST-API-1/memory")
        assert get_res.status_code == 200
        get_data = get_res.json()
        assert get_data["preferences"]["preferred_locations"] == ["Downtown Dubai"]


class TestWorkflowAPI:
    def test_create_and_get_workflow(self, client):
        import uuid
        test_cust_id = f"CUST-API-{uuid.uuid4().hex[:6]}"
        create_res = client.post(
            "/workflows",
            json={
                "customer_id": test_cust_id,
                "trigger": "lead_qualified",
                "action": "create_follow_up_task",
                "payload": {"note": "Test note"},
            },
        )
        assert create_res.status_code == 201
        data = create_res.json()
        wf_id = data["workflow_id"]
        assert data["status"] == "pending"

        # Get by ID
        get_res = client.get(f"/workflows/{wf_id}")
        assert get_res.status_code == 200
        assert get_res.json()["workflow_id"] == wf_id

    def test_list_workflows(self, client):
        res = client.get("/workflows")
        assert res.status_code == 200
        assert isinstance(res.json(), list)

    def test_cancel_workflow_via_api(self, client):
        create_res = client.post(
            "/workflows",
            json={
                "customer_id": "CUST-WF-CAN",
                "trigger": "manual",
                "action": "mark_complete",
                "payload": {},
            },
        )
        wf_id = create_res.json()["workflow_id"]

        cancel_res = client.post(f"/workflows/{wf_id}/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json()["status"] == "cancelled"
