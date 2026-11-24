"""
test_customer_lead.py — EstateVoice AI Phase 7

Comprehensive unit and integration test suite covering:
1. SQLite Customer Profile Persistence & CRUD Operations
2. Duplicate Customer Detection & Handling (Email, Phone, Conversation ID)
3. PII Log Redaction & Masking (Email, Phone)
4. Rule-Based Lead Qualification Scoring Engine (0–100, 7 Factors, Tiers)
5. Consent Management & GDPR Anonymization
6. Local Human Escalation Ticket Queue (Priority Assignment, Updates, Filters)
7. Phase 7 Agent Tools (Profile Lookup, Profile Update, Lead Qualification, Escalation)
8. Conversational Collection & Multi-Turn State Machine (One Question at a Time, Consent Flow)
9. FastAPI REST Endpoints (/customers, /leads, /escalations)
"""

import os
import pytest
from datetime import datetime
from fastapi.testclient import TestClient

from app.main import app
from app.models.customer import (
    ConsentStatus,
    CustomerCreate,
    CustomerIntent,
    CustomerProfile,
    CustomerUpdate,
    EscalationCreate,
    EscalationPriority,
    EscalationReason,
    EscalationRecord,
    EscalationStatus,
    EscalationUpdate,
    LeadCategory,
    LeadStatus,
    PreferredContactMethod,
)
from app.services.customer_service import (
    anonymize_customer,
    calculate_lead_score,
    create_customer,
    create_escalation,
    get_customer_by_conversation_id,
    get_customer_by_id,
    get_escalation_by_id,
    init_customer_db,
    list_escalations,
    mask_pii,
    update_customer,
    update_escalation,
)
from app.agents.tools import (
    create_human_escalation_tool,
    get_customer_profile_tool,
    qualify_lead_tool,
    update_customer_profile_tool,
)
from app.agents.tool_registry import get_tool_registry
from app.agents.graph import run_agent_turn


@pytest.fixture
def test_client():
    """FastAPI TestClient instance."""
    return TestClient(app)


@pytest.fixture
def temp_customer_db(tmp_path):
    """Provides an isolated SQLite customer database for unit testing."""
    db_file = str(tmp_path / "test_customer_profiles.db")
    init_customer_db(db_file)
    return db_file


# ===========================================================================
# 1. PII Log Masking Tests
# ===========================================================================

def test_mask_pii_email():
    """Verifies that email addresses are redacted in logs."""
    text = "Contact john.doe@example.com for inquiry"
    masked = mask_pii(text)
    assert "john.doe@example.com" not in masked
    assert "j***e@example.com" in masked


def test_mask_pii_short_email():
    """Verifies that short email usernames are safely redacted."""
    text = "Send to me@estatevoice.com please"
    masked = mask_pii(text)
    assert "me@estatevoice.com" not in masked
    assert "m***@estatevoice.com" in masked


def test_mask_pii_phone():
    """Verifies that international and local phone numbers are masked."""
    text = "Call customer at +971 50 123 4567 or 0501234567"
    masked = mask_pii(text)
    assert "+971 50 123 4567" not in masked
    assert "***" in masked


# ===========================================================================
# 2. SQLite Customer Profile Persistence & CRUD Tests
# ===========================================================================

def test_create_and_get_customer_profile(temp_customer_db):
    """Creates a complete customer profile and retrieves it by ID and conversation ID."""
    cust_in = CustomerCreate(
        full_name="Fatima Al Mansoori",
        phone="+971 50 987 6543",
        email="fatima@example.ae",
        preferred_contact_method=PreferredContactMethod.whatsapp,
        intent=CustomerIntent.buy,
        property_type="villa",
        preferred_location="Palm Jumeirah",
        min_budget=10000000,
        max_budget=20000000,
        bedrooms=5,
        timeline="within 2 months",
        consent_status=ConsentStatus.granted,
        linked_conversation_id="conv-fatima-101",
    )
    profile = create_customer(cust_in, db_path=temp_customer_db)

    assert profile.customer_id.startswith("CUST-")
    assert profile.full_name == "Fatima Al Mansoori"
    assert profile.email == "fatima@example.ae"
    assert profile.phone == "+971 50 987 6543"
    assert profile.consent_status == ConsentStatus.granted
    assert profile.consent_timestamp is not None
    assert profile.lead_score >= 80
    assert profile.lead_category == LeadCategory.very_high

    # Retrieve by customer ID
    fetched = get_customer_by_id(profile.customer_id, db_path=temp_customer_db)
    assert fetched is not None
    assert fetched.customer_id == profile.customer_id
    assert fetched.preferred_location == "Palm Jumeirah"

    # Retrieve by conversation ID
    by_conv = get_customer_by_conversation_id("conv-fatima-101", db_path=temp_customer_db)
    assert by_conv is not None
    assert by_conv.customer_id == profile.customer_id


def test_update_customer_profile(temp_customer_db):
    """Updates customer profile fields and verifies automatic lead score recalculation."""
    cust_in = CustomerCreate(
        full_name="Omar Tariq",
        intent=CustomerIntent.general,
        consent_status=ConsentStatus.not_requested,
    )
    initial = create_customer(cust_in, db_path=temp_customer_db)
    assert initial.lead_score < 30

    # Update with specific location, budget, and consent
    up_in = CustomerUpdate(
        intent=CustomerIntent.buy,
        preferred_location="Downtown Dubai",
        max_budget=3500000,
        property_type="apartment",
        bedrooms=2,
        email="omar.tariq@example.com",
        phone="+971 52 111 2233",
        consent_status=ConsentStatus.granted,
    )
    updated = update_customer(initial.customer_id, up_in, db_path=temp_customer_db)

    assert updated is not None
    assert updated.customer_id == initial.customer_id
    assert updated.preferred_location == "Downtown Dubai"
    assert updated.max_budget == 3500000
    assert updated.consent_status == ConsentStatus.granted
    assert updated.consent_timestamp is not None
    assert updated.lead_score > initial.lead_score


# ===========================================================================
# 3. Duplicate Prevention Tests
# ===========================================================================

def test_duplicate_prevention_by_email(temp_customer_db):
    """Prevents duplicate record creation when email matches an existing profile."""
    c1 = CustomerCreate(
        full_name="Rashid Khan",
        email="rashid@example.com",
        preferred_location="Dubai Marina",
    )
    p1 = create_customer(c1, db_path=temp_customer_db)

    # Attempt to create second customer with same email but new location
    c2 = CustomerCreate(
        full_name="Rashid Khan Updated",
        email="rashid@example.com",
        preferred_location="Business Bay",
    )
    p2 = create_customer(c2, db_path=temp_customer_db)

    assert p1.customer_id == p2.customer_id
    assert p2.preferred_location == "Business Bay"


def test_duplicate_prevention_by_phone(temp_customer_db):
    """Prevents duplicate record creation when phone matches an existing profile."""
    c1 = CustomerCreate(
        full_name="Zayd Ali",
        phone="+971 55 444 3322",
        preferred_location="JVC",
    )
    p1 = create_customer(c1, db_path=temp_customer_db)

    c2 = CustomerCreate(
        phone="+971 55 444 3322",
        preferred_location="Dubai Hills Estate",
    )
    p2 = create_customer(c2, db_path=temp_customer_db)

    assert p1.customer_id == p2.customer_id
    assert p2.preferred_location == "Dubai Hills Estate"


# ===========================================================================
# 4. Lead Qualification Scoring Engine Tests (0–100)
# ===========================================================================

def test_lead_scoring_all_factors():
    """Verifies that all 7 qualification factors sum to 100 points."""
    profile_data = {
        "intent": "buy",
        "max_budget": 5000000,
        "preferred_location": "Palm Jumeirah",
        "property_type": "villa",
        "bedrooms": 4,
        "timeline": "immediate",
        "email": "buyer@example.com",
        "phone": "+971 50 123 4567",
        "consent_status": ConsentStatus.granted,
    }
    score, category, breakdown = calculate_lead_score(profile_data, conversation_turn_count=3)
    assert score == 100
    assert category == LeadCategory.very_high
    assert len(breakdown["factors"]) == 7
    for f in breakdown["factors"]:
        assert f["verified"] is True
        assert f["points_awarded"] == f["max_points"]


def test_lead_scoring_minimal_profile():
    """Verifies scoring and classification for an early/unqualified inquiry."""
    profile_data = {
        "intent": "general",
    }
    score, category, breakdown = calculate_lead_score(profile_data, conversation_turn_count=1)
    assert score == 0
    assert category == LeadCategory.low


def test_lead_scoring_medium_tier():
    """Verifies scoring and classification for a medium qualification lead."""
    profile_data = {
        "intent": "rent",           # 20 pts
        "preferred_location": "JVC", # 10 pts
        "max_budget": 75000,         # 15 pts
        # No timeline, no contact with consent -> Total = 45 pts (Medium)
    }
    score, category, breakdown = calculate_lead_score(profile_data, conversation_turn_count=1)
    assert 30 <= score < 60
    assert category == LeadCategory.medium


# ===========================================================================
# 5. Consent Management & GDPR Anonymization Tests
# ===========================================================================

def test_anonymize_customer_on_consent_withdrawal(temp_customer_db):
    """Verifies that anonymization wipes PII and updates consent status to withdrawn."""
    cust_in = CustomerCreate(
        full_name="Kareem Mostafa",
        email="kareem@example.com",
        phone="+971 50 777 8899",
        intent=CustomerIntent.buy,
        preferred_location="Downtown Dubai",
        max_budget=2000000,
        consent_status=ConsentStatus.granted,
    )
    profile = create_customer(cust_in, db_path=temp_customer_db)
    assert profile.email is not None

    res = anonymize_customer(profile.customer_id, db_path=temp_customer_db)
    assert res is not None
    assert res.status == "anonymized"

    # Verify PII wiped in DB
    refetched = get_customer_by_id(profile.customer_id, db_path=temp_customer_db)
    assert refetched.full_name is None
    assert refetched.email is None
    assert refetched.phone is None
    assert refetched.consent_status == ConsentStatus.withdrawn
    # Search preference retained
    assert refetched.preferred_location == "Downtown Dubai"


# ===========================================================================
# 6. Local Human Escalation Ticket Queue Tests
# ===========================================================================

def test_create_and_list_escalations(temp_customer_db):
    """Creates escalation tickets with automatic priority assignment and filters them."""
    # 1. Customer complaint -> Urgent
    e1 = create_escalation(
        EscalationCreate(
            conversation_id="conv-esc-001",
            reason=EscalationReason.customer_complaint,
            conversation_summary="Customer is dissatisfied with agent response regarding viewing delay.",
        ),
        db_path=temp_customer_db,
    )
    assert e1.escalation_id.startswith("ESC-")
    assert e1.priority == EscalationPriority.urgent
    assert e1.status == EscalationStatus.pending

    # 2. Human requested -> Medium
    e2 = create_escalation(
        EscalationCreate(
            conversation_id="conv-esc-002",
            reason=EscalationReason.human_requested,
            conversation_summary="Customer wants to speak to a human advisor directly.",
        ),
        db_path=temp_customer_db,
    )
    assert e2.priority == EscalationPriority.medium

    # List all
    all_esc = list_escalations(db_path=temp_customer_db)
    assert len(all_esc) >= 2

    # Update status to assigned
    updated = update_escalation(
        e1.escalation_id,
        EscalationUpdate(status=EscalationStatus.assigned),
        db_path=temp_customer_db,
    )
    assert updated.status == EscalationStatus.assigned

    # Filter by pending
    pending = list_escalations(status=EscalationStatus.pending, db_path=temp_customer_db)
    assert any(x.escalation_id == e2.escalation_id for x in pending)
    assert not any(x.escalation_id == e1.escalation_id for x in pending)


# ===========================================================================
# 7. Agent Tools Registration & Verification Tests
# ===========================================================================

def test_phase7_tools_registered_in_tool_registry():
    """Verifies that all Phase 7 tools are properly registered with input/output schemas."""
    reg = get_tool_registry()

    expected_tools = [
        "get_customer_profile",
        "update_customer_profile",
        "qualify_lead",
        "create_human_escalation",
    ]
    for tool_name in expected_tools:
        assert reg.has_tool(tool_name) is True
        tdef = reg.get(tool_name)
        assert tdef.input_schema is not None
        assert tdef.output_schema is not None

    # Verify write permissions
    assert reg.get("update_customer_profile").is_read_only is False
    assert reg.get("create_human_escalation").is_read_only is False
    assert reg.get("get_customer_profile").is_read_only is True
    assert reg.get("qualify_lead").is_read_only is True


def test_agent_tools_execution(temp_customer_db):
    """Executes customer and escalation agent tools directly."""
    # 1. Update/create profile tool
    res = update_customer_profile_tool(
        conversation_id="conv-tool-test",
        full_name="Layla Hassan",
        email="layla@example.com",
        intent="buy",
        preferred_location="Dubai Marina",
        max_budget=2500000,
        consent_status="granted",
    )
    assert res["status"] == "ok"
    assert res["customer_id"].startswith("CUST-")
    cid = res["customer_id"]

    # 2. Get customer profile tool
    lookup = get_customer_profile_tool(customer_id=cid)
    assert lookup["status"] == "ok"
    assert lookup["found"] is True
    assert lookup["profile"]["full_name"] == "Layla Hassan"

    # 3. Qualify lead tool
    qual = qualify_lead_tool(customer_id=cid)
    assert qual["status"] == "ok"
    assert qual["lead_score"] > 0
    assert "breakdown" in qual

    # 4. Human escalation tool
    esc = create_human_escalation_tool(
        conversation_id="conv-tool-test",
        reason="human_requested",
        conversation_summary="User asked for advisor contact.",
        customer_id=cid,
    )
    assert esc["status"] == "ok"
    assert esc["escalation_id"].startswith("ESC-")


# ===========================================================================
# 8. Conversational Collection & Multi-Turn State Machine Tests
# ===========================================================================

def test_conversational_human_escalation_turn():
    """Verifies that an explicit request for human assistance triggers escalation node."""
    res = run_agent_turn(
        conversation_id="conv-agent-esc-001",
        message="I would like to speak to a human agent please.",
    )
    assert res["intent"] == "human_escalation"
    assert res["escalation_id"] is not None
    assert "create_human_escalation" in res["tools_used"]
    assert "senior property specialist" in res["response"].lower() or "human support" in res["response"].lower()


def test_conversational_consent_request_and_confirmation():
    """
    Verifies multi-turn conversational collection:
    Turn 1: User provides contact details -> Agent asks for explicit consent.
    Turn 2: User gives consent -> Agent asks for confirmation of details.
    Turn 3: User confirms -> Agent persists profile to SQLite and returns Customer ID.
    """
    conv_id = "conv-agent-consent-flow"

    # Turn 1: User provides contact details
    r1 = run_agent_turn(
        conversation_id=conv_id,
        message="My name is Tariq Mansoor, phone +971501112233, email tariq@example.ae. I want to buy in Downtown Dubai.",
    )
    assert r1["intent"] == "customer_collection"
    assert "consent" in r1["response"].lower()

    # Turn 2: User grants consent
    r2 = run_agent_turn(
        conversation_id=conv_id,
        message="Yes, I give consent to save my details.",
    )
    assert "confirm" in r2["response"].lower() or "tariq" in r2["response"].lower()

    # Turn 3: User confirms
    r3 = run_agent_turn(
        conversation_id=conv_id,
        message="Yes, that information is correct.",
    )
    assert "registered" in r3["response"].lower() or "saved" in r3["response"].lower()
    assert r3["customer_id"] is not None


def test_conversational_skip_and_decline():
    """Verifies that declining or skipping contact collection does not store details."""
    conv_id = "conv-agent-decline-flow"

    # Turn 1: Provide contact details
    _ = run_agent_turn(
        conversation_id=conv_id,
        message="My email is visitor@example.com",
    )

    # Turn 2: User declines consent
    r2 = run_agent_turn(
        conversation_id=conv_id,
        message="No, I decline. Do not save my details.",
    )
    assert "respect your privacy" in r2["response"].lower() or "no personal contact details" in r2["response"].lower()
    assert r2["customer_id"] is None


def test_conversational_consent_withdrawal():
    """Verifies that user saying 'delete my data' triggers anonymization."""
    conv_id = "conv-agent-withdraw-flow"

    # First setup a profile
    r1 = run_agent_turn(
        conversation_id=conv_id,
        message="My name is Noor Ali, email noor@example.com, phone +971502223344",
    )
    _ = run_agent_turn(conversation_id=conv_id, message="Yes, I consent")
    _ = run_agent_turn(conversation_id=conv_id, message="Yes, confirmed")

    # Now request deletion
    r_del = run_agent_turn(
        conversation_id=conv_id,
        message="Please delete my data and remove my profile.",
    )
    assert "deleted" in r_del["response"].lower() or "anonymized" in r_del["response"].lower()
    assert r_del["customer_id"] is None


# ===========================================================================
# 9. FastAPI REST API Endpoint Tests
# ===========================================================================

def test_api_customer_lifecycle(test_client):
    """Tests POST /customers, GET /customers/{id}, PATCH /customers/{id}, DELETE /customers/{id}."""
    # 1. POST /customers
    payload = {
        "full_name": "Salim Al Nuaimi",
        "email": "salim@example.com",
        "phone": "+971 50 333 4455",
        "intent": "investment",
        "preferred_location": "Business Bay",
        "max_budget": 1800000,
        "consent_status": "granted",
    }
    create_res = test_client.post("/customers", json=payload)
    assert create_res.status_code == 201
    data = create_res.json()
    cid = data["customer_id"]
    assert cid.startswith("CUST-")
    assert data["lead_score"] > 0

    # 2. GET /customers/{id}
    get_res = test_client.get(f"/customers/{cid}")
    assert get_res.status_code == 200
    assert get_res.json()["full_name"] == "Salim Al Nuaimi"

    # 3. PATCH /customers/{id}
    patch_res = test_client.patch(
        f"/customers/{cid}",
        json={"preferred_location": "Downtown Dubai", "max_budget": 2200000},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["preferred_location"] == "Downtown Dubai"
    assert patch_res.json()["max_budget"] == 2200000

    # 4. GET /leads/{id}
    lead_res = test_client.get(f"/leads/{cid}")
    assert lead_res.status_code == 200
    assert lead_res.json()["customer_id"] == cid
    assert "lead_category" in lead_res.json()

    # 5. GET /leads/{id}/qualification
    qual_res = test_client.get(f"/leads/{cid}/qualification")
    assert qual_res.status_code == 200
    assert len(qual_res.json()["factors"]) == 7

    # 6. DELETE /customers/{id} (Anonymize)
    del_res = test_client.delete(f"/customers/{cid}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "anonymized"

    # Verify PII is gone
    refetched = test_client.get(f"/customers/{cid}").json()
    assert refetched["email"] is None
    assert refetched["phone"] is None
    assert refetched["consent_status"] == "withdrawn"


def test_api_escalations_lifecycle(test_client):
    """Tests POST /escalations, GET /escalations, GET /escalations/{id}, PATCH /escalations/{id}."""
    # 1. POST /escalations
    esc_payload = {
        "conversation_id": "conv-api-esc-001",
        "reason": "customer_complaint",
        "conversation_summary": "Test customer complaint ticket via API.",
    }
    create_res = test_client.post("/escalations", json=esc_payload)
    assert create_res.status_code == 201
    esc_id = create_res.json()["escalation_id"]
    assert esc_id.startswith("ESC-")
    assert create_res.json()["priority"] == "urgent"

    # 2. GET /escalations
    list_res = test_client.get("/escalations")
    assert list_res.status_code == 200
    assert any(x["escalation_id"] == esc_id for x in list_res.json())

    # 3. GET /escalations/{id}
    get_res = test_client.get(f"/escalations/{esc_id}")
    assert get_res.status_code == 200
    assert get_res.json()["escalation_id"] == esc_id

    # 4. PATCH /escalations/{id}
    patch_res = test_client.patch(
        f"/escalations/{esc_id}",
        json={"status": "resolved"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["status"] == "resolved"
