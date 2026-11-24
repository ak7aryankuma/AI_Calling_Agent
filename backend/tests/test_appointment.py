"""
test_appointment.py — EstateVoice AI Phase 8

Test suite covering:
- Availability service (business hours, business days, conflicts, alternatives, buffers)
- Booking lifecycle (pending, confirmed, reschedule, cancel)
- Local email outbox simulation
- Agent tools integration and registry checks
- REST API endpoints for appointments and email outbox
- Conversational multi-turn appointment booking
"""

from __future__ import annotations

import os
import tempfile
from datetime import date, datetime, timedelta
from typing import Generator

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.models.appointment import (
    AppointmentCreate,
    AppointmentRecord,
    AppointmentStatus,
    AppointmentUpdate,
    AvailabilityCheckResponse,
    EmailOutboxStatus,
    EmailRecord,
)
from app.services.appointment_service import (
    cancel_appointment,
    check_availability,
    confirm_appointment,
    create_appointment,
    generate_confirmation_email,
    get_alternative_slots,
    get_appointment_by_id,
    get_appointments_by_conversation,
    get_appointments_by_customer,
    get_email_by_id,
    get_emails_by_appointment,
    init_appointment_db,
    parse_appointment_datetime,
    reschedule_appointment,
)
from app.agents.tool_registry import get_tool_registry
from app.agents.graph import run_agent_turn


@pytest.fixture(autouse=True)
def setup_test_db(tmp_path) -> Generator[None, None, None]:
    """Isolate appointment database for tests."""
    import app.services.appointment_service as appt_module
    old_conn = appt_module._appointment_conn
    test_db = str(tmp_path / "test_appointments.db")
    settings = get_settings()
    old_path = settings.appointment_db_path
    settings.appointment_db_path = test_db
    appt_module._appointment_conn = None
    appt_module.init_appointment_db()
    yield
    if appt_module._appointment_conn:
        appt_module._appointment_conn.close()
    appt_module._appointment_conn = old_conn
    settings.appointment_db_path = old_path


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _get_future_business_date(days_ahead: int = 1) -> str:
    """Helper to get a YYYY-MM-DD date guaranteed to be Mon-Sat in the future."""
    target = date.today() + timedelta(days=days_ahead)
    while target.weekday() == 6:  # Skip Sunday
        target += timedelta(days=1)
    return target.isoformat()


# ---------------------------------------------------------------------------
# 1. Availability Service Tests
# ---------------------------------------------------------------------------

class TestAvailabilityService:
    def test_check_available_slot(self):
        target_date = _get_future_business_date(2)
        res = check_availability("EV-001", target_date, "10:00", 30)
        assert res.available is True
        assert res.conflict_reason is None

    def test_check_sunday_rejected(self):
        # Find next Sunday
        target = date.today() + timedelta(days=1)
        while target.weekday() != 6:
            target += timedelta(days=1)
        res = check_availability("EV-001", target.isoformat(), "11:00", 30)
        assert res.available is False
        assert "business days" in res.conflict_reason.lower()
        assert len(res.alternative_slots) > 0

    def test_check_outside_business_hours_early(self):
        target_date = _get_future_business_date(2)
        res = check_availability("EV-001", target_date, "08:00", 30)
        assert res.available is False
        assert "business hours" in res.conflict_reason.lower()

    def test_check_outside_business_hours_late(self):
        target_date = _get_future_business_date(2)
        res = check_availability("EV-001", target_date, "18:00", 30)
        assert res.available is False
        assert "business hours" in res.conflict_reason.lower()

    def test_check_past_date_rejected(self):
        past_date = (date.today() - timedelta(days=1)).isoformat()
        res = check_availability("EV-001", past_date, "10:00", 30)
        assert res.available is False
        assert "past" in res.conflict_reason.lower()

    def test_conflict_detection_and_buffer(self):
        target_date = _get_future_business_date(3)
        # Create an appointment at 10:00 for 30 mins
        appt_in = AppointmentCreate(
            property_id="EV-001",
            appointment_date=target_date,
            appointment_time="10:00",
            duration=30,
        )
        create_appointment(appt_in)

        # Exact same slot -> conflict
        res1 = check_availability("EV-001", target_date, "10:00", 30)
        assert res1.available is False
        assert "conflict" in res1.conflict_reason.lower()

        # Slot within buffer (10:30, with 15min buffer needed until 10:45) -> conflict
        res2 = check_availability("EV-001", target_date, "10:30", 30)
        assert res2.available is False

        # Slot after buffer (10:45) -> available
        res3 = check_availability("EV-001", target_date, "10:45", 30)
        assert res3.available is True

        # Different property at same time -> available
        res4 = check_availability("EV-002", target_date, "10:00", 30)
        assert res4.available is True

    def test_alternative_slots_generation(self):
        target_date = _get_future_business_date(2)
        alts = get_alternative_slots("EV-001", target_date, count=3)
        assert len(alts) == 3
        for slot in alts:
            assert slot.date >= target_date
            assert slot.time >= "09:00"

    def test_parse_appointment_datetime(self):
        p1 = parse_appointment_datetime("Can we do tomorrow at 3 PM?")
        assert p1["date"] == (date.today() + timedelta(days=1)).isoformat()
        assert p1["time"] == "15:00"

        p2 = parse_appointment_datetime("Let's meet on 2026-12-15 at 10:30")
        assert p2["date"] == "2026-12-15"
        assert p2["time"] == "10:30"


# ---------------------------------------------------------------------------
# 2. Appointment Booking & Lifecycle Tests
# ---------------------------------------------------------------------------

class TestAppointmentLifecycle:
    def test_create_and_confirm_appointment(self):
        target_date = _get_future_business_date(2)
        appt_in = AppointmentCreate(
            property_id="EV-001",
            appointment_date=target_date,
            appointment_time="11:00",
            duration=30,
            customer_id="CUST-001",
            conversation_id="conv-123",
        )
        created = create_appointment(appt_in)
        assert created.appointment_id.startswith("APPT-")
        assert created.status == AppointmentStatus.pending_confirmation
        assert created.property_id == "EV-001"

        confirmed = confirm_appointment(created.appointment_id)
        assert confirmed.status == AppointmentStatus.confirmed

    def test_reschedule_appointment(self):
        d1 = _get_future_business_date(2)
        d2 = _get_future_business_date(4)
        appt = create_appointment(AppointmentCreate(
            property_id="EV-001",
            appointment_date=d1,
            appointment_time="10:00",
        ))
        rescheduled = reschedule_appointment(appt.appointment_id, d2, "14:00")
        assert rescheduled is not None
        assert rescheduled.appointment_date == d2
        assert rescheduled.appointment_time == "14:00"
        assert rescheduled.status == AppointmentStatus.confirmed

    def test_reschedule_to_unavailable_slot_fails(self):
        d = _get_future_business_date(3)
        appt1 = create_appointment(AppointmentCreate(
            property_id="EV-001",
            appointment_date=d,
            appointment_time="10:00",
        ))
        appt2 = create_appointment(AppointmentCreate(
            property_id="EV-001",
            appointment_date=d,
            appointment_time="14:00",
        ))
        # Try rescheduling appt2 to appt1's slot
        fail = reschedule_appointment(appt2.appointment_id, d, "10:00")
        assert fail is None

    def test_cancel_preserves_record(self):
        d = _get_future_business_date(2)
        appt = create_appointment(AppointmentCreate(
            property_id="EV-001",
            appointment_date=d,
            appointment_time="11:00",
        ))
        cancelled = cancel_appointment(appt.appointment_id)
        assert cancelled.status == AppointmentStatus.cancelled

        # Fetch again -> still in database
        fetched = get_appointment_by_id(appt.appointment_id)
        assert fetched is not None
        assert fetched.status == AppointmentStatus.cancelled

        # Cancelled slot becomes available again
        avail = check_availability("EV-001", d, "11:00", 30)
        assert avail.available is True

    def test_queries_by_customer_and_conversation(self):
        d = _get_future_business_date(2)
        create_appointment(AppointmentCreate(
            property_id="EV-001",
            appointment_date=d,
            appointment_time="10:00",
            customer_id="CUST-X",
            conversation_id="conv-X",
        ))
        create_appointment(AppointmentCreate(
            property_id="EV-002",
            appointment_date=d,
            appointment_time="14:00",
            customer_id="CUST-X",
            conversation_id="conv-Y",
        ))

        by_cust = get_appointments_by_customer("CUST-X")
        assert len(by_cust) == 2

        by_conv = get_appointments_by_conversation("conv-X")
        assert len(by_conv) == 1
        assert by_conv[0].property_id == "EV-001"


# ---------------------------------------------------------------------------
# 3. Email Outbox Simulation Tests
# ---------------------------------------------------------------------------

class TestEmailOutbox:
    def test_generate_and_retrieve_email(self):
        d = _get_future_business_date(2)
        appt = create_appointment(AppointmentCreate(
            property_id="EV-001",
            appointment_date=d,
            appointment_time="10:00",
        ))
        email = generate_confirmation_email(appt.appointment_id)
        assert email is not None
        assert email.email_id.startswith("EMAIL-")
        assert email.status == EmailOutboxStatus.sent_simulated
        assert "EV-001" in email.subject
        assert appt.appointment_id in email.body
        assert "LOCAL DEMO" in email.body

        fetched = get_email_by_id(email.email_id)
        assert fetched is not None
        assert fetched.email_id == email.email_id

        by_appt = get_emails_by_appointment(appt.appointment_id)
        assert len(by_appt) == 1


# ---------------------------------------------------------------------------
# 4. Agent Tools Registry Tests
# ---------------------------------------------------------------------------

class TestAgentTools:
    def test_phase8_tools_registered(self):
        reg = get_tool_registry()
        expected = [
            "check_appointment_availability",
            "create_appointment",
            "reschedule_appointment",
            "cancel_appointment",
            "get_appointment",
        ]
        for name in expected:
            assert reg.has_tool(name), f"Tool {name} is not registered"
            tool_def = reg.get(name)
            assert tool_def.input_schema is not None
            assert tool_def.output_schema is not None

    def test_read_only_flags(self):
        reg = get_tool_registry()
        assert reg.get("check_appointment_availability").is_read_only is True
        assert reg.get("get_appointment").is_read_only is True
        assert reg.get("create_appointment").is_read_only is False
        assert reg.get("reschedule_appointment").is_read_only is False
        assert reg.get("cancel_appointment").is_read_only is False


# ---------------------------------------------------------------------------
# 5. REST API Endpoints Tests
# ---------------------------------------------------------------------------

class TestAppointmentsAPI:
    def test_api_check_availability(self, client: TestClient):
        d = _get_future_business_date(2)
        resp = client.get(f"/appointments/availability?property_id=EV-001&date={d}&time=10:00")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True

    def test_api_create_and_get_appointment(self, client: TestClient):
        d = _get_future_business_date(2)
        payload = {
            "property_id": "EV-001",
            "appointment_date": d,
            "appointment_time": "12:00",
            "duration": 30,
        }
        res = client.post("/appointments", json=payload)
        assert res.status_code == 201
        data = res.json()
        appt_id = data["appointment_id"]
        assert appt_id.startswith("APPT-")

        get_res = client.get(f"/appointments/{appt_id}")
        assert get_res.status_code == 200
        assert get_res.json()["appointment_id"] == appt_id

    def test_api_reschedule_appointment(self, client: TestClient):
        d1 = _get_future_business_date(2)
        d2 = _get_future_business_date(3)
        res = client.post("/appointments", json={
            "property_id": "EV-001",
            "appointment_date": d1,
            "appointment_time": "10:00",
        })
        appt_id = res.json()["appointment_id"]

        patch_res = client.patch(f"/appointments/{appt_id}", json={
            "appointment_date": d2,
            "appointment_time": "15:00",
        })
        assert patch_res.status_code == 200
        assert patch_res.json()["appointment_date"] == d2
        assert patch_res.json()["appointment_time"] == "15:00"

    def test_api_cancel_appointment(self, client: TestClient):
        d = _get_future_business_date(2)
        res = client.post("/appointments", json={
            "property_id": "EV-001",
            "appointment_date": d,
            "appointment_time": "10:00",
        })
        appt_id = res.json()["appointment_id"]

        del_res = client.delete(f"/appointments/{appt_id}")
        assert del_res.status_code == 200
        assert del_res.json()["status"] == "cancelled"

    def test_api_email_outbox(self, client: TestClient):
        d = _get_future_business_date(2)
        res = client.post("/appointments", json={
            "property_id": "EV-001",
            "appointment_date": d,
            "appointment_time": "10:00",
        })
        appt_id = res.json()["appointment_id"]

        # Confirm to trigger email
        client.patch(f"/appointments/{appt_id}", json={"status": "confirmed"})

        outbox_res = client.get(f"/email-outbox/appointment/{appt_id}")
        assert outbox_res.status_code == 200
        emails = outbox_res.json()
        assert len(emails) >= 1
        email_id = emails[0]["email_id"]

        single_res = client.get(f"/email-outbox/{email_id}")
        assert single_res.status_code == 200
        assert single_res.json()["email_id"] == email_id


# ---------------------------------------------------------------------------
# 6. Conversational Flow Tests (run_agent_turn)
# ---------------------------------------------------------------------------

class TestConversationalBooking:
    def test_full_booking_flow(self):
        d = _get_future_business_date(2)
        conv_id = "test-booking-flow-1"

        # Turn 1: Ask to book
        t1 = run_agent_turn(conv_id, "I want to book a viewing for EV-001")
        assert "appointment_booking" in t1["intent"] or t1.get("booking_step") is not None
        assert "?" in t1["response"]

        # Turn 2: Provide date
        t2 = run_agent_turn(conv_id, f"Let's do {d}")
        assert "time" in t2["response"].lower() or "?" in t2["response"]

        # Turn 3: Provide time
        t3 = run_agent_turn(conv_id, "11:00 AM")
        assert "confirm" in t3["response"].lower()

        # Turn 4: Explicit confirmation
        t4 = run_agent_turn(conv_id, "Yes, please confirm")
        assert "confirmed" in t4["response"].lower()
        assert t4.get("appointment_id") is not None

        # Verify in database
        appt = get_appointment_by_id(t4["appointment_id"])
        assert appt is not None
        assert appt.status == AppointmentStatus.confirmed

    def test_booking_declined_flow(self):
        d = _get_future_business_date(2)
        conv_id = "test-booking-decline"

        run_agent_turn(conv_id, f"I want to book a viewing for EV-001 on {d} at 10:00 AM")
        t2 = run_agent_turn(conv_id, "No, cancel that")
        assert "not been booked" in t2["response"].lower() or "problem" in t2["response"].lower()
        assert t2.get("appointment_status") != "confirmed"
