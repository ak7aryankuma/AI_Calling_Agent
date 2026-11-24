"""
test_property_search_appointment_fixes.py — Regression tests for:
1. Property Search Accuracy:
   - 2-bedroom apartments returns all 3 matching properties (EV-001, EV-013, EV-018).
   - Accurate total matches tracked separately from displayed results.
   - Never report incorrect total count (3 matching options, not 2).
   - Deduplication and bedroom/property-type filtering.
2. Natural Appointment Booking Flow:
   - 1. Present matching properties
   - 2. Ask which property customer prefers
   - 3. Ask whether they want to schedule a viewing
   - 4. Collect date and time
   - 5. Check actual availability
   - 6. Offer alternatives if unavailable
   - 7. Collect contact details and consent
   - 8. Summarize booking details
   - 9. Explicit confirmation
   - 10. Create booking only after confirmation
   - 11. Backend verification of confirmation
   - Property selection by number, ordinal, location, description
   - Avoid repeating questions already answered
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta
import pytest

from app.models.property import PropertyFilter, PropertyType
from app.services.property_service import search_properties, get_all_properties
from app.agents.tools import property_search_tool
from app.agents.routing import resolve_property_from_selection
from app.agents.graph import run_agent_turn
from app.services.appointment_service import (
    check_availability,
    create_appointment,
    get_appointment_by_id,
    AppointmentStatus,
)
from app.models.appointment import AppointmentCreate


def _get_available_test_slot(property_id: str = "EV-001") -> tuple[str, str]:
    now = datetime.now()
    for offset in range(30, 120):
        target = now + timedelta(days=offset)
        if target.weekday() in (4, 6):  # Skip Friday / Sunday
            continue
        d_str = target.strftime("%Y-%m-%d")
        for t_str in ["10:00", "11:00", "14:00", "15:00"]:
            avail = check_availability(property_id, d_str, t_str)
            if avail.available:
                return d_str, t_str
    return "2027-03-15", "11:00"


def _get_future_test_date(days_ahead: int = 45) -> str:
    now = datetime.now()
    target = now + timedelta(days=days_ahead)
    if target.weekday() == 6:  # Sunday
        target += timedelta(days=1)
    elif target.weekday() == 4:  # Friday
        target += timedelta(days=3)
    return target.strftime("%Y-%m-%d")


class TestPropertySearchAccuracy:
    def test_two_bedroom_apartments_returns_all_three(self):
        """Verifies database contains 3 two-bedroom apartments and search retrieves all 3."""
        f = PropertyFilter(bedrooms=2, property_type=PropertyType.apartment)
        results = search_properties(f)
        assert len(results) == 3, f"Expected 3 two-bedroom apartments, got {len(results)}"
        ids = {p.property_id for p in results}
        assert ids == {"EV-001", "EV-013", "EV-018"}

    def test_property_search_tool_total_matches_and_count(self):
        """Tool returns total_matches=3 and count=3 for 2-bed apartments."""
        res = property_search_tool({"bedrooms": 2, "property_type": "apartment"})
        assert res["status"] == "ok"
        assert res["total_matches"] == 3
        assert res["count"] == 3
        assert len(res["properties"]) == 3
        assert set(res["all_matching_ids"]) == {"EV-001", "EV-013", "EV-018"}

    def test_all_two_bedroom_properties_any_type(self):
        """Database contains 7 properties with 2 bedrooms across all types."""
        f = PropertyFilter(bedrooms=2)
        results = search_properties(f)
        assert len(results) == 7, f"Expected 7 two-bedroom properties, got {len(results)}"

    def test_property_search_prevents_duplicate_listings(self):
        """Verifies duplicate prevention ensures unique property IDs."""
        res = property_search_tool({"bedrooms": 2})
        ids = [p["property_id"] for p in res["properties"]]
        assert len(ids) == len(set(ids)), "Found duplicate property listings in search result"

    def test_agent_reports_three_matching_options_not_two(self):
        """Agent turn for 2-bedroom apartments accurately states 3 options, not 2."""
        conv_id = f"test_prop_count_{os.getpid()}_{datetime.now().timestamp()}"
        res = run_agent_turn(conv_id, "I am looking for a 2-bedroom apartment")
        text = res["response"].lower()

        assert res.get("total_matches") == 3
        assert len(res.get("retrieved_properties", [])) == 3
        # Must report 3 options, never claim only two options
        assert "3" in text or "three" in text
        assert "two options for you" not in text
        # Must invite property selection or viewing
        assert "prefer" in text or "viewing" in text or "which" in text


class TestPropertySelectionHelpers:
    def test_resolve_property_by_ordinal(self):
        props = [
            {"property_id": "EV-001", "location": "Dubai Marina", "title": "Marina Apt", "price": 110000},
            {"property_id": "EV-013", "location": "Deira", "title": "Deira Budget", "price": 55000},
            {"property_id": "EV-018", "location": "DIFC", "title": "DIFC Exec", "price": 230000},
        ]
        assert resolve_property_from_selection("I prefer the first one", props)["property_id"] == "EV-001"
        assert resolve_property_from_selection("The 1st option", props)["property_id"] == "EV-001"
        assert resolve_property_from_selection("I like the second one", props)["property_id"] == "EV-013"
        assert resolve_property_from_selection("Option 2", props)["property_id"] == "EV-013"
        assert resolve_property_from_selection("The third one looks great", props)["property_id"] == "EV-018"
        assert resolve_property_from_selection("Option 3", props)["property_id"] == "EV-018"

    def test_resolve_property_by_location(self):
        props = [
            {"property_id": "EV-001", "location": "Dubai Marina", "title": "Marina Apt", "price": 110000},
            {"property_id": "EV-013", "location": "Deira", "title": "Deira Budget", "price": 55000},
            {"property_id": "EV-018", "location": "DIFC", "title": "DIFC Exec", "price": 230000},
        ]
        assert resolve_property_from_selection("The Marina apartment", props)["property_id"] == "EV-001"
        assert resolve_property_from_selection("I want the one in Deira", props)["property_id"] == "EV-013"
        assert resolve_property_from_selection("Tell me about the DIFC one", props)["property_id"] == "EV-018"

    def test_resolve_property_by_descriptor(self):
        props = [
            {"property_id": "EV-001", "location": "Dubai Marina", "title": "Marina Apt", "price": 110000},
            {"property_id": "EV-013", "location": "Deira", "title": "Deira Budget", "price": 55000},
            {"property_id": "EV-018", "location": "DIFC", "title": "DIFC Exec", "price": 230000},
        ]
        assert resolve_property_from_selection("The cheapest option", props)["property_id"] == "EV-013"
        assert resolve_property_from_selection("The most affordable one", props)["property_id"] == "EV-013"
        assert resolve_property_from_selection("The luxury executive one", props)["property_id"] == "EV-018"


class TestNaturalAppointmentBookingFlow:
    def test_full_eleven_step_conversation_flow(self):
        """
        Tests the natural progression:
        Turn 1: Search -> presents 3 properties, asks which preferred.
        Turn 2: Customer selects 'the first one' -> asks whether they want to schedule a viewing.
        Turn 3: Customer says 'Yes' -> asks for preferred date and time.
        Turn 4: Customer provides date & time -> checks availability, summarizes, asks confirmation.
        Turn 5: Customer confirms -> confirms booking after backend verification.
        """
        conv_id = f"test_flow_11_{os.getpid()}_{datetime.now().timestamp()}"
        d, t_slot = _get_available_test_slot("EV-001")

        # Turn 1: Present properties & ask preference
        t1 = run_agent_turn(conv_id, "I am looking for a 2-bedroom apartment")
        assert len(t1["retrieved_properties"]) == 3
        assert any(w in t1["response"].lower() for w in ["prefer", "viewing", "which one", "explore", "options", "interested"])
        assert t1.get("booking_step") == "select_property"

        # Turn 2: Customer indicates preference
        t2 = run_agent_turn(conv_id, "I prefer the first one in Dubai Marina")
        assert t2.get("active_property_id") == "EV-001"
        assert "viewing" in t2["response"].lower() or "visit" in t2["response"].lower()
        assert t2.get("booking_step") == "ask_viewing"

        # Turn 3: Customer agrees to viewing
        t3 = run_agent_turn(conv_id, "Yes, I would like to schedule a viewing")
        assert "date" in t3["response"].lower() or "time" in t3["response"].lower()
        assert t3.get("booking_step") == "collect_date_time"

        # Turn 4: Customer provides date, time, and contact details (Step 7)
        t4 = run_agent_turn(conv_id, f"Can we do {d} at {t_slot}? My name is John Doe, phone +971501234567, email john@example.com")
        assert "confirm" in t4["response"].lower()
        assert t_slot in t4["response"]
        assert d in t4["response"]
        assert t4.get("booking_step") == "confirm"

        # Turn 5: Explicit confirmation
        t5 = run_agent_turn(conv_id, "Yes, please confirm the booking")
        assert "confirmed" in t5["response"].lower()
        assert t5.get("appointment_id") is not None
        assert t5.get("appointment_status") == "confirmed"

        # Verify in backend database
        record = get_appointment_by_id(t5["appointment_id"])
        assert record is not None
        assert record.status == AppointmentStatus.confirmed
        assert record.property_id == "EV-001"
        assert record.appointment_date == d
        assert record.appointment_time == t_slot

    def test_direct_viewing_request_does_not_repeat_step_three(self):
        """
        If customer selects property and asks for viewing in one turn,
        do not repeat 'Would you like to schedule a viewing?' — jump to date/time.
        """
        conv_id = f"test_direct_view_{os.getpid()}_{datetime.now().timestamp()}"
        run_agent_turn(conv_id, "I am looking for a 2-bedroom apartment")

        # Customer immediately asks to view option 1
        t2 = run_agent_turn(conv_id, "I want to view the first one")
        assert t2.get("active_property_id") == "EV-001"
        # Should ask for date/time directly, NOT ask 'Would you like to view it?'
        assert "date" in t2["response"].lower() or "time" in t2["response"].lower()
        assert t2.get("booking_step") == "collect_date_time"

    def test_unavailable_slot_offers_alternatives(self):
        """
        If user requests an unavailable slot (e.g. Sunday or conflicting slot),
        the agent offers alternatives and does not fabricate success.
        """
        conv_id = f"test_unavail_{os.getpid()}_{datetime.now().timestamp()}"
        run_agent_turn(conv_id, "I want to book a viewing for EV-001")

        # Pick next Sunday (Sunday is closed in Dubai real-estate operating hours)
        now = datetime.now()
        days_to_sunday = (6 - now.weekday() + 7) % 7 or 7
        sunday_date = (now + timedelta(days=days_to_sunday + 7)).strftime("%Y-%m-%d")

        t2 = run_agent_turn(conv_id, f"Let's meet on {sunday_date} at 10:00 AM")
        assert "not available" in t2["response"].lower() or "sorry" in t2["response"].lower()
        # Should offer alternative slots or suggest another time
        assert "alternative" in t2["response"].lower() or "suggest" in t2["response"].lower() or "another" in t2["response"].lower()
        # Booking must not be confirmed
        assert t2.get("appointment_status") != "confirmed"

    def test_declined_booking_does_not_create_record(self):
        """If customer declines confirmation, no appointment is created in backend."""
        conv_id = f"test_decline_flow_{os.getpid()}_{datetime.now().timestamp()}"
        d = _get_future_test_date(21)

        run_agent_turn(conv_id, f"I want to book a viewing for EV-001 on {d} at 14:00")
        t2 = run_agent_turn(conv_id, "No, please cancel that")

        assert "not been booked" in t2["response"].lower() or "problem" in t2["response"].lower()
        assert t2.get("appointment_status") != "confirmed"
        assert t2.get("appointment_id") is None

    def test_book_me_an_appoinment_does_not_repeat_three_options(self):
        """
        User scenario:
        When user says 'book me an appoinment' (even with typo):
        - Must NOT say 'I found 3 matching options for you'
        - Must progress with booking an appointment and ask for details
        """
        conv_id = f"test_book_appoinment_{os.getpid()}_{datetime.now().timestamp()}"
        t1 = run_agent_turn(conv_id, "I am looking for a 2-bedroom apartment")
        assert len(t1["retrieved_properties"]) == 3

        # User says 'book me an appoinment' with typo
        t2 = run_agent_turn(conv_id, "book me an appoinment")

        # Crucial check: Must NOT repeat property search or say "I found 3"
        assert "i found 3" not in t2["response"].lower()
        assert "i found two" not in t2["response"].lower()

        # Must ask about details (which property, date/time, and contact details)
        resp_lower = t2["response"].lower()
        assert "appointment" in resp_lower or "viewing" in resp_lower
        assert "detail" in resp_lower or "name" in resp_lower or "contact" in resp_lower or "phone" in resp_lower

    def test_fresh_conversation_book_me_an_appoinment(self):
        """If user begins conversation with 'book me an appoinment', ask for details instead of searching."""
        conv_id = f"test_fresh_book_{os.getpid()}_{datetime.now().timestamp()}"
        t1 = run_agent_turn(conv_id, "book me an appoinment")

        assert "i found" not in t1["response"].lower()
        assert "appointment" in t1["response"].lower() or "viewing" in t1["response"].lower()
        assert "name" in t1["response"].lower() or "detail" in t1["response"].lower() or "date" in t1["response"].lower()

    def test_book_me_an_appointment_full_flow_with_details(self):
        """User books with property, date/time, and details, confirming successfully."""
        conv_id = f"test_full_details_{os.getpid()}_{datetime.now().timestamp()}"
        d, t_slot = _get_available_test_slot("EV-001")

        # Step 1: Search
        run_agent_turn(conv_id, "I am looking for a 2-bedroom apartment")

        # Step 2: Book me an appointment
        t2 = run_agent_turn(conv_id, "book me an appoinment")
        assert "i found 3" not in t2["response"].lower()

        # Step 3: Provide property, date, time, and personal details
        t3 = run_agent_turn(
            conv_id,
            f"The first one, on {d} at {t_slot}, my name is John Doe, phone +971501234567"
        )
        assert "confirm" in t3["response"].lower()
        assert t3.get("booking_step") == "confirm"
        assert "John Doe" in t3["response"] or t3.get("pending_appointment", {}).get("full_name") == "John Doe"

        # Step 4: Confirm booking
        t4 = run_agent_turn(conv_id, "Yes, please confirm")
        assert "confirmed" in t4["response"].lower()
        assert t4.get("appointment_status") == "confirmed"
        assert t4.get("appointment_id") is not None

    def test_step_by_step_details_then_apartment_then_confirm_and_cut_call(self):
        """
        User scenario:
        1. User: 'i want to book appoinment' -> Agent asks step-by-step for name
        2. User: 'Akhtar' -> Agent asks for phone number
        3. User: '+971501234567' -> Agent asks for email
        4. User: 'akhtar@example.com' -> Agent asks which apartment
        5. User: 'The first one in Dubai Marina' -> Agent asks date and time
        6. User: '{d} at {t_slot}' -> Agent summarizes and asks confirmation
        7. User: 'Yes please' -> Agent confirms, says 'thank you for calling', and cuts the call (call_ended=True)
        """
        conv_id = f"test_step_by_step_{os.getpid()}_{datetime.now().timestamp()}"
        d, t_slot = _get_available_test_slot("EV-001")

        # Step 0: Search listings
        run_agent_turn(conv_id, "I am looking for a 2-bedroom apartment")

        # Step 1: User requests to book appointment
        t1 = run_agent_turn(conv_id, "i want to book appoinment")
        assert "name" in t1["response"].lower()
        assert t1.get("booking_step") == "collect_name"

        # Step 2: User provides name
        t2 = run_agent_turn(conv_id, "Akhtar")
        assert "phone" in t2["response"].lower()
        assert t2.get("booking_step") == "collect_phone"

        # Step 3: User provides phone
        t3 = run_agent_turn(conv_id, "+971501234567")
        assert "email" in t3["response"].lower()
        assert t3.get("booking_step") == "collect_email"

        # Step 4: User provides email
        t4 = run_agent_turn(conv_id, "akhtar@example.com")
        assert "apartment" in t4["response"].lower() or "which" in t4["response"].lower()
        assert t4.get("booking_step") == "collect_property"

        # Step 5: User selects apartment
        t5 = run_agent_turn(conv_id, "The first one in Dubai Marina")
        assert "date" in t5["response"].lower() or "time" in t5["response"].lower()
        assert t5.get("booking_step") == "collect_date_time"

        # Step 6: User provides date & time
        t6 = run_agent_turn(conv_id, f"Can we do {d} at {t_slot}?")
        assert "confirm" in t6["response"].lower()
        assert t6.get("booking_step") == "confirm"
        assert "Akhtar" in t6["response"]

        # Step 7: User confirms
        t7 = run_agent_turn(conv_id, "Yes please confirm")
        assert "confirmed" in t7["response"].lower()
        assert "thank you for calling" in t7["response"].lower()
        assert t7.get("call_ended") is True
        assert t7.get("appointment_status") == "confirmed"
        assert t7.get("appointment_id") is not None


class TestUIIntegrityCheck:
    def test_frontend_ui_files_not_modified(self):
        """Strict check to ensure frontend static files were untouched."""
        ui_path = os.path.join("backend", "app", "static", "index.html")
        assert os.path.exists(ui_path), "index.html must exist"
        with open(ui_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Confirm 3-area layout elements remain intact
        assert 'aside class="sidebar"' in content
        assert 'main class="center-canvas"' in content
        assert 'aside class="conversation-panel"' in content
        assert "sidebar-call-btn" in content
        assert "CALL" in content
