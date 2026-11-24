"""
test_conversational_voice_responses.py — EstateVoice AI Phase 10.2

Tests for Conversational Voice Response Presentation Layer:
- Internal property IDs are not spoken by default
- Property IDs are preserved only when caller explicitly asks
- Raw JSON, database fields, and status fields are not spoken
- Abbreviations (2BR, 3BR, 1BR, sqft) are converted to natural speech
- Multiple properties are summarized conversationally leading with count
- Useful customer-facing details (price, location, bedrooms, furnished) are preserved
- Proactive follow-up questions are included
- Appointment booking, confirmation, and alternatives sound conversational
- Human escalation and customer collection omit raw database keys
- Structured data remains intact for downstream tools and LangGraph
"""

from __future__ import annotations

import pytest
from app.services.voice_formatter import (
    BEDROOM_MAP,
    format_property_summary,
    format_spoken_response,
    is_asking_for_id,
    strip_and_rephrase_property_ids,
)
from app.services.voice_orchestrator import get_voice_orchestrator


@pytest.fixture
def sample_two_properties():
    return [
        {
            "property_id": "EV-025",
            "property_type": "Apartment",
            "bedrooms": 2,
            "location": "Jumeirah",
            "price": 300000,
            "transaction_type": "rent",
            "furnished": True,
            "status": "available",
            "property_features": ["Balcony", "Sea View"],
        },
        {
            "property_id": "EV-037",
            "property_type": "Apartment",
            "bedrooms": 2,
            "location": "Al Barsha",
            "price": 90000,
            "transaction_type": "rent",
            "furnished": False,
            "status": "available",
            "property_features": ["Covered Parking"],
        },
    ]


@pytest.fixture
def sample_single_property():
    return [
        {
            "property_id": "EV-006",
            "property_type": "Apartment",
            "bedrooms": 2,
            "location": "Downtown Dubai",
            "price": 180000,
            "transaction_type": "rent",
            "furnished": True,
            "status": "available",
            "property_features": ["Burj Khalifa View", "Pool Access"],
        }
    ]


def test_two_properties_summarized_conversationally(sample_two_properties):
    summary = format_property_summary(sample_two_properties)

    # 1. Must NOT speak internal IDs
    assert "EV-025" not in summary
    assert "EV-037" not in summary

    # 2. Must NOT speak raw status fields or database labels
    assert "status" not in summary.lower()
    assert "available" not in summary.lower()

    # 3. Must convert abbreviations
    assert "2BR" not in summary
    assert "two-bedroom" in summary.lower()

    # 4. Must lead with count
    assert summary.lower().startswith("i found two")

    # 5. Must mention key customer-facing details
    assert "Jumeirah" in summary
    assert "Al Barsha" in summary
    assert "300,000" in summary
    assert "90,000" in summary
    assert "furnished" in summary.lower()
    assert "unfurnished" in summary.lower()

    # 6. Must proactively ask follow-up question
    assert "?" in summary
    assert any(q in summary.lower() for q in ["would you like", "tell you more", "hear more"])


def test_property_id_preserved_when_user_asks(sample_two_properties):
    # When user explicitly asks for ID
    user_query = "What is the property ID for the Jumeirah apartment?"
    assert is_asking_for_id(user_query) is True

    summary = format_property_summary(sample_two_properties, user_message=user_query)
    assert "EV-025" in summary or "EV-037" in summary


def test_single_property_conversational_summary(sample_single_property):
    summary = format_property_summary(sample_single_property)

    assert "EV-006" not in summary
    assert "two-bedroom" in summary.lower()
    assert "Downtown Dubai" in summary
    assert "180,000" in summary
    assert "furnished" in summary.lower()
    assert "?" in summary


def test_three_or_more_properties_summary():
    props = [
        {"property_id": "EV-001", "bedrooms": 1, "property_type": "Apartment", "location": "Dubai Marina", "price": 95000, "furnished": True},
        {"property_id": "EV-002", "bedrooms": 2, "property_type": "Apartment", "location": "Downtown Dubai", "price": 180000, "furnished": False},
        {"property_id": "EV-003", "bedrooms": 3, "property_type": "Villa", "location": "Palm Jumeirah", "price": 450000, "furnished": True},
    ]
    summary = format_property_summary(props)

    assert "EV-001" not in summary
    assert "EV-002" not in summary
    assert "EV-003" not in summary
    assert "3" in summary or "three" in summary.lower()
    assert "Dubai Marina" in summary
    assert "Downtown Dubai" in summary
    assert "?" in summary


def test_raw_property_dump_transformed_by_spoken_formatter(sample_two_properties):
    raw_agent_reply = (
        "Property EV-025: A luxurious 2BR apartment in Jumeirah for rent at AED 300,000 (Furnished, available). "
        "Property EV-037: A spacious 2BR apartment in Al Barsha for rent at AED 90,000 (Unfurnished, available)."
    )
    spoken = format_spoken_response(raw_agent_reply, retrieved_properties=sample_two_properties)

    assert "EV-025" not in spoken
    assert "EV-037" not in spoken
    assert "Property EV-" not in spoken
    assert "two-bedroom" in spoken.lower()
    assert "2BR" not in spoken
    assert "Jumeirah" in spoken
    assert "Al Barsha" in spoken
    assert "?" in spoken


def test_appointment_confirmation_request_converted():
    raw_text = """I'd like to confirm your viewing appointment:

  Property : EV-006
  Date     : 2026-11-27
  Time     : 10:00
  Duration : 30 minutes

Would you like me to confirm this booking? (Yes/No)"""

    spoken = format_spoken_response(raw_text)

    assert "Property :" not in spoken
    assert "EV-006" not in spoken
    assert "November 27th" in spoken
    assert "10:00 AM" in spoken
    assert "30 minutes" in spoken
    assert "confirm this booking" in spoken.lower()


def test_appointment_confirmed_omits_technical_metadata():
    raw_text = """Your viewing appointment has been confirmed!

  Appointment ID : APPT-53130DA0
  Property       : EV-006
  Date           : 2026-11-27
  Time           : 10:00
  Status         : Confirmed

A confirmation email has been generated (Email ID: EMAIL-79D749FD) [local demo — no real email sent].

Please arrive 5 minutes early with a valid Emirates ID or passport."""

    spoken = format_spoken_response(raw_text)

    assert "APPT-53130DA0" not in spoken
    assert "EMAIL-79D749FD" not in spoken
    assert "EV-006" not in spoken
    assert "Appointment ID" not in spoken
    assert "Email ID" not in spoken
    assert "local demo" not in spoken
    assert "November 27th" in spoken
    assert "10:00 AM" in spoken
    assert "confirmed" in spoken.lower()


def test_appointment_alternatives_spoken_naturally():
    raw_text = """Sorry, that slot is not available: Time slot conflicts with an existing appointment.

Available alternatives:
• 2026-11-21 at 09:00
• 2026-11-21 at 09:45
• 2026-11-21 at 12:00

Please suggest another date and time."""

    spoken = format_spoken_response(raw_text)

    assert "•" not in spoken
    assert "November 21st" in spoken
    assert "9:00 AM" in spoken
    assert "9:45 AM" in spoken
    assert "12:00 PM" in spoken
    assert "?" in spoken


def test_human_escalation_omits_raw_ticket_id():
    raw_text = (
        "I have connected your request with our human support team. "
        "A senior property specialist has been assigned to your inquiry "
        "(Ticket ID: ESC-4F8B, Priority: High). "
        "An agent will review your conversation notes and contact you shortly."
    )
    spoken = format_spoken_response(raw_text)

    assert "ESC-4F8B" not in spoken
    assert "Ticket ID" not in spoken
    assert "human support team" in spoken
    assert "senior property specialist" in spoken


def test_customer_collection_omits_raw_customer_id():
    raw_text = (
        "Thank you! Your profile and property preferences have been successfully registered "
        "(Customer ID: CUST-A91B). Our Dubai advisory team will contact you with curated options."
    )
    spoken = format_spoken_response(raw_text)

    assert "CUST-A91B" not in spoken
    assert "Customer ID" not in spoken
    assert "successfully registered" in spoken


def test_abbreviation_conversion():
    raw_text = "This 3BR villa has 3,200 sqft and 1BR maid room."
    spoken = format_spoken_response(raw_text)

    assert "3BR" not in spoken
    assert "1BR" not in spoken
    assert "three-bedroom" in spoken
    assert "one-bedroom" in spoken
    assert "square feet" in spoken


def test_structured_tool_outputs_remain_intact(sample_two_properties):
    # Ensure internal structured properties dict is not mutated or stripped
    original_id1 = sample_two_properties[0]["property_id"]
    original_status = sample_two_properties[0]["status"]

    _ = format_property_summary(sample_two_properties)

    assert sample_two_properties[0]["property_id"] == original_id1
    assert sample_two_properties[0]["status"] == original_status


def test_voice_orchestrator_integration_spoken_response():
    orchestrator = get_voice_orchestrator()
    res = orchestrator.process_voice_turn(
        text_input="What properties do you have in Dubai Marina?",
        conversation_id="test_conv_spoken_voice",
        synthesize_audio=False,
    )

    assert res.status == "ok"
    assert res.agent_response != ""
    assert res.spoken_response is not None
    # Spoken response must not contain raw property IDs or 2BR abbreviations
    assert "Property EV-" not in res.spoken_response
    assert "2BR" not in res.spoken_response
    assert "?" in res.spoken_response


def test_hard_fix_never_speak_property_ids_single_property():
    """Verify single-property response strips Property EV-### without awkward grammar."""
    raw_input = "Property EV-001: Located in Dubai Marina, this apartment is furnished and available for rent at AED 110,000."
    cleaned = strip_and_rephrase_property_ids(raw_input)

    assert "EV-001" not in cleaned
    assert "EV 001" not in cleaned
    assert "EV001" not in cleaned
    assert "Property EV-" not in cleaned
    assert "property EV-" not in cleaned
    assert cleaned == "Located in Dubai Marina, this apartment is furnished and available for rent at AED 110,000."


def test_hard_fix_never_speak_property_ids_multi_property():
    """Verify multi-property responses exclude EV-001, EV-013, EV-025 and variants."""
    props = [
        {"property_id": "EV-001", "bedrooms": 2, "property_type": "Apartment", "location": "Dubai Marina", "price": 110000, "furnished": True},
        {"property_id": "EV-013", "bedrooms": 2, "property_type": "Apartment", "location": "Deira", "price": 55000, "furnished": False},
    ]
    raw_input = "Property EV-001: Located in Dubai Marina... Property EV-013: In Deira..."
    spoken_response = format_spoken_response(raw_input, retrieved_properties=props)

    # Absolute assertions required by prompt
    assert "EV-001" not in spoken_response
    assert "EV-013" not in spoken_response
    assert "EV-025" not in spoken_response

    # Variant checks
    assert "EV 001" not in spoken_response
    assert "EV001" not in spoken_response
    assert "Property EV-001" not in spoken_response
    assert "property EV-001" not in spoken_response
    assert "Property EV 001" not in spoken_response
    assert "Property EV-013" not in spoken_response

    # Verify structured property IDs remain available internally
    assert props[0]["property_id"] == "EV-001"
    assert props[1]["property_id"] == "EV-013"


def test_hard_fix_all_variants_cleaned():
    """Verify all regex variants (EV 001, EV001, Property EV-001, property EV-013) are stripped."""
    variants = [
        "Property EV-001: Located in Dubai Marina",
        "property EV-001 is available for rent.",
        "Check out EV 001 in Marina.",
        "EV001 is a nice two-bedroom home.",
        "Property EV-013: In Deira, this option is unfurnished.",
        "EV-025 in Jumeirah is available.",
        "Property EV-037 in Al Barsha.",
    ]

    for v in variants:
        cleaned = strip_and_rephrase_property_ids(v)
        assert "EV-001" not in cleaned
        assert "EV-013" not in cleaned
        assert "EV-025" not in cleaned
        assert "EV-037" not in cleaned
        assert "EV 001" not in cleaned
        assert "EV001" not in cleaned
        assert "Property EV-" not in cleaned
        assert "property EV-" not in cleaned

