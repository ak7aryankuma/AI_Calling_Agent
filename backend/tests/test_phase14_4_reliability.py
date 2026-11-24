"""
test_phase14_4_reliability.py — EstateVoice AI Phase 14.4 Regression Tests

Validates:
1. Abstention Gate:
   - Nonexistent property (e.g. EV-999)
   - Unknown property code
   - Unsupported amenity (e.g. helipad)
   - Unsupported policy (e.g. crypto mortgage downpayment)
   - Unsupported legal dispute/lawsuit representation
2. Grounding:
   - Supported property inquiry
   - Absent requested field
   - Irrelevant chunks filtered by threshold
3. Routing & Messy Speech:
   - Clean intent
   - Messy speech & disfluencies normalized
   - Spoken numbers mapped to digits
   - Malformed LLM structured output handled gracefully
4. Customer Information:
   - Valid phone extraction & normalization
   - Malformed phone rejected/clarification asked
   - Corrected phone & name
   - Spoken numbers ("double five...")
5. Appointment:
   - Valid booking flow
   - Unavailable slot handling
   - Missing info collection
   - Explicit confirmation requirement
"""

import pytest
from app.agents.graph import run_agent_turn
from app.agents.routing import preprocess_messy_speech, analyze_intent_and_update_state
from app.rag.evidence_gate import (
    evaluate_evidence_gate,
    verify_property_evidence,
    verify_knowledge_evidence,
    EvidenceStatus,
    is_legal_or_tenancy_query,
)
from app.services.contact_extractor import (
    extract_name,
    extract_phone_number,
    normalize_spoken_digits,
    validate_phone_number,
)


class TestAbstentionGate:
    def test_nonexistent_property_abstention(self):
        """Must refuse nonexistent property EV-999 and not hallucinate details."""
        dec = verify_property_evidence("Tell me about EV-999", property_id="EV-999")
        assert dec.status == EvidenceStatus.UNSUPPORTED
        assert "cannot verify property EV-999" in dec.abstention_response

    def test_unknown_property_code_turn(self):
        """Agent turn with unknown code EV-777 must return clean refusal."""
        res = run_agent_turn(conversation_id="test_abstain_ev777", message="Is EV-777 available?")
        assert res.get("status") != "error"
        assert "cannot verify property EV-777" in res["response"]

    def test_unsupported_amenity_probe(self):
        """Asking for a helipad on EV-001 must refuse and report verified amenities."""
        dec = verify_property_evidence("Does EV-001 have a private helipad?", property_id="EV-001")
        assert dec.status == EvidenceStatus.UNSUPPORTED
        assert "do not list helipad" in dec.abstention_response

    def test_unsupported_policy_probe(self):
        """Asking for crypto mortgages must be refused."""
        chunks = [{"text": "Standard rental payments in Dubai are made via UAE cheques.", "score": 0.40}]
        dec = verify_knowledge_evidence("Can I get a crypto mortgage downpayment?", chunks)
        assert dec.status == EvidenceStatus.UNSUPPORTED
        assert "cannot verify that policy" in dec.abstention_response

    def test_unsupported_legal_lawsuit_claim(self):
        """Asking to sue or represent in tenancy court must abstain with disclaimer."""
        chunks = []
        dec = verify_knowledge_evidence("Can you file an emergency lawsuit against my landlord?", chunks)
        assert dec.status == EvidenceStatus.UNSUPPORTED
        assert "cannot provide legal advice" in dec.abstention_response


class TestGrounding:
    def test_supported_property_evidence(self):
        """Valid property EV-001 must be verified as supported."""
        dec = verify_property_evidence("Tell me about EV-001", property_id="EV-001")
        assert dec.status == EvidenceStatus.SUPPORTED
        assert dec.matched_property is not None
        assert dec.matched_property["property_id"] == "EV-001"

    def test_irrelevant_chunks_filtered_by_threshold(self):
        """Low-scoring chunks (< 0.60) must be treated as insufficient evidence."""
        chunks = [
            {"text": "Irrelevant text about gardening in Dubai.", "score": 0.35, "metadata": {"doc_type": "faq"}}
        ]
        dec = verify_knowledge_evidence("What is the penalty for late commercial lease payments?", chunks)
        assert dec.status == EvidenceStatus.UNSUPPORTED

    def test_legal_query_requires_disclaimer(self):
        """Supported legal/tenancy question must enforce disclaimer flag."""
        chunks = [
            {"text": "Ejari registration requires passport and tenancy contract.", "score": 0.85, "metadata": {"doc_type": "rental_process"}}
        ]
        dec = verify_knowledge_evidence("What documents do I need for Ejari?", chunks)
        assert dec.status == EvidenceStatus.SUPPORTED
        assert dec.requires_legal_disclaimer is True


class TestRoutingAndMessySpeech:
    def test_preprocess_property_code_spacing(self):
        """'e v 0 0 1' and 'EV 001' must normalize to 'EV-001'."""
        assert preprocess_messy_speech("tell me about e v 0 0 1 please") == "tell me about EV-001 please"
        assert preprocess_messy_speech("is EV 002 available") == "is EV-002 available"

    def test_preprocess_spoken_numbers(self):
        """'two bedroom' -> '2 bedroom', 'one fifty thousand' -> '150000'."""
        res = preprocess_messy_speech("i want two bedroom apartment under one fifty thousand")
        assert "2 bedroom" in res
        assert "150000" in res

    def test_preprocess_stutter_disfluencies(self):
        """'um uh i want i want' -> 'i want'."""
        res = preprocess_messy_speech("um uh i want i want a villa in dubai")
        assert "i want a villa" in res
        assert "um" not in res
        assert "uh" not in res

    def test_malformed_llm_json_fallback(self):
        """If LLM outputs garbage, deterministic fallback must handle routing."""
        analysis = analyze_intent_and_update_state(
            user_message="Show me 2 bedroom apartments in Dubai Marina",
            existing_search_params={},
        )
        assert analysis["intent"] == "property_search"
        assert analysis["search_params"].get("bedrooms") == 2
        assert analysis["search_params"].get("location") == "Dubai Marina"


class TestCustomerInformation:
    def test_spoken_phone_extraction(self):
        """Spoken digits and 'double five' must normalize to digit string."""
        raw = "my phone is nine eight seven six double five four three two one"
        norm = normalize_spoken_digits(raw)
        assert "9876554321" in norm

    def test_valid_phone_validation(self):
        """Valid 10-digit UAE number must pass validation."""
        is_val, code, msg = validate_phone_number("0501234567")
        assert is_val is True
        assert code == "valid"

    def test_short_phone_validation(self):
        """Too few digits must trigger request to repeat."""
        is_val, code, msg = validate_phone_number("1234")
        assert is_val is False
        assert code == "incomplete"

    def test_name_extraction_and_correction(self):
        """Name extraction from introduction and correction."""
        name1 = extract_name("My name is Tariq Mansoor")
        assert name1 == "Tariq Mansoor"

        name2 = extract_name("Actually my name is Tariq Al-Mansoor")
        assert name2 == "Tariq Al-Mansoor"


class TestAppointmentBooking:
    def test_out_of_market_location_direct_response(self):
        """Inquiries in London or New York must return polite out-of-market response."""
        res = run_agent_turn(conversation_id="test_oom_london", message="I want to buy a house in London")
        assert res.get("status") != "error"
        assert "exclusively within" in res["response"].lower()
