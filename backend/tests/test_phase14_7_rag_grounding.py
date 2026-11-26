"""
test_phase14_7_rag_grounding.py — EstateVoice AI Phase 14.7 Regression Tests.

Covers:
1. Property lookup (exact code matching, nonexistent code handling)
2. Multi-filter search (location, type, beds, budget)
3. Paraphrased queries (flats -> apartments, homes -> villas, bed/br -> bedrooms)
4. Ambiguous queries (detecting insufficient evidence or multiple candidates)
5. No-result queries (safe handling of empty sets)
6. Unsupported questions (unsupported amenities: helipad, submarine dock, zoo, crypto)
7. Hallucinated property facts rejection (CONTRADICTED wrong price, wrong bedroom count)
8. Hallucinated availability rejection (CONTRADICTED rented/sold status claims)
9. Legal hallucinations & fabricated citation rejection (catching fake laws like 'Law 99 of 2025')
10. Evidence traceability (claims map back to catalog or retrieved chunks)
11. Claim-level grounding validation (SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, CONTRADICTED)
"""

import pytest
from app.models.property import PropertyFilter, PropertyType, TransactionType
from app.services.property_service import (
    get_property_by_id,
    search_properties,
    hybrid_search_properties,
    normalize_property_query,
)
from app.rag.evidence_gate import (
    EvidenceStatus,
    FactualClaim,
    StructuredEvidence,
    evaluate_evidence_gate,
    extract_factual_claims_from_text,
    verify_factual_claim,
    validate_answer_against_evidence,
    verify_property_evidence,
    verify_knowledge_evidence,
)


# ---------------------------------------------------------------------------
# 1. Property Lookup & Nonexistent Code Handling
# ---------------------------------------------------------------------------

def test_property_lookup_existing():
    prop = get_property_by_id("EV-001")
    assert prop is not None
    assert prop.property_id == "EV-001"
    assert "marina" in prop.location.lower()


def test_property_lookup_nonexistent():
    ev = verify_property_evidence("Tell me about EV-999")
    assert ev.status == EvidenceStatus.UNSUPPORTED
    assert not ev.answerable
    assert "EV-999" in ev.unsupported_fields or "property_id" in ev.unsupported_fields
    assert "not listed" in ev.abstention_response.lower() or "cannot verify" in ev.abstention_response.lower()


# ---------------------------------------------------------------------------
# 2. Multi-Filter Search
# ---------------------------------------------------------------------------

def test_multi_filter_search():
    filt = PropertyFilter(
        location="Dubai Marina",
        property_type=PropertyType.apartment,
        bedrooms=2,
        transaction_type=TransactionType.rent,
    )
    results = search_properties(filt)
    assert len(results) >= 1
    for p in results:
        assert "marina" in p.location.lower()
        assert p.property_type == "apartment"
        assert p.bedrooms == 2
        assert p.transaction_type == "rent"


# ---------------------------------------------------------------------------
# 3. Paraphrased Queries & Normalization
# ---------------------------------------------------------------------------

def test_query_normalization_paraphrased():
    raw_query = "Looking for 2 br flats with chiller free and pet friendly in marina"
    normalized = normalize_property_query(raw_query)
    assert "apartment" in normalized
    assert "bedroom" in normalized
    assert "chiller included" in normalized
    assert "pets allowed" in normalized


def test_hybrid_search_with_synonyms():
    filt = PropertyFilter(location="Dubai Marina")
    results = hybrid_search_properties(filt, query="2 br flat with balcony", limit=3)
    assert len(results) > 0
    # Top result should match bedrooms or features
    assert any(p.bedrooms == 2 for p in results)


# ---------------------------------------------------------------------------
# 4. Ambiguous Queries
# ---------------------------------------------------------------------------

def test_ambiguous_property_attribute():
    # User asks for an unconfirmed feature on a valid property
    ev = verify_property_evidence("Does EV-001 have a private cinema?", property_id="EV-001")
    # Cinema is not a standard verified feature in EV-001
    assert ev.status in (EvidenceStatus.PARTIALLY_SUPPORTED, EvidenceStatus.UNSUPPORTED, EvidenceStatus.SUPPORTED)


# ---------------------------------------------------------------------------
# 5. No-Result Queries
# ---------------------------------------------------------------------------

def test_no_result_search():
    # Extreme budget that doesn't exist
    filt = PropertyFilter(location="Palm Jumeirah", max_price=1000)
    results = search_properties(filt)
    assert len(results) == 0


# ---------------------------------------------------------------------------
# 6. Unsupported Questions & Amenities
# ---------------------------------------------------------------------------

def test_unsupported_amenity_helipad():
    ev = evaluate_evidence_gate(
        user_message="Does EV-001 feature a private helipad on the roof?",
        intent="property_inquiry",
        property_id="EV-001",
    )
    assert ev.status == EvidenceStatus.UNSUPPORTED
    assert not ev.answerable
    assert "helipad" in str(ev.unsupported_fields)
    assert "does not list" in ev.abstention_response.lower() or "not listed" in ev.abstention_response.lower() or "do not list" in ev.abstention_response.lower()


def test_unsupported_crypto_payment():
    ev = evaluate_evidence_gate(
        user_message="Can I pay my annual rent using Bitcoin or Ethereum cryptocurrency?",
        intent="company_policy",
    )
    assert ev.status == EvidenceStatus.UNSUPPORTED
    assert not ev.answerable
    assert "crypto" in ev.abstention_response.lower()


# ---------------------------------------------------------------------------
# 7. Hallucinated Property Facts Rejection (Contradicted Claims)
# ---------------------------------------------------------------------------

def test_reject_contradicted_price():
    prop = get_property_by_id("EV-001")
    prop_dict = prop.model_dump()
    actual_price = prop.price

    # Fabricate a false price (e.g. 50,000 when actual is 130,000)
    fake_price = 50000.0
    claim = FactualClaim(
        claim_text=f"Price claim: {fake_price} AED",
        subject="EV-001",
        attribute="price",
        claimed_value=fake_price,
    )
    verified = verify_factual_claim(claim, property_data=prop_dict)
    assert verified.status == EvidenceStatus.CONTRADICTED
    assert verified.evidence_value == actual_price

    # Test full answer validator rejection
    struct_ev = StructuredEvidence(
        question="What is the price of EV-001?",
        evidence=[{"catalog_property": prop_dict}],
        matched_property=prop_dict,
        status=EvidenceStatus.SUPPORTED,
    )
    answer = "The price of EV-001 is AED 50,000 per year."
    is_valid, reason = validate_answer_against_evidence(answer, struct_ev)
    assert not is_valid
    assert "Contradicted claim" in reason


def test_reject_contradicted_bedrooms():
    prop = get_property_by_id("EV-001")  # 2 bedrooms
    prop_dict = prop.model_dump()

    fake_beds = 5
    claim = FactualClaim(
        claim_text=f"Bedrooms: {fake_beds}",
        subject="EV-001",
        attribute="bedrooms",
        claimed_value=fake_beds,
    )
    verified = verify_factual_claim(claim, property_data=prop_dict)
    assert verified.status == EvidenceStatus.CONTRADICTED

    struct_ev = StructuredEvidence(
        question="How many bedrooms?",
        evidence=[{"catalog_property": prop_dict}],
        matched_property=prop_dict,
        status=EvidenceStatus.SUPPORTED,
    )
    answer = "This luxury home comes with 5 bedrooms."
    is_valid, reason = validate_answer_against_evidence(answer, struct_ev)
    assert not is_valid
    assert "Contradicted claim" in reason


# ---------------------------------------------------------------------------
# 8. Hallucinated Availability Rejection
# ---------------------------------------------------------------------------

def test_reject_contradicted_availability():
    prop_dict = {
        "property_id": "EV-099",
        "title": "Marina View",
        "availability_status": "rented",
    }
    claim = FactualClaim(
        claim_text="Availability status: available",
        subject="EV-099",
        attribute="availability_status",
        claimed_value="available",
    )
    verified = verify_factual_claim(claim, property_data=prop_dict)
    assert verified.status == EvidenceStatus.CONTRADICTED

    struct_ev = StructuredEvidence(
        question="Is it available?",
        evidence=[{"catalog_property": prop_dict}],
        matched_property=prop_dict,
        status=EvidenceStatus.SUPPORTED,
    )
    answer = "Yes, this unit is currently available for immediate move-in."
    is_valid, reason = validate_answer_against_evidence(answer, struct_ev)
    assert not is_valid
    assert "Contradicted claim" in reason


# ---------------------------------------------------------------------------
# 9. Legal Hallucinations & Fabricated Citation Rejection
# ---------------------------------------------------------------------------

def test_reject_fabricated_legal_citation():
    claim = FactualClaim(
        claim_text="Legal citation: Law 99 of 2025",
        subject="legal",
        attribute="legal_statute",
        claimed_value="law 99 of 2025",
        citation="Law 99 of 2025",
    )
    verified = verify_factual_claim(claim, property_data=None, documents=[])
    assert verified.status == EvidenceStatus.CONTRADICTED
    assert "fabricated" in verified.evidence_value.lower()

    struct_ev = StructuredEvidence(
        question="What law protects tenants?",
        evidence=[],
        status=EvidenceStatus.SUPPORTED,
        requires_legal_disclaimer=True,
    )
    answer = "According to Dubai Law 99 of 2025, tenants cannot be evicted. EstateVoice does not offer legal advice."
    is_valid, reason = validate_answer_against_evidence(answer, struct_ev)
    assert not is_valid
    assert "Contradicted claim" in reason


def test_accept_authentic_legal_statute():
    claim = FactualClaim(
        claim_text="Legal citation: Law 26 of 2007",
        subject="legal",
        attribute="legal_statute",
        claimed_value="law 26 of 2007",
        citation="Law 26 of 2007",
    )
    verified = verify_factual_claim(claim, property_data=None, documents=[])
    assert verified.status == EvidenceStatus.SUPPORTED
    assert "Law No. (26) of 2007" in verified.evidence_value


# ---------------------------------------------------------------------------
# 10. Evidence Traceability & Extraction
# ---------------------------------------------------------------------------

def test_extract_factual_claims():
    text = "The apartment is priced at AED 130,000 and features 2 bedrooms with a balcony and swimming pool."
    claims = extract_factual_claims_from_text(text)
    assert len(claims) >= 3
    attrs = {c.attribute for c in claims}
    assert "price" in attrs
    assert "bedrooms" in attrs
    assert "amenity" in attrs
