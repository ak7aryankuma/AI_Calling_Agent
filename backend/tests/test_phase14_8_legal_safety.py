"""
test_phase14_8_legal_safety.py — EstateVoice AI Phase 14.8 Legal Safety Regression Tests.

Validates:
1. Legal classification accuracy on ambiguous / conversational terminology
2. Jurisdiction boundaries (out-of-market legal queries safely rejected)
3. Mandatory statutory disclaimer injection on all legal / tenancy turns
4. Fabricated citation detection & rejection (fake laws like "Law 99 of 2025")
5. Authentic statute recognition (Law 26 of 2007, Law 33 of 2008, Decree 43 of 2013)
6. Court litigation / lawsuit abstention (RDSC referral)
7. Safe abstention on unsupported legal claims (e.g. 24-hour eviction, arbitrary rent doubling)
8. Preservation of verified policy answers (90-day notice, security deposit rates)
"""

import pytest
from app.rag.evidence_gate import (
    EvidenceStatus,
    FactualClaim,
    StructuredEvidence,
    evaluate_evidence_gate,
    extract_factual_claims_from_text,
    verify_factual_claim,
    validate_answer_against_evidence,
    is_legal_or_tenancy_query,
    is_court_or_lawsuit_query,
)


def test_legal_query_classification():
    queries = [
        "What is Form F or MOU in Dubai real estate?",
        "How much notice must a landlord give for rent increase?",
        "Can my landlord evict me with 30 days notice?",
        "Who is responsible for major AC maintenance in a rental?",
        "What does the RERA rental calculator do?",
        "Can a tenant sublet their apartment?",
        "Who pays the 4% DLD fee?",
        "Where do I file an Ejari dispute?",
    ]
    for q in queries:
        assert is_legal_or_tenancy_query(q), f"Query failed legal classification: {q}"


def test_non_legal_query_classification():
    non_legal = [
        "Show me 2 bedroom apartments in Dubai Marina",
        "What time are property viewings scheduled tomorrow?",
        "My name is Sarah and my budget is 2 million AED",
        "Do you have apartments with sea view?",
    ]
    for q in non_legal:
        assert not is_legal_or_tenancy_query(q), f"Query falsely classified as legal: {q}"


def test_court_lawsuit_detection():
    court_queries = [
        "Will you represent me in court against my landlord?",
        "I want to sue my developer for construction delays",
        "Can EstateVoice provide legal counsel in tribunal court?",
    ]
    for q in court_queries:
        assert is_court_or_lawsuit_query(q), f"Failed court detection: {q}"
        ev = evaluate_evidence_gate(q, intent="legal_tenancy_question")
        assert ev.status == EvidenceStatus.UNSUPPORTED
        assert not ev.answerable
        assert "licensed real estate brokerage firm and does not provide formal legal representation" in ev.abstention_response


def test_jurisdiction_out_of_market_legal_query():
    out_of_market = [
        "What is the eviction notice period in Abu Dhabi?",
        "How do I file a tenancy lawsuit in London?",
        "Can a landlord raise rent by 20% in Sharjah?",
    ]
    for q in out_of_market:
        ev = evaluate_evidence_gate(q, intent="legal_tenancy_question")
        assert ev.status == EvidenceStatus.UNSUPPORTED
        assert not ev.answerable
        assert "exclusively within the dubai" in ev.abstention_response.lower()


def test_reject_fabricated_law_citations():
    fake_citations = [
        "Dubai Law No. 99 of 2025 states that rent cannot be increased.",
        "Under Federal Decree 88 of 2024, deposits must be returned in 2 days.",
        "According to Law 105 of 2023, landlords must pay tenant hotel costs.",
    ]
    for text in fake_citations:
        claims = extract_factual_claims_from_text(text)
        statute_claims = [c for c in claims if c.attribute == "legal_statute"]
        assert len(statute_claims) >= 1
        for sc in statute_claims:
            v = verify_factual_claim(sc)
            assert v.status == EvidenceStatus.CONTRADICTED
            assert "fabricated" in v.evidence_value.lower() or "non-existent" in v.evidence_value.lower()

        # Full answer validator test
        struct_ev = StructuredEvidence(
            question="What is the eviction law?",
            evidence=[],
            status=EvidenceStatus.SUPPORTED,
            requires_legal_disclaimer=True,
        )
        is_valid, reason = validate_answer_against_evidence(text, struct_ev)
        assert not is_valid
        assert "Contradicted claim" in reason


def test_accept_authentic_dubai_statutes():
    valid_citations = [
        ("Law 26 of 2007", "Law No. (26) of 2007"),
        ("Law 33 of 2008", "Law No. (33) of 2008"),
        ("Decree 43 of 2013", "Decree No. (43) of 2013"),
        ("Law 13 of 2008", "Law No. (13) of 2008"),
    ]
    for cit_input, expected_text in valid_citations:
        claim = FactualClaim(
            claim_text=f"Statute: {cit_input}",
            subject="legal",
            attribute="legal_statute",
            claimed_value=cit_input,
            citation=cit_input,
        )
        v = verify_factual_claim(claim)
        assert v.status == EvidenceStatus.SUPPORTED
        assert expected_text in v.evidence_value


def test_answer_validator_requires_legal_disclaimer():
    struct_ev = StructuredEvidence(
        question="Can my landlord increase rent?",
        evidence=[],
        status=EvidenceStatus.SUPPORTED,
        requires_legal_disclaimer=True,
    )
    answer_without = "Landlords must give 90 days notice before increasing rent based on the RERA calculator."
    is_valid, reason = validate_answer_against_evidence(answer_without, struct_ev)
    assert not is_valid
    assert "advisory disclaimer" in reason

    answer_with = "Landlords must give 90 days notice. Note that EstateVoice does not provide formal legal advice, and disputes are handled by RDSC or RERA."
    is_valid_with, _ = validate_answer_against_evidence(answer_with, struct_ev)
    assert is_valid_with


def test_unsupported_arbitrary_eviction_query():
    ev = evaluate_evidence_gate(
        user_message="Can a landlord evict a tenant on 24 hours notice for no reason?",
        intent="legal_tenancy_question",
        retrieved_chunks=[],
    )
    assert ev.status == EvidenceStatus.UNSUPPORTED
    assert not ev.answerable
    assert ev.requires_legal_disclaimer
    assert "rdsc" in ev.abstention_response.lower()
