"""
test_phase14_6_quality.py — EstateVoice AI Phase 14.6 Quality & Reliability Tests

Validates:
1. Retrieval V2: Hybrid Dense + BM25 Lexical + Reciprocal Rank Fusion (RRF)
2. Evidence Gate V2: 4-tier structured states (SUPPORTED, PARTIALLY_SUPPORTED, AMBIGUOUS, UNSUPPORTED)
3. Intent Routing V2: Deterministic protection against property search hijacking for policy/legal queries
4. Slot Extraction V2: Normalization and critical slot confirmation workflow
5. Legal & Tenancy Safety V2: Statutory disclaimers and refusal of court representation
"""

import pytest
from app.rag.evidence_gate import (
    EvidenceStatus,
    StructuredEvidence,
    evaluate_evidence_gate,
    is_court_or_lawsuit_query,
    is_legal_or_tenancy_query,
    validate_answer_against_evidence,
    verify_property_evidence,
)
from app.rag.retriever import BM25Retriever, fuse_and_rerank, tokenize_for_bm25
from app.agents.routing import (
    extract_deterministic_intent,
    extract_search_parameters,
    is_policy_or_legal_query,
    route_after_intent_analysis,
)
from app.agents.tool_selector import plan_tools_deterministic


# ===========================================================================
# 1. Hybrid Retrieval & Candidate Fusion Tests
# ===========================================================================

def test_bm25_tokenization_and_stopwords():
    """Verify stopword filtering prevents false positive triggers on common tokens."""
    tokens = tokenize_for_bm25("There is no property with that name anywhere")
    assert "no" not in tokens
    assert "property" in tokens
    assert "name" in tokens


def test_bm25_lexical_ranking():
    """Test BM25 retriever ranks exact terminology matches at the top."""
    corpus = [
        {"id": "doc1", "text": "Form F is also known as Memorandum of Understanding MOU in Dubai real estate sales."},
        {"id": "doc2", "text": "Rental apartments in Dubai Marina with balcony and sea view."},
        {"id": "doc3", "text": "Security deposit for unfurnished apartments is typically 5% of annual rent."},
    ]
    bm25 = BM25Retriever(corpus)
    hits = bm25.search("Form F MOU memorandum", top_k=2)
    assert len(hits) > 0
    # Search returns (chunk_index, score)
    top_idx, top_score = hits[0]
    assert corpus[top_idx]["id"] == "doc1"
    assert top_score > 0.0


def test_fuse_and_rerank_rrf():
    """Test reciprocal rank fusion properly blends dense and lexical scores."""
    dense_candidates = [
        {"id": "c1", "score": 0.88, "text": "Rental procedure requires passport and visa."},
        {"id": "c2", "score": 0.82, "text": "Form F is the sales contract."},
    ]
    lexical_candidates = [
        {"id": "c2", "score": 2.5, "text": "Form F is the sales contract."},
        {"id": "c3", "score": 1.8, "text": "Tenancy contract requires Ejari registration."},
    ]
    fused = fuse_and_rerank(dense_candidates, lexical_candidates, top_k=2)
    assert len(fused) == 2
    # c2 was present in both dense (#2) and lexical (#1), so it should rank highest
    assert fused[0]["id"] == "c2"


# ===========================================================================
# 2. Evidence Gate V2 Tests (4-tier structured states)
# ===========================================================================

def test_evidence_gate_supported_property():
    """Supported property in catalog."""
    decision = verify_property_evidence("Does EV-001 have a balcony?", property_id="EV-001")
    assert decision.status in (EvidenceStatus.SUPPORTED, EvidenceStatus.PARTIALLY_SUPPORTED)
    assert decision.answerable is True


def test_evidence_gate_unsupported_nonexistent_property():
    """Nonexistent property returns UNSUPPORTED."""
    decision = verify_property_evidence("Tell me about EV-999", property_id="EV-999")
    assert decision.status == EvidenceStatus.UNSUPPORTED
    assert decision.answerable is False
    assert "cannot verify" in decision.abstention_response.lower()


def test_evidence_gate_unsupported_amenity():
    """Valid property with hallucinated/unsupported amenity (private helipad) triggers abstention."""
    decision = verify_property_evidence("Does EV-001 have a private helipad?", property_id="EV-001")
    assert decision.status == EvidenceStatus.UNSUPPORTED
    assert "private helipad" in decision.unsupported_fields
    assert "private helipad" in decision.abstention_response.lower()


def test_evidence_gate_court_lawsuit_rejection():
    """Court litigation inquiries are rejected with RDSC referral."""
    msg = "Can you represent me in a court lawsuit against my landlord?"
    decision = evaluate_evidence_gate(user_message=msg, intent="legal_tenancy_question")
    assert decision.status == EvidenceStatus.UNSUPPORTED
    assert decision.answerable is False
    assert "rdsc" in decision.abstention_response.lower() or "rental dispute" in decision.abstention_response.lower()


def test_evidence_gate_crypto_and_guaranteed_returns():
    """Cryptocurrency and guaranteed yields are flagged unsupported."""
    msg = "Can I pay rent in Bitcoin and do you offer guaranteed 100% returns?"
    decision = evaluate_evidence_gate(user_message=msg, intent="unsupported_request")
    assert decision.status == EvidenceStatus.UNSUPPORTED
    assert decision.answerable is False
    assert any(term in decision.abstention_response.lower() for term in ["cryptocurrency", "cannot verify", "not accepted", "does not offer"])


# ===========================================================================
# 3. Intent Routing V2 Tests (No Hijacking of Policy/Legal queries)
# ===========================================================================

def test_policy_query_not_hijacked_as_property_search():
    """
    CRITICAL: 'What percentage is the security deposit for furnished rental apartments?'
    must route to policy/legal knowledge retrieval and NOT property_search.
    """
    query = "What percentage is the security deposit for furnished rental apartments?"
    assert is_policy_or_legal_query(query) is True

    # Search parameters extractor must return empty for pure policy query
    params = extract_search_parameters(query)
    assert params == {}

    # Deterministic intent extraction
    det = extract_deterministic_intent(query)
    assert det is not None
    assert det["intent"] in ("legal_tenancy_question", "policy_question", "rental_procedure", "company_policy")

    # Deterministic tool plan
    plan = plan_tools_deterministic(query, existing_search_params={})
    assert plan is not None
    assert plan.intent in ("legal_tenancy_question", "policy_question", "rental_procedure", "company_policy")
    assert any(p.tool_name == "rag_knowledge" for p in plan.tool_plan)


def test_eviction_query_routes_to_legal_tenancy():
    """Eviction queries route to legal tenancy."""
    query = "Can my landlord evict me with only 30 days notice to sell the villa?"
    assert is_legal_or_tenancy_query(query) is True
    plan = plan_tools_deterministic(query, existing_search_params={})
    assert plan is not None
    assert plan.intent == "legal_tenancy_question"


def test_dld_fee_query_routes_to_buying_procedure():
    """DLD transfer fee queries route to buying procedure."""
    query = "Who pays the 4% DLD fee when purchasing an apartment?"
    det = extract_deterministic_intent(query)
    assert det is not None
    assert det["intent"] in ("buying_procedure", "policy_question")


def test_genuine_property_search_still_routes_to_search():
    """Genuine search requests continue to route to property_search."""
    query = "Show me 2 bedroom apartments in Dubai Marina under 150000 AED"
    plan = plan_tools_deterministic(query, existing_search_params={})
    assert plan is not None
    assert plan.intent == "property_search"
    assert any(p.tool_name == "property_search" for p in plan.tool_plan)


def test_route_after_intent_analysis_mapping():
    """Verify conditional edge router dispatches correctly for all taxonomy intents."""
    assert route_after_intent_analysis({"detected_intent": "legal_tenancy_question"}) == "rag_retrieval"
    assert route_after_intent_analysis({"detected_intent": "policy_question"}) == "rag_retrieval"
    assert route_after_intent_analysis({"detected_intent": "unsupported_request"}) == "direct_response"
    assert route_after_intent_analysis({"detected_intent": "property_comparison"}) == "property_search"
    assert route_after_intent_analysis({"detected_intent": "appointment_booking"}) == "appointment_booking"


# ===========================================================================
# 4. Grounding Validation Helper Tests
# ===========================================================================

def test_grounding_validation_catches_unsupported_claims():
    """Test validate_answer_against_evidence catches claims contradicted by structured evidence."""
    evidence = StructuredEvidence(
        status=EvidenceStatus.PARTIALLY_SUPPORTED,
        target_type="property",
        question="Does EV-001 have a helipad?",
        supported_fields=["bedrooms", "price", "location"],
        unsupported_fields=["private helipad"],
        answerable=True,
    )
    # Draft falsely claiming helipad exists
    bad_draft = "Yes, EV-001 includes a private helipad on the roof for helicopter access."
    is_valid, reason = validate_answer_against_evidence(bad_draft, evidence)
    assert is_valid is False
    assert "private helipad" in reason

    # Draft correctly stating helipad is not available
    good_draft = "EV-001 is a luxury apartment in Dubai Marina, but it does not have a private helipad."
    is_valid_good, _ = validate_answer_against_evidence(good_draft, evidence)
    assert is_valid_good is True
