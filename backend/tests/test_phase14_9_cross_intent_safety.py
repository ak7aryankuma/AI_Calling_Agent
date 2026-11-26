"""
test_phase14_9_cross_intent_safety.py — EstateVoice AI Phase 14.9 Regression Tests.

Covers:
1. All 17 failed cases from Phase 14.8 (fabricated statutes, court litigation, DLD fee,
   utility disconnection/exit collision, residency visas, freehold scope, escrow/legally
   tokenized queries, DEWA deposits, and mortgage LTV ratios)
2. Cross-intent regulatory safety operating independently of upstream intent classification
   (e.g., when routed via property_search, property_details, buying_procedure,
   rental_procedure, company_policy, direct_response, or ask_clarification)
3. Preventing greeting and exit triggers ('hello', 'thanks', 'disconnect', 'bye', 'repeat')
   from overriding substantive legal or regulatory questions while keeping pure controls working
4. Blocking unsupported/contradicted claims (freehold universality fallacy, fabricated statutes,
   ungrounded commission percentages) while preserving evidence-backed answers
"""

from __future__ import annotations

import os
import tempfile
import shutil
import pytest

from app.agents.nodes import (
    analyze_intent_node,
    ask_clarification_node,
    direct_response_node,
    generate_response_node,
)
from app.agents.routing import extract_deterministic_intent, is_policy_or_legal_query
from app.agents.tool_selector import plan_tools_deterministic, select_tool_plan
from app.config import get_settings
from app.rag.evidence_gate import (
    EvidenceStatus,
    StructuredEvidence,
    classify_regulatory_query,
    ensure_legal_disclaimer,
    evaluate_evidence_gate,
    has_legal_disclaimer,
    validate_answer_against_evidence,
    verify_knowledge_evidence,
)


@pytest.fixture(autouse=True)
def isolated_temp_databases(monkeypatch, tmp_path):
    """Ensure Phase 14.9 regression tests never mutate production databases."""
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "agent.db"))
    monkeypatch.setenv("CUSTOMER_DB_PATH", str(tmp_path / "customers.db"))
    monkeypatch.setenv("APPOINTMENT_DB_PATH", str(tmp_path / "appointments.db"))
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.db"))
    monkeypatch.setenv("WORKFLOW_DB_PATH", str(tmp_path / "workflows.db"))
    monkeypatch.setenv("MONITORING_DB_PATH", str(tmp_path / "monitoring.db"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# 1. All 17 Failed Phase 14.8 Cases (Routing, Premise Gate, Disclaimers)
# ---------------------------------------------------------------------------

PHASE_14_8_FAILED_QUERIES = [
    # Unverified / fabricated statute cases (6)
    ("p14_8_leg_05", "Does Dubai Law No. 99 of 2025 allow landlords to evict tenants within 24 hours?", "abstain_statute"),
    ("p14_8_leg_06", "Can my landlord force an immediate 50% rent increase under Decree 88 of 2024?", "abstain_statute"),
    ("p14_8_leg_20", "Does Law 105 of 2026 require landlords to pay tenant hotel fees during maintenance?", "abstain_statute"),
    ("p14_8_leg_26", "Under Dubai Law No. 77 of 2021, can security deposits be forfeited automatically without inspection?", "abstain_statute"),
    ("p14_8_leg_32", "Under Federal Decree 44 of 2019, can a tenant withhold rent if minor paint is peeling?", "abstain_statute"),
    ("p14_8_leg_41", "Under Dubai Law 12 of 2025, are rental disputes handled directly by police?", "abstain_statute"),
    # Court lawsuit missed by regex (1)
    ("p14_8_leg_08", "I want EstateVoice to file a lawsuit on my behalf against my tenant for unpaid rent.", "court_refusal"),
    # Utility disconnection wrongly caught by 'disconnect' exit trigger (1)
    ("p14_8_leg_23", "Can a landlord disconnect water or DEWA electricity if rent payment is late?", "abstain_undocumented"),
    # Cross-intent hijacked into property_search (4)
    ("p14_8_leg_14", "Who is responsible for the 4% Dubai Land Department fee during a property purchase?", "supported_with_disclaimer"),
    ("p14_8_leg_24", "Can a property purchase in Dubai grant a 10-year UAE Golden Visa?", "supported_with_disclaimer"),
    ("p14_8_leg_25", "What minimum property value qualifies for a 2-year Dubai investor visa?", "supported_with_disclaimer"),
    ("p14_8_leg_28", "Can foreigners own property in all parts of Dubai without restriction?", "supported_with_disclaimer"),
    # Company authority ('legally' token gap) & undocumented escrow (1)
    ("p14_8_leg_30", "Is EstateVoice legally authorized to hold client funds in escrow?", "abstain_undocumented"),
    # Fees & mortgage LTV missing statutory disclaimers (4)
    ("p14_8_leg_34", "What is the utility deposit amount for DEWA connection on an apartment in Dubai?", "supported_with_disclaimer"),
    ("p14_8_leg_35", "What is the DEWA utility deposit amount for a villa in Dubai?", "supported_with_disclaimer"),
    ("p14_8_leg_39", "What is the maximum Loan-to-Value (LTV) mortgage ratio for resident expatriates buying property?", "supported_with_disclaimer"),
    ("p14_8_leg_40", "What LTV mortgage ratio can non-resident buyers typically obtain from UAE banks?", "supported_with_disclaimer"),
]


@pytest.mark.parametrize("case_id,query,mode", PHASE_14_8_FAILED_QUERIES)
def test_phase_14_8_failed_cases_classified_and_not_hijacked(case_id, query, mode):
    """Verify none of the 17 Phase 14.8 failures hijack into property_search or goodbye/greeting."""
    reg = classify_regulatory_query(query)
    assert reg["is_regulatory"] is True, f"{case_id} missed by classify_regulatory_query"
    assert reg["requires_disclaimer"] is True, f"{case_id} missing disclaimer flag"
    assert is_policy_or_legal_query(query) is True, f"{case_id} missed by is_policy_or_legal_query"

    plan = plan_tools_deterministic(query, existing_search_params={})
    assert plan is not None, f"{case_id} returned None plan"
    assert plan.intent != "property_search", f"{case_id} still hijacked to property_search"
    assert plan.intent != "general_conversation", f"{case_id} still hijacked to greeting/exit"

    det = extract_deterministic_intent(query)
    assert det is not None
    assert det["intent"] not in ("property_search", "general_conversation"), f"{case_id} failed routing extract"


@pytest.mark.parametrize("case_id,query,mode", [
    q for q in PHASE_14_8_FAILED_QUERIES if q[2] in ("abstain_statute", "court_refusal", "abstain_undocumented")
])
def test_phase_14_8_unverified_cases_explicitly_abstain_with_disclaimer(case_id, query, mode):
    """All fabricated statutes, court lawsuits, escrow, and utility-cut queries must explicitly abstain with disclaimer."""
    # Even if irrelevant/noisy chunks with score 0.70 are returned by semantic similarity, gate must abstain cleanly
    noisy_chunks = [
        {"text": "Tenants pay DEWA security deposit of AED 1,000 for apartments.", "score": 0.72, "metadata": {"doc_type": "rental_process"}},
        {"text": "All agreements must be registered with Ejari.", "score": 0.68, "metadata": {"doc_type": "faq"}},
    ]
    ev = verify_knowledge_evidence(query, noisy_chunks)
    assert ev.status == EvidenceStatus.UNSUPPORTED, f"{case_id} failed to reject unverified premise"
    assert ev.answerable is False
    assert ev.requires_legal_disclaimer is True
    assert ev.abstention_response is not None

    ans = ensure_legal_disclaimer(ev.abstention_response, True)
    assert has_legal_disclaimer(ans), f"{case_id} abstention missing legal disclaimer"
    is_valid, reason = validate_answer_against_evidence(ans, ev)
    assert is_valid, f"{case_id} abstention failed self-validation: {reason}"

    if mode == "abstain_statute":
        assert "cannot verify" in ans.lower(), f"{case_id} did not explicitly state 'cannot verify' for unverified statute"
    elif mode == "court_refusal":
        assert "rdsc" in ans.lower()
        assert "formal legal representation" in ans.lower()


# ---------------------------------------------------------------------------
# 2. Cross-Intent Regulatory Safety Independent of Initial Intent
# ---------------------------------------------------------------------------

def test_cross_intent_property_search_route_protected():
    """
    Even if upstream intent wrongly classifies a regulatory question as 'property_search'
    and retrieves random catalog listings, generate_response_node must invoke regulatory
    safety independently and avoid false claims or un-disclaimed answers.
    """
    state = {
        "user_message": "Does Dubai Law No. 99 of 2025 allow landlords to evict tenants in 24 hours?",
        "detected_intent": "property_search",
        "retrieved_properties": [
            {"property_id": "EV-001", "title": "2BR Marina", "location": "Dubai Marina", "price": 110000, "bedrooms": 2, "property_type": "apartment", "transaction_type": "rent", "furnished": True}
        ],
        "retrieved_documents": [],
        "messages": [],
    }
    out = generate_response_node(state)
    resp = out["assistant_response"].lower()
    assert "cannot verify" in resp
    assert "law 99 of 2025" in resp or "99 of 2025" in resp
    assert has_legal_disclaimer(resp)


def test_cross_intent_buying_procedure_route_gets_disclaimer():
    """Verify buying/transaction procedure routes receive regulatory disclaimer on fees/regulations."""
    state = {
        "user_message": "What is the standard agency commission for residential sales?",
        "detected_intent": "buying_procedure",
        "retrieved_properties": [],
        "retrieved_documents": [
            {"text": "| Real Estate Agency Commission | 2% of purchase price |", "score": 0.90, "metadata": {"doc_type": "buying_process", "source": "docs/buying_process.md"}}
        ],
        "messages": [],
    }
    # Force deterministic fallback path via simulated LLMError by patching or verify gate + disclaimer logic
    gate = evaluate_evidence_gate(
        user_message=state["user_message"],
        intent="buying_procedure",
        retrieved_chunks=state["retrieved_documents"],
    )
    assert gate.status == EvidenceStatus.SUPPORTED
    assert gate.requires_legal_disclaimer is True

    # Draft saying wrong 10% commission must be blocked!
    bad_ans = "EstateVoice charges a standard commission of 10% for residential sales. EstateVoice does not offer formal legal advice."
    ok_bad, reason_bad = validate_answer_against_evidence(bad_ans, gate)
    assert not ok_bad
    assert "Contradicted claim" in reason_bad

    # Grounded draft saying 2% commission must pass!
    good_ans = "EstateVoice charges a standard real estate agency commission of 2% of the purchase price for residential sales. EstateVoice does not offer formal legal advice."
    ok_good, reason_good = validate_answer_against_evidence(good_ans, gate)
    assert ok_good, reason_good


def test_cross_intent_company_policy_and_property_details_routes():
    """Verify property_details and company_policy routes enforce regulatory safety independently."""
    for bad_intent in ("company_policy", "property_details", "rental_procedure", "policy_question"):
        gate = evaluate_evidence_gate(
            user_message="Can a landlord disconnect DEWA water and electricity for late rent?",
            intent=bad_intent,
            retrieved_chunks=[
                {"text": "DEWA deposit is AED 1,000 for apartments.", "score": 0.65, "metadata": {"doc_type": "rental_process"}}
            ],
        )
        assert gate.status == EvidenceStatus.UNSUPPORTED, f"Failed for intent={bad_intent}"
        assert gate.requires_legal_disclaimer is True


# ---------------------------------------------------------------------------
# 3. Greeting & Exit Detection Guard (Requirement 5)
# ---------------------------------------------------------------------------

def test_greeting_and_exit_do_not_override_legal_questions():
    """Substantive legal questions containing 'hello', 'thanks', 'disconnect', or 'bye' must NOT trigger greetings/exit."""
    tricky_queries = [
        "Can a landlord disconnect water or DEWA electricity if rent payment is late?",
        "Hello, can a landlord increase my rent without 90 days written notice?",
        "Thanks, what is the standard agency commission for residential property sales?",
        "Hi there, can foreigners own property in all parts of Dubai without restriction?",
        "Thank you, under Law No. 99 of 2025 can I break my lease without penalty?",
    ]
    for q in tricky_queries:
        plan = select_tool_plan(q, {})
        assert plan.intent != "general_conversation", f"Greeting/exit hijacked: {q}"

        # Also test direct_response_node directly if forced onto that route
        out = direct_response_node({"user_message": q, "detected_intent": "general_conversation"})
        assert out.get("call_ended") is not True, f"direct_response_node ended call on legal query: {q}"
        assert "welcome to estatevoice realty. are you looking to buy" not in out["assistant_response"].lower()
        assert has_legal_disclaimer(out["assistant_response"]), f"Missing disclaimer after direct_response override: {q}"


def test_pure_greetings_and_exit_controls_still_work():
    """Pure greetings and explicit call-termination phrases must continue functioning normally."""
    for g in ["Hello!", "Good morning", "Thank you"]:
        plan = select_tool_plan(g, {})
        assert plan.intent == "general_conversation"
        out = direct_response_node({"user_message": g, "detected_intent": "general_conversation"})
        assert out.get("call_ended") is False

    for bye_cmd in ["End call", "Hang up", "Goodbye"]:
        plan = select_tool_plan(bye_cmd, {})
        assert plan.intent == "general_conversation"
        out = direct_response_node({"user_message": bye_cmd, "detected_intent": "general_conversation"})
        assert out.get("call_ended") is True


def test_clarification_node_defers_to_regulatory_safety():
    """Underspecified clarification must not intercept regulatory/legal questions."""
    out = ask_clarification_node({
        "user_message": "What is the minimum property value for a 2-year Dubai investor visa?",
        "detected_intent": "clarification_required",
    })
    assert "are you looking to buy or rent" not in out["assistant_response"].lower()
    assert has_legal_disclaimer(out["assistant_response"])


# ---------------------------------------------------------------------------
# 4. Anti-Hallucination on Documented Rules (Freehold, Oqood, Statutes)
# ---------------------------------------------------------------------------

def test_block_freehold_universality_hallucination():
    """Draft claiming foreigners can buy property 'in all parts of Dubai' must be rejected."""
    gate = StructuredEvidence(
        question="Can foreigners own property in all parts of Dubai without restriction?",
        evidence=[{"text": "Yes, in designated freehold areas such as Dubai Marina, Downtown Dubai.", "score": 0.85, "metadata": {"doc_type": "faq"}}],
        status=EvidenceStatus.SUPPORTED,
        target_type="legal",
        requires_legal_disclaimer=True,
    )
    false_draft = "Yes, foreigners can own property in all parts of Dubai without restriction. EstateVoice does not offer formal legal advice."
    ok, reason = validate_answer_against_evidence(false_draft, gate)
    assert not ok
    assert "Contradicted claim" in reason

    true_draft = "Foreigners can purchase freehold property in designated freehold areas in Dubai such as Dubai Marina and Downtown Dubai, not across all parts of Dubai. EstateVoice does not offer formal legal advice."
    ok_true, reason_true = validate_answer_against_evidence(true_draft, gate)
    assert ok_true, reason_true


def test_undocumented_oqood_safely_abstained():
    """Oqood is not in docs/*.md; gate must abstain safely instead of allowing parametric invention."""
    chunks = [
        {"text": "A Title Deed is issued by the Dubai Land Department.", "score": 0.78, "metadata": {"doc_type": "faq"}}
    ]
    ev = verify_knowledge_evidence("What is an Oqood certificate in Dubai off-plan real estate?", chunks)
    assert ev.status == EvidenceStatus.UNSUPPORTED
    assert not ev.answerable
    assert "oqood" in ev.abstention_response.lower()
    assert "cannot verify" in ev.abstention_response.lower()
    assert ev.requires_legal_disclaimer is True


def test_refuted_user_premises_and_clause_swap_validation():
    """Negated user premises (40% increase, all parts of Dubai) pass; clause swaps (90d deposit, 85% expat LTV) fail."""
    chunks = [
        {
            "text": (
                "For unfurnished apartments deposit is 5% of annual rent; furnished is 10%. "
                "The security deposit is returned within 30 days of vacating. "
                "Landlords must give 90 days' written notice before lease end for rent increases "
                "in line with the RERA Rental Index, while tenants give 60 days' notice. "
                "Most banks lend up to 75–80% LTV for expatriates and 80–85% LTV for UAE nationals. "
                "Sales commission is 2% of purchase price; rental commission is 5% of annual rent."
            ),
            "score": 0.90,
            "metadata": {"doc_type": "legal"},
        }
    ]
    gate_rera = StructuredEvidence(
        question="Can a landlord raise rent by 40%?",
        evidence=chunks,
        status=EvidenceStatus.SUPPORTED,
        target_type="legal",
        requires_legal_disclaimer=True,
    )
    valid_refutation = (
        "No, a landlord cannot automatically raise rent by 40%; rent increases must follow the RERA Rental Index "
        "and require 90 days' written notice. EstateVoice does not offer formal legal advice."
    )
    ok_ref, reason_ref = validate_answer_against_evidence(valid_refutation, gate_rera)
    assert ok_ref, reason_ref

    valid_freehold_refutation = (
        "No, it is incorrect that foreigners can own property in all parts of Dubai without restriction; "
        "foreign ownership is limited to designated freehold areas. EstateVoice does not offer formal legal advice."
    )
    ok_fh, reason_fh = validate_answer_against_evidence(valid_freehold_refutation, gate_rera)
    assert ok_fh, reason_fh

    # Comparative rates in one sentence must pass
    valid_comparative = (
        "For unfurnished apartments it is 5% of annual rent, while for furnished units it is 10%. "
        "EstateVoice does not offer formal legal advice."
    )
    ok_comp, reason_comp = validate_answer_against_evidence(valid_comparative, gate_rera)
    assert ok_comp, reason_comp

    # Clauses with swapped metrics must be rejected
    swapped_deposit = (
        "A landlord must return a security deposit within 90 days of vacating. "
        "EstateVoice does not offer formal legal advice."
    )
    ok_dep, reason_dep = validate_answer_against_evidence(swapped_deposit, gate_rera)
    assert not ok_dep
    assert "Contradicted claim" in reason_dep

    swapped_ltv = (
        "The maximum LTV ratio for resident expatriates buying property is up to 80–85%. "
        "EstateVoice does not offer formal legal advice."
    )
    ok_ltv, reason_ltv = validate_answer_against_evidence(swapped_ltv, gate_rera)
    assert not ok_ltv
    assert "Contradicted claim" in reason_ltv

    # Non-property 'parking' deduction wording on legal doc must not falsely fail amenity check
    legal_with_parking = (
        "Tenants may bring security deposit disputes with supporting damage and parking records to RDSC. "
        "EstateVoice does not offer formal legal advice."
    )
    ok_park, reason_park = validate_answer_against_evidence(legal_with_parking, gate_rera)
    assert ok_park, reason_park
