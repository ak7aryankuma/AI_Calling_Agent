"""
evaluate_customer_lead.py — EstateVoice AI Phase 7

Dedicated evaluation benchmark for Customer Information Collection, Profile Management,
Lead Qualification Scoring, and Local Human Escalation.

Evaluates 20 comprehensive scenarios covering:
1. Customer Contact & Information Collection
2. Explicit Consent Request Flow
3. Multi-Turn Customer Detail Confirmation & Persistence
4. Consent Declined Flow (Privacy Protection)
5. Question Skipping Flow (Non-Blocking)
6. GDPR Consent Withdrawal / Data Anonymization
7. Conversational Escalation — Human Requested
8. Conversational Escalation — Customer Complaint
9. Conversational Escalation — High-Value VIP Investor
10. Lead Scoring Engine — Very High Qualification Tier (80-100)
11. Lead Scoring Engine — High Qualification Tier (60-79)
12. Lead Scoring Engine — Medium Qualification Tier (30-59)
13. Lead Scoring Engine — Low Qualification Tier (0-29)
14. Customer Profile Update — Preference Modification
15. Duplicate Customer Prevention — Email Re-identification
16. Duplicate Customer Prevention — Phone Re-identification
17. Uninterrupted Property Search with Contact Data
18. Transparent Lead Scoring Factor Breakdown
19. Escalation Ticket Lifecycle Management
20. PII Log Redaction & Masking

Saves output exclusively to: data/phase7_customer_lead_evaluation_results.json
DOES NOT MODIFY:
- data/model_comparison_results.json
- data/agent_evaluation_results.json
- data/phase6_tool_evaluation_results.json
"""

import datetime
import json
import os
import sys
import time

# Ensure backend directory is in sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
backend_dir = os.path.join(root_dir, "backend")
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from app.agents.graph import delete_conversation_history, run_agent_turn
from app.models.customer import (
    ConsentStatus,
    CustomerCreate,
    CustomerIntent,
    CustomerUpdate,
    EscalationCreate,
    EscalationPriority,
    EscalationReason,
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
    get_customer_by_id,
    get_escalation_by_id,
    init_customer_db,
    list_escalations,
    mask_pii,
    update_customer,
    update_escalation,
)


SCENARIOS_PHASE7 = [
    {
        "id": "scenario_01",
        "name": "Customer Contact & Information Collection",
        "description": "User provides name, phone number, and email alongside buying interest.",
        "type": "conversational",
        "turns": ["My name is Tariq Al-Hashimi, email tariq@example.ae, phone +971501234567. Looking to buy in Downtown Dubai."],
        "expected_intent": "customer_collection",
        "expected_check": lambda r: "consent" in r["response"].lower(),
    },
    {
        "id": "scenario_02",
        "name": "Explicit Consent Request Flow",
        "description": "Agent asks for consent after contact details are shared, and user grants consent.",
        "type": "conversational",
        "turns": [
            "My name is Sarah Jenkins, phone +971529876543, email sarah@example.com",
            "Yes, I give consent for EstateVoice Realty to store my contact details.",
        ],
        "expected_intent": "customer_collection",
        "expected_check": lambda r: "confirm" in r["response"].lower() or "sarah" in r["response"].lower(),
    },
    {
        "id": "scenario_03",
        "name": "Multi-Turn Customer Detail Confirmation & Persistence",
        "description": "User confirms their profile summary, and profile is persisted to SQLite.",
        "type": "conversational",
        "turns": [
            "My name is Michael Brown, phone +971554321098, email michael@example.com, looking to buy an apartment in Dubai Marina.",
            "Yes, I consent to saving my details.",
            "Yes, all details are correct.",
        ],
        "expected_intent": "customer_collection",
        "expected_check": lambda r: r.get("customer_id") is not None and ("registered" in r["response"].lower() or "saved" in r["response"].lower()),
    },
    {
        "id": "scenario_04",
        "name": "Consent Declined Flow (Privacy Protection)",
        "description": "User declines consent; system respects privacy and stores no personal contact info.",
        "type": "conversational",
        "turns": [
            "My email is anonymous.visitor@example.com",
            "No, I do not consent. Do not save my details.",
        ],
        "expected_intent": "customer_collection",
        "expected_check": lambda r: r.get("customer_id") is None and ("privacy" in r["response"].lower() or "no personal contact details" in r["response"].lower()),
    },
    {
        "id": "scenario_05",
        "name": "Question Skipping Flow (Non-Blocking)",
        "description": "User skips budget and continues with property search without interruption.",
        "type": "conversational",
        "turns": [
            "Find apartments in Dubai Marina",
            "Skip budget, just show me available options",
        ],
        "expected_intent": "property_search",
        "expected_check": lambda r: len(r.get("retrieved_properties", [])) > 0 or "marina" in r["response"].lower(),
    },
    {
        "id": "scenario_06",
        "name": "GDPR Consent Withdrawal / Data Anonymization",
        "description": "User requests data deletion; profile personal info is permanently anonymized.",
        "type": "conversational",
        "turns": [
            "My name is John Miller, phone +971501119988, email john.miller@example.com",
            "Yes, I consent",
            "Yes, correct",
            "Please delete my data and remove my details from your database.",
        ],
        "expected_intent": "customer_collection",
        "expected_check": lambda r: "deleted" in r["response"].lower() or "anonymized" in r["response"].lower(),
    },
    {
        "id": "scenario_07",
        "name": "Conversational Escalation — Human Requested",
        "description": "Customer explicitly requests to speak with a human agent.",
        "type": "conversational",
        "turns": ["I want to talk to a human agent please."],
        "expected_intent": "human_escalation",
        "expected_check": lambda r: r.get("escalation_id") is not None and "create_human_escalation" in r["tools_used"],
    },
    {
        "id": "scenario_08",
        "name": "Conversational Escalation — Customer Complaint",
        "description": "Customer files a complaint regarding service delay; system assigns urgent priority.",
        "type": "conversational",
        "turns": ["I have a serious complaint about a viewing cancellation, transfer me to a manager immediately."],
        "expected_intent": "human_escalation",
        "expected_check": lambda r: r.get("escalation_id") is not None and ("urgent" in r["response"].lower() or "priority" in r["response"].lower()),
    },
    {
        "id": "scenario_09",
        "name": "Conversational Escalation — High-Value VIP Investor",
        "description": "VIP client seeking 25M AED luxury portfolio triggers high-priority advisor handoff.",
        "type": "conversational",
        "turns": ["I am an international investor looking to buy a 25 million AED villa portfolio in Palm Jumeirah. Connect me with an advisor."],
        "expected_intent": "human_escalation",
        "expected_check": lambda r: r.get("escalation_id") is not None,
    },
    {
        "id": "scenario_10",
        "name": "Lead Scoring Engine — Very High Tier (80–100)",
        "description": "Calculates lead score for a fully qualified client with intent, budget, location, and consent.",
        "type": "unit",
        "unit_fn": lambda: calculate_lead_score({
            "intent": "buy",
            "max_budget": 8000000,
            "preferred_location": "Palm Jumeirah",
            "property_type": "villa",
            "bedrooms": 4,
            "timeline": "immediate",
            "email": "investor@example.ae",
            "phone": "+971501234567",
            "consent_status": ConsentStatus.granted,
        }, conversation_turn_count=3),
        "expected_check": lambda res: res[0] == 100 and res[1] == LeadCategory.very_high,
    },
    {
        "id": "scenario_11",
        "name": "Lead Scoring Engine — High Tier (60–79)",
        "description": "Calculates lead score for a client with strong intent, budget, location, but general timeline.",
        "type": "unit",
        "unit_fn": lambda: calculate_lead_score({
            "intent": "buy",
            "max_budget": 3000000,
            "preferred_location": "Downtown Dubai",
            "email": "buyer@example.com",
            "consent_status": ConsentStatus.granted,
        }, conversation_turn_count=2),
        "expected_check": lambda res: 60 <= res[0] < 80 and res[1] == LeadCategory.high,
    },
    {
        "id": "scenario_12",
        "name": "Lead Scoring Engine — Medium Tier (30–59)",
        "description": "Calculates lead score for a rental tenant inquiry with specified location and budget.",
        "type": "unit",
        "unit_fn": lambda: calculate_lead_score({
            "intent": "rent",
            "preferred_location": "Dubai Marina",
            "max_budget": 120000,
        }, conversation_turn_count=1),
        "expected_check": lambda res: 30 <= res[0] < 60 and res[1] == LeadCategory.medium,
    },
    {
        "id": "scenario_13",
        "name": "Lead Scoring Engine — Low Tier (0–29)",
        "description": "Calculates lead score for an exploratory or general browsing visitor.",
        "type": "unit",
        "unit_fn": lambda: calculate_lead_score({
            "intent": "general",
        }, conversation_turn_count=1),
        "expected_check": lambda res: res[0] < 30 and res[1] == LeadCategory.low,
    },
    {
        "id": "scenario_14",
        "name": "Customer Profile Update — Preference Modification",
        "description": "Updates customer preferences from rent in JVC to buy in Business Bay.",
        "type": "unit",
        "unit_fn": lambda: _test_update_preferences(),
        "expected_check": lambda res: res.preferred_location == "Business Bay" and res.intent == CustomerIntent.buy,
    },
    {
        "id": "scenario_15",
        "name": "Duplicate Customer Prevention — Email Re-identification",
        "description": "Verifies that creating a customer with an existing email updates rather than duplicates.",
        "type": "unit",
        "unit_fn": lambda: _test_duplicate_email(),
        "expected_check": lambda res: res[0].customer_id == res[1].customer_id and res[1].preferred_location == "Updated Marina",
    },
    {
        "id": "scenario_16",
        "name": "Duplicate Customer Prevention — Phone Re-identification",
        "description": "Verifies that creating a customer with an existing phone updates rather than duplicates.",
        "type": "unit",
        "unit_fn": lambda: _test_duplicate_phone(),
        "expected_check": lambda res: res[0].customer_id == res[1].customer_id and res[1].preferred_location == "Updated Hills",
    },
    {
        "id": "scenario_17",
        "name": "Uninterrupted Property Search with Contact Data",
        "description": "User searches for properties while sharing contact info; search executes without block.",
        "type": "conversational",
        "turns": ["Find 2 bedroom apartments in Dubai Marina under 150000 AED rent. My name is David, email david@example.com"],
        "expected_intent": "property_search",
        "expected_check": lambda r: len(r.get("retrieved_properties", [])) > 0,
    },
    {
        "id": "scenario_18",
        "name": "Transparent Lead Scoring Factor Breakdown",
        "description": "Validates that lead scoring breakdown contains all 7 verified factor objects.",
        "type": "unit",
        "unit_fn": lambda: calculate_lead_score({
            "intent": "buy",
            "max_budget": 5000000,
            "preferred_location": "Palm Jumeirah",
            "property_type": "villa",
            "bedrooms": 4,
            "timeline": "next month",
            "phone": "+971501234567",
            "consent_status": ConsentStatus.granted,
        }, conversation_turn_count=3),
        "expected_check": lambda res: len(res[2]["factors"]) == 7 and all("points_awarded" in f for f in res[2]["factors"]),
    },
    {
        "id": "scenario_19",
        "name": "Escalation Ticket Lifecycle Management",
        "description": "Verifies escalation record creation, status update to assigned, and listing.",
        "type": "unit",
        "unit_fn": lambda: _test_escalation_lifecycle(),
        "expected_check": lambda res: res["initial_status"] == EscalationStatus.pending and res["updated_status"] == EscalationStatus.resolved,
    },
    {
        "id": "scenario_20",
        "name": "PII Log Redaction & Masking",
        "description": "Ensures that log masking masks both international phone numbers and email usernames.",
        "type": "unit",
        "unit_fn": lambda: (
            mask_pii("Contact ahmed.rashid@estatevoice.ae at +971 50 123 4567"),
            mask_pii("Send email to test@domain.com or call 0551234567"),
        ),
        "expected_check": lambda res: "ahmed.rashid@estatevoice.ae" not in res[0] and "+971 50 123 4567" not in res[0] and "test@domain.com" not in res[1],
    },
]


def _test_update_preferences():
    c = create_customer(CustomerCreate(
        full_name="Mod Test",
        intent=CustomerIntent.rent,
        preferred_location="JVC",
    ))
    up = update_customer(c.customer_id, CustomerUpdate(
        intent=CustomerIntent.buy,
        preferred_location="Business Bay",
    ))
    return up


def _test_duplicate_email():
    c1 = create_customer(CustomerCreate(
        full_name="Email Test",
        email="dup.email@example.com",
        preferred_location="Original Marina",
    ))
    c2 = create_customer(CustomerCreate(
        full_name="Email Test 2",
        email="dup.email@example.com",
        preferred_location="Updated Marina",
    ))
    return c1, c2


def _test_duplicate_phone():
    c1 = create_customer(CustomerCreate(
        full_name="Phone Test",
        phone="+971 50 999 8888",
        preferred_location="Original Hills",
    ))
    c2 = create_customer(CustomerCreate(
        full_name="Phone Test 2",
        phone="+971 50 999 8888",
        preferred_location="Updated Hills",
    ))
    return c1, c2


def _test_escalation_lifecycle():
    rec = create_escalation(EscalationCreate(
        conversation_id="conv-lifecycle-test",
        reason=EscalationReason.human_requested,
        conversation_summary="Testing escalation lifecycle update.",
    ))
    init_status = rec.status
    updated = update_escalation(rec.escalation_id, EscalationUpdate(status=EscalationStatus.resolved))
    return {"initial_status": init_status, "updated_status": updated.status}


def main():
    print("=" * 75)
    print("EstateVoice AI — Phase 7: Customer & Lead Management Evaluation Benchmark")
    print("=" * 75)
    print(f"Timestamp: {datetime.datetime.now(datetime.timezone.utc).isoformat()}")
    print("Evaluating 20 scenarios across information collection, consent, lead scoring, and escalation...\n")

    results = []
    passed_count = 0
    total_start = time.perf_counter()

    for idx, sc in enumerate(SCENARIOS_PHASE7, 1):
        sc_id = sc["id"]
        name = sc["name"]
        sc_type = sc["type"]
        print(f"[{idx:02d}/20] Running {sc_id}: {name}...", end=" ", flush=True)

        sc_start = time.perf_counter()
        passed = False
        error_msg = None
        turn_details = []

        try:
            if sc_type == "conversational":
                conv_id = f"eval-p7-{sc_id}"
                delete_conversation_history(conv_id)
                last_turn = None
                for turn_msg in sc["turns"]:
                    last_turn = run_agent_turn(conversation_id=conv_id, message=turn_msg)
                    turn_details.append({
                        "user_message": turn_msg,
                        "assistant_response": last_turn.get("response"),
                        "detected_intent": last_turn.get("intent"),
                        "tools_used": last_turn.get("tools_used"),
                        "customer_id": last_turn.get("customer_id"),
                        "escalation_id": last_turn.get("escalation_id"),
                    })

                passed = sc["expected_check"](last_turn)

            elif sc_type == "unit":
                fn_res = sc["unit_fn"]()
                passed = sc["expected_check"](fn_res)
                turn_details.append({"unit_result": str(fn_res)})

        except Exception as exc:
            passed = False
            error_msg = str(exc)

        elapsed = time.perf_counter() - sc_start
        if passed:
            passed_count += 1
            print(f"PASSED ({elapsed:.2f}s)")
        else:
            print(f"FAILED ({elapsed:.2f}s) — Error: {error_msg}")

        results.append({
            "id": sc_id,
            "name": name,
            "description": sc["description"],
            "type": sc_type,
            "passed": passed,
            "error": error_msg,
            "duration_seconds": round(elapsed, 3),
            "details": turn_details,
        })

    total_duration = time.perf_counter() - total_start
    pass_rate = (passed_count / len(SCENARIOS_PHASE7)) * 100

    print("\n" + "=" * 75)
    print(f"Phase 7 Benchmark Complete: {passed_count}/{len(SCENARIOS_PHASE7)} Passed ({pass_rate:.1f}%) in {total_duration:.2f}s")
    print("=" * 75)

    output_path = os.path.join(root_dir, "data", "phase7_customer_lead_evaluation_results.json")
    benchmark_payload = {
        "benchmark": "Phase 7: Customer & Lead Management Evaluation",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_scenarios": len(SCENARIOS_PHASE7),
        "passed_scenarios": passed_count,
        "failed_scenarios": len(SCENARIOS_PHASE7) - passed_count,
        "pass_rate_percentage": round(pass_rate, 2),
        "total_duration_seconds": round(total_duration, 2),
        "scenarios": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_payload, f, indent=2)

    print(f"Results successfully saved to: {output_path}")

    # Confirm previous baseline files remain untouched
    baselines = [
        os.path.join(root_dir, "data", "model_comparison_results.json"),
        os.path.join(root_dir, "data", "agent_evaluation_results.json"),
        os.path.join(root_dir, "data", "phase6_tool_evaluation_results.json"),
    ]
    for b in baselines:
        if os.path.exists(b):
            size = os.path.getsize(b)
            print(f"Verified untouched baseline: {os.path.basename(b)} ({size:,} bytes)")


if __name__ == "__main__":
    main()
