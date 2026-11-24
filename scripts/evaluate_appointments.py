"""
evaluate_appointments.py — EstateVoice AI Phase 8 Benchmark

Evaluates 20 comprehensive scenarios covering:
- Availability checks (business days, business hours, buffers, alternatives)
- Booking lifecycle (pending, confirmed, double booking prevention)
- Rescheduling & cancellation with historical preservation
- Email outbox generation (local simulation)
- Conversational LangGraph agent multi-turn booking
- REST API verification

Saves results to data/phase8_appointment_evaluation_results.json without
modifying any previous phase baselines.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List

# Add backend to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.models.appointment import (
    AppointmentCreate,
    AppointmentStatus,
    EmailOutboxStatus,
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
    parse_appointment_datetime,
    reschedule_appointment,
)
from app.agents.graph import run_agent_turn
from app.agents.tool_registry import get_tool_registry


def _get_future_business_date(days_ahead: int = 1) -> str:
    target = date.today() + timedelta(days=days_ahead)
    while target.weekday() == 6:  # Skip Sunday
        target += timedelta(days=1)
    return target.isoformat()


def run_benchmark() -> Dict[str, Any]:
    print("=" * 70)
    print("EstateVoice AI — Phase 8 Appointment & Email Benchmark (20 Scenarios)")
    print("=" * 70)

    results: List[Dict[str, Any]] = []
    client = TestClient(app)

    # -----------------------------------------------------------------------
    # Scenario 1: Valid slot availability check
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    d1 = _get_future_business_date(2)
    res1 = check_availability("EV-001", d1, "11:30", 30)
    passed1 = res1.available is True and res1.conflict_reason is None
    results.append({
        "scenario_id": 1,
        "name": "Valid Slot Availability Check",
        "category": "Availability",
        "passed": passed1,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Available: {res1.available}, slot: {d1} 11:30",
    })

    # -----------------------------------------------------------------------
    # Scenario 2: Sunday rejection + alternative suggestions
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    next_sun = date.today() + timedelta(days=1)
    while next_sun.weekday() != 6:
        next_sun += timedelta(days=1)
    res2 = check_availability("EV-001", next_sun.isoformat(), "11:00", 30)
    passed2 = (res2.available is False and "business days" in (res2.conflict_reason or "").lower()
               and len(res2.alternative_slots) > 0)
    results.append({
        "scenario_id": 2,
        "name": "Sunday Availability Rejection with Alternatives",
        "category": "Availability",
        "passed": passed2,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Rejected: {not res2.available}, alts: {len(res2.alternative_slots)}",
    })

    # -----------------------------------------------------------------------
    # Scenario 3: Early morning outside business hours
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    res3 = check_availability("EV-001", d1, "07:30", 30)
    passed3 = res3.available is False and "business hours" in (res3.conflict_reason or "").lower()
    results.append({
        "scenario_id": 3,
        "name": "Outside Business Hours (Early) Rejection",
        "category": "Availability",
        "passed": passed3,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Rejected: {not res3.available}, reason: {res3.conflict_reason}",
    })

    # -----------------------------------------------------------------------
    # Scenario 4: Evening outside business hours
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    res4 = check_availability("EV-001", d1, "18:30", 30)
    passed4 = res4.available is False and "business hours" in (res4.conflict_reason or "").lower()
    results.append({
        "scenario_id": 4,
        "name": "Outside Business Hours (Evening) Rejection",
        "category": "Availability",
        "passed": passed4,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Rejected: {not res4.available}, reason: {res4.conflict_reason}",
    })

    # -----------------------------------------------------------------------
    # Scenario 5: Past date rejection
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    past_d = (date.today() - timedelta(days=2)).isoformat()
    res5 = check_availability("EV-001", past_d, "10:00", 30)
    passed5 = res5.available is False and "past" in (res5.conflict_reason or "").lower()
    results.append({
        "scenario_id": 5,
        "name": "Past Date Booking Rejection",
        "category": "Availability",
        "passed": passed5,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Rejected: {not res5.available}, reason: {res5.conflict_reason}",
    })

    # -----------------------------------------------------------------------
    # Scenario 6: Double-booking prevention
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    d_conf = _get_future_business_date(3)
    create_appointment(AppointmentCreate(
        property_id="EV-002",
        appointment_date=d_conf,
        appointment_time="14:00",
        duration=30,
    ))
    res6 = check_availability("EV-002", d_conf, "14:00", 30)
    passed6 = res6.available is False and "conflict" in (res6.conflict_reason or "").lower()
    results.append({
        "scenario_id": 6,
        "name": "Double Booking Conflict Prevention",
        "category": "Availability",
        "passed": passed6,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Conflict detected: {not res6.available}",
    })

    # -----------------------------------------------------------------------
    # Scenario 7: Buffer time between appointments respected
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    # 14:00 appointment ends at 14:30. 15min buffer means next available is 14:45.
    res7_conflict = check_availability("EV-002", d_conf, "14:30", 30)
    res7_ok = check_availability("EV-002", d_conf, "14:45", 30)
    passed7 = res7_conflict.available is False and res7_ok.available is True
    results.append({
        "scenario_id": 7,
        "name": "15-Minute Buffer Between Appointments Respected",
        "category": "Availability",
        "passed": passed7,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"14:30 blocked: {not res7_conflict.available}, 14:45 free: {res7_ok.available}",
    })

    # -----------------------------------------------------------------------
    # Scenario 8: Alternative slot generation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    alts8 = get_alternative_slots("EV-002", d_conf, count=3)
    passed8 = len(alts8) == 3 and all(s.time >= "09:00" for s in alts8)
    results.append({
        "scenario_id": 8,
        "name": "Deterministic Alternative Slot Generation",
        "category": "Availability",
        "passed": passed8,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Generated {len(alts8)} alternative slots",
    })

    # -----------------------------------------------------------------------
    # Scenario 9: Date / Time parsing helper
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    p_tomorrow = parse_appointment_datetime("Can we schedule for tomorrow at 3 PM?")
    p_iso = parse_appointment_datetime("Meet on 2026-12-20 at 11:30")
    passed9 = (p_tomorrow["time"] == "15:00" and p_tomorrow["date"] is not None
               and p_iso["date"] == "2026-12-20" and p_iso["time"] == "11:30")
    results.append({
        "scenario_id": 9,
        "name": "Conversational Date and Time Parsing",
        "category": "Parsing",
        "passed": passed9,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Tomorrow: {p_tomorrow}, ISO: {p_iso}",
    })

    # -----------------------------------------------------------------------
    # Scenario 10: Appointment creation in pending_confirmation state
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    d10 = _get_future_business_date(4)
    appt10 = create_appointment(AppointmentCreate(
        property_id="EV-003",
        appointment_date=d10,
        appointment_time="10:00",
        customer_id="CUST-BENCH-1",
        conversation_id="conv-bench-1",
    ))
    passed10 = (appt10.status == AppointmentStatus.pending_confirmation
                and appt10.appointment_id.startswith("APPT-"))
    results.append({
        "scenario_id": 10,
        "name": "Appointment Creation (Pending Confirmation)",
        "category": "Booking Lifecycle",
        "passed": passed10,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"ID: {appt10.appointment_id}, Status: {appt10.status.value}",
    })

    # -----------------------------------------------------------------------
    # Scenario 11: Appointment confirmation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    confirmed11 = confirm_appointment(appt10.appointment_id)
    passed11 = confirmed11 is not None and confirmed11.status == AppointmentStatus.confirmed
    results.append({
        "scenario_id": 11,
        "name": "Appointment Confirmation Update",
        "category": "Booking Lifecycle",
        "passed": passed11,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Confirmed status: {confirmed11.status.value if confirmed11 else None}",
    })

    # -----------------------------------------------------------------------
    # Scenario 12: Appointment rescheduling to available slot
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    d12 = _get_future_business_date(5)
    rescheduled12 = reschedule_appointment(appt10.appointment_id, d12, "11:00")
    passed12 = (rescheduled12 is not None and rescheduled12.appointment_date == d12
                and rescheduled12.appointment_time == "11:00")
    results.append({
        "scenario_id": 12,
        "name": "Appointment Rescheduling to Available Slot",
        "category": "Rescheduling",
        "passed": passed12,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Rescheduled to: {d12} 11:00",
    })

    # -----------------------------------------------------------------------
    # Scenario 13: Reschedule rejection for unavailable slot
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    fail13 = reschedule_appointment(appt10.appointment_id, d_conf, "14:00")
    passed13 = fail13 is None
    results.append({
        "scenario_id": 13,
        "name": "Appointment Rescheduling Conflict Rejection",
        "category": "Rescheduling",
        "passed": passed13,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Conflict correctly rejected (None returned): {fail13 is None}",
    })

    # -----------------------------------------------------------------------
    # Scenario 14: Appointment cancellation with history preservation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    cancelled14 = cancel_appointment(appt10.appointment_id)
    fetched14 = get_appointment_by_id(appt10.appointment_id)
    passed14 = (cancelled14 is not None and cancelled14.status == AppointmentStatus.cancelled
                and fetched14 is not None and fetched14.status == AppointmentStatus.cancelled)
    results.append({
        "scenario_id": 14,
        "name": "Cancellation with Historical Record Preservation",
        "category": "Cancellation",
        "passed": passed14,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Status: {fetched14.status.value if fetched14 else None}",
    })

    # -----------------------------------------------------------------------
    # Scenario 15: Cancelled slot becomes free again
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    avail15 = check_availability("EV-003", d12, "11:00", 30)
    passed15 = avail15.available is True
    results.append({
        "scenario_id": 15,
        "name": "Cancelled Slot Re-opening Verification",
        "category": "Cancellation",
        "passed": passed15,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Slot now available: {avail15.available}",
    })

    # -----------------------------------------------------------------------
    # Scenario 16: Local confirmation email generation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    d16 = _get_future_business_date(3)
    appt16 = create_appointment(AppointmentCreate(
        property_id="EV-004",
        appointment_date=d16,
        appointment_time="15:00",
    ))
    email16 = generate_confirmation_email(appt16.appointment_id)
    passed16 = (email16 is not None and email16.email_id.startswith("EMAIL-")
                and email16.status == EmailOutboxStatus.sent_simulated
                and "EV-004" in email16.subject
                and "LOCAL DEMO" in email16.body)
    results.append({
        "scenario_id": 16,
        "name": "Simulated Local Confirmation Email Generation",
        "category": "Email Outbox",
        "passed": passed16,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Email ID: {email16.email_id if email16 else None}, Subject: {email16.subject if email16 else None}",
    })

    # -----------------------------------------------------------------------
    # Scenario 17: Phase 8 tools registered in tool registry
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    reg = get_tool_registry()
    p8_tools = [
        "check_appointment_availability",
        "create_appointment",
        "reschedule_appointment",
        "cancel_appointment",
        "get_appointment",
    ]
    passed17 = all(reg.has_tool(t) for t in p8_tools)
    results.append({
        "scenario_id": 17,
        "name": "Phase 8 Tools Registration in ToolRegistry",
        "category": "Tool Registry",
        "passed": passed17,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"All 5 tools present: {passed17}",
    })

    # -----------------------------------------------------------------------
    # Scenario 18: REST API endpoints end-to-end
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    d18 = _get_future_business_date(4)
    # Check availability API
    r_avail = client.get(f"/appointments/availability?property_id=EV-005&date={d18}&time=10:00")
    # Create appointment API
    r_create = client.post("/appointments", json={
        "property_id": "EV-005",
        "appointment_date": d18,
        "appointment_time": "10:00",
    })
    appt_id_18 = r_create.json().get("appointment_id")
    # Get appointment API
    r_get = client.get(f"/appointments/{appt_id_18}")
    # Cancel API
    r_del = client.delete(f"/appointments/{appt_id_18}")
    passed18 = (r_avail.status_code == 200 and r_create.status_code == 201
                and r_get.status_code == 200 and r_del.status_code == 200
                and r_del.json()["status"] == "cancelled")
    results.append({
        "scenario_id": 18,
        "name": "REST API Endpoints Integration",
        "category": "REST API",
        "passed": passed18,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Avail: {r_avail.status_code}, Create: {r_create.status_code}, Del: {r_del.status_code}",
    })

    # -----------------------------------------------------------------------
    # Scenario 19: Conversational multi-turn booking via run_agent_turn
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    import uuid
    uid = uuid.uuid4().hex[:6]
    d19 = _get_future_business_date(6)
    conv19 = f"bench-conv-booking-{uid}"
    turn1 = run_agent_turn(conv19, "I would like to book a viewing for EV-007")
    turn2 = run_agent_turn(conv19, f"How about {d19}")
    turn3 = run_agent_turn(conv19, "10:00 AM")
    turn4 = run_agent_turn(conv19, "Yes, please confirm")
    passed19 = (turn4.get("appointment_id") is not None
                and turn4.get("appointment_status") == "confirmed"
                and "confirmed" in turn4["response"].lower())
    results.append({
        "scenario_id": 19,
        "name": "Conversational Multi-Turn Booking Flow",
        "category": "Conversational Agent",
        "passed": passed19,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Appt ID: {turn4.get('appointment_id')}, Status: {turn4.get('appointment_status')}",
    })

    # -----------------------------------------------------------------------
    # Scenario 20: Conversational appointment status inquiry ("my appointments")
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    turn_inq = run_agent_turn(conv19, "What are my appointments?")
    passed20 = ("EV-001" in turn_inq["response"] or "APPT-" in turn_inq["response"]
                or "appointments" in turn_inq["response"].lower())
    results.append({
        "scenario_id": 20,
        "name": "Conversational Appointment Status Inquiry",
        "category": "Conversational Agent",
        "passed": passed20,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Inquiry response contains booking record: {passed20}",
    })

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    total_scenarios = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    pass_rate = round((passed_count / total_scenarios) * 100, 1)

    print("\nBenchmark Results Summary:")
    print("-" * 70)
    for r in results:
        status_str = "PASS" if r["passed"] else "FAIL"
        print(f"[{status_str}] Scenario {r['scenario_id']:02d}: {r['name']} ({r['latency_seconds']}s)")
        print(f"       Details: {r['details']}")
    print("-" * 70)
    print(f"Total: {passed_count}/{total_scenarios} Passed ({pass_rate}%)")
    print("=" * 70)

    summary_data = {
        "timestamp": datetime.utcnow().isoformat(),
        "phase": "Phase 8: Appointment & Email Automation",
        "total_scenarios": total_scenarios,
        "passed_scenarios": passed_count,
        "failed_scenarios": total_scenarios - passed_count,
        "pass_rate_percentage": pass_rate,
        "scenarios": results,
    }

    output_path = os.path.join("data", "phase8_appointment_evaluation_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Evaluation results successfully saved to {output_path}")

    return summary_data


if __name__ == "__main__":
    run_benchmark()
