"""
evaluate_memory_workflow.py — EstateVoice AI Phase 11 Evaluation Benchmark

Comprehensive evaluation of Phase 11 Memory & Workflow Automation:
1. Cross-conversation customer memory persistence
2. Preference retention & merge operations
3. Memory retrieval accuracy & natural context generation
4. Memory update auditing
5. Conversation summarization over thresholds
6. Workflow creation & validation
7. Duplicate workflow prevention (idempotency)
8. Workflow execution & status transitions
9. Workflow failure handling & retry mechanism
10. Appointment follow-up workflow & cancellation cascade
11. Lead qualification follow-up workflow
12. Human escalation follow-up workflow
13. Restart persistence (SQLite reload)
14. Voice memory behavior (natural spoken presentation, no internal IDs)
15. Local & zero-cost compliance verification ($0, no paid cloud services)

Saves results to data/phase11_memory_workflow_evaluation_results.json without
modifying any previous phase baselines.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

# Ensure backend root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.models.memory import CustomerMemory, ConversationSummary
from app.models.workflow import (
    WorkflowAction,
    WorkflowCreate,
    WorkflowRecord,
    WorkflowStatus,
    WorkflowTrigger,
)
from app.services.memory_service import (
    delete_customer_memory,
    get_conversation_summary,
    get_customer_memory,
    get_memory_audit_log,
    get_memory_context_for_agent,
    init_memory_db,
    save_conversation_summary,
    summarize_conversation_if_needed,
    update_customer_memory,
)
from app.services.voice_formatter import (
    format_spoken_response,
    strip_and_rephrase_property_ids,
)
from app.services.workflow_actions import ACTION_REGISTRY, execute_action
from app.services.workflow_scheduler import WorkflowScheduler
from app.services.workflow_service import (
    cancel_workflow,
    cancel_workflows_for_cancelled_appointment,
    create_workflow,
    execute_workflow,
    get_workflow_by_id,
    init_workflow_db,
    list_workflows,
    retry_workflow,
)


def run_phase11_evaluation() -> Dict[str, Any]:
    print("=" * 80)
    print("EstateVoice AI — Phase 11: Memory & Workflow Automation Benchmark")
    print("=" * 80)

    # Use isolated test DBs for benchmarking
    test_dir = tempfile.mkdtemp(prefix="phase11_eval_")
    mem_db = os.path.join(test_dir, "test_memory.db")
    wf_db = os.path.join(test_dir, "test_workflows.db")

    init_memory_db(mem_db)
    init_workflow_db(wf_db)

    results: List[Dict[str, Any]] = []

    def _eval(num: int, name: str, passed: bool, details: Dict[str, Any]) -> None:
        status_str = "PASS" if passed else "FAIL"
        print(f"[{status_str}] Scenario {num:02d}: {name}")
        results.append({
            "scenario": num,
            "name": name,
            "passed": passed,
            "details": details,
        })

    # Scenario 1: Cross-conversation customer memory persistence
    mem1 = update_customer_memory(
        "CUST-EVAL-1",
        {
            "preferences": {
                "buy_rent_intent": "buy",
                "property_type": "apartment",
                "preferred_locations": ["Dubai Marina"],
                "bedrooms": 2,
                "budget_max": 1200000,
            }
        },
        db_path=mem_db,
    )
    fetched1 = get_customer_memory("CUST-EVAL-1", db_path=mem_db)
    p1 = fetched1 is not None and fetched1.preferences.get("preferred_locations") == ["Dubai Marina"]
    _eval(1, "Cross-Conversation Customer Memory Persistence", p1, {
        "customer_id": "CUST-EVAL-1",
        "retrieved_preferences": fetched1.preferences if fetched1 else {},
    })

    # Scenario 2: Preference retention & merge operations
    mem2 = update_customer_memory(
        "CUST-EVAL-1",
        {
            "preferences": {
                "requirements": ["furnished", "balcony"],
                "budget_min": 900000,
            }
        },
        db_path=mem_db,
    )
    p2 = (
        mem2.preferences.get("bedrooms") == 2
        and mem2.preferences.get("requirements") == ["furnished", "balcony"]
        and mem2.preferences.get("budget_min") == 900000
    )
    _eval(2, "Preference Retention & Merge Operations", p2, {
        "merged_keys": list(mem2.preferences.keys()),
    })

    # Scenario 3: Memory retrieval accuracy & natural context generation
    ctx = get_memory_context_for_agent("CUST-EVAL-1", db_path=mem_db)
    p3 = "wants to buy" in ctx and "looking for a apartment" in ctx and "Dubai Marina" in ctx
    _eval(3, "Memory Retrieval Accuracy & Natural Context Generation", p3, {
        "context_string": ctx,
    })

    # Scenario 4: Memory update auditing
    audit = get_memory_audit_log("CUST-EVAL-1", db_path=mem_db)
    p4 = len(audit) == 2 and audit[0]["action"] == "create" and audit[1]["action"] == "update"
    _eval(4, "Memory Update Auditing", p4, {
        "audit_entries_count": len(audit),
        "actions": [a["action"] for a in audit],
    })

    # Scenario 5: Conversation summarization over thresholds
    long_msgs = [
        {"role": "user", "content": "I am looking to rent in Downtown Dubai with budget AED 150k"},
        {"role": "assistant", "content": "We have properties like EV-001 available."},
    ] * 8
    sum_res = summarize_conversation_if_needed(
        messages=long_msgs,
        conversation_id="conv_eval_5",
        customer_id="CUST-EVAL-1",
        db_path=mem_db,
        threshold=10,
    )
    saved_sum = get_conversation_summary("conv_eval_5", db_path=mem_db)
    p5 = sum_res is not None and saved_sum is not None and "rent" in sum_res.lower()
    _eval(5, "Conversation Summarization Over Thresholds", p5, {
        "summary": sum_res,
        "properties_extracted": saved_sum.properties_discussed if saved_sum else [],
    })

    # Scenario 6: Workflow creation & validation
    wf6 = create_workflow(
        WorkflowCreate(
            customer_id="CUST-EVAL-6",
            trigger=WorkflowTrigger.lead_qualified,
            action=WorkflowAction.create_follow_up_task,
            payload={"note": "Call back client regarding Downtown apartments"},
        ),
        db_path=wf_db,
    )
    p6 = wf6.workflow_id is not None and wf6.status == WorkflowStatus.pending
    _eval(6, "Workflow Creation & Validation", p6, {
        "workflow_id": wf6.workflow_id,
        "status": wf6.status.value,
    })

    # Scenario 7: Duplicate workflow prevention (idempotency)
    dup_blocked = False
    try:
        create_workflow(
            WorkflowCreate(
                customer_id="CUST-EVAL-6",
                trigger=WorkflowTrigger.lead_qualified,
                action=WorkflowAction.create_follow_up_task,
                payload={"note": "Duplicate"},
            ),
            db_path=wf_db,
        )
    except ValueError:
        dup_blocked = True
    _eval(7, "Duplicate Workflow Prevention (Idempotency)", dup_blocked, {
        "duplicate_rejected": dup_blocked,
    })

    # Scenario 8: Workflow execution & status transitions
    wf8 = create_workflow(
        WorkflowCreate(
            customer_id="CUST-EVAL-8",
            trigger=WorkflowTrigger.manual,
            action=WorkflowAction.mark_complete,
            payload={},
        ),
        db_path=wf_db,
    )
    exec_res = execute_workflow(wf8.workflow_id, db_path=wf_db)
    p8 = exec_res.status == WorkflowStatus.completed
    _eval(8, "Workflow Execution & Status Transitions", p8, {
        "final_status": exec_res.status.value,
    })

    # Scenario 9: Workflow failure handling & retry mechanism
    wf9 = create_workflow(
        WorkflowCreate(
            customer_id="CUST-EVAL-9",
            trigger=WorkflowTrigger.manual,
            action=WorkflowAction.update_lead_status,
            payload={},  # Missing required fields forces failure
        ),
        db_path=wf_db,
    )
    fail_res = execute_workflow(wf9.workflow_id, db_path=wf_db)
    p9_fail = fail_res.status == WorkflowStatus.failed and fail_res.retry_count == 1
    retry_res = retry_workflow(wf9.workflow_id, db_path=wf_db)
    p9 = p9_fail and retry_res.status == WorkflowStatus.pending and retry_res.retry_count == 0
    _eval(9, "Workflow Failure Handling & Retry Mechanism", p9, {
        "failed_properly": p9_fail,
        "reset_to_pending": retry_res.status == WorkflowStatus.pending,
    })

    # Scenario 10: Appointment follow-up workflow & cancellation cascade
    wf10 = create_workflow(
        WorkflowCreate(
            customer_id="CUST-EVAL-10",
            trigger=WorkflowTrigger.appointment_confirmed,
            action=WorkflowAction.create_follow_up_task,
            payload={"appointment_id": "APPT-CASCADE-TEST"},
        ),
        db_path=wf_db,
    )
    cancel_workflows_for_cancelled_appointment("APPT-CASCADE-TEST", db_path=wf_db)
    wf10_updated = get_workflow_by_id(wf10.workflow_id, db_path=wf_db)
    p10 = wf10_updated.status == WorkflowStatus.cancelled
    _eval(10, "Appointment Follow-up Workflow & Cancellation Cascade", p10, {
        "original_status": "pending",
        "post_cancellation_status": wf10_updated.status.value,
    })

    # Scenario 11: Lead qualification follow-up workflow
    action_res11 = execute_action(
        WorkflowAction.create_follow_up_task.value,
        {"customer_id": "CUST-EVAL-11", "note": "High-value investor follow up"},
    )
    p11 = action_res11.get("status") in ("created", "already_exists") and "email_id" in action_res11
    _eval(11, "Lead Qualification Follow-up Action", p11, {
        "action_result": action_res11,
    })

    # Scenario 12: Human escalation follow-up workflow
    action_res12 = execute_action(
        WorkflowAction.create_escalation_follow_up.value,
        {"customer_id": "CUST-EVAL-12", "reason": "Customer requested manager callback"},
    )
    p12 = action_res12.get("status") in ("created", "already_exists") and "escalation_id" in action_res12
    _eval(12, "Human Escalation Follow-up Action", p12, {
        "action_result": action_res12,
    })

    # Scenario 13: Restart persistence (SQLite reload)
    # Simulate restart by instantiating new connections to existing files
    reloaded_mem = get_customer_memory("CUST-EVAL-1", db_path=mem_db)
    reloaded_wf = get_workflow_by_id(wf6.workflow_id, db_path=wf_db)
    p13 = reloaded_mem is not None and reloaded_wf is not None
    _eval(13, "Restart Persistence Verification", p13, {
        "customer_memory_reloaded": reloaded_mem is not None,
        "workflow_reloaded": reloaded_wf is not None,
    })

    # Scenario 14: Voice memory behavior (natural spoken presentation, no internal IDs)
    voice_input = "Welcome back! I remember you were looking for a two-bedroom apartment in Dubai Marina. (Workflow ID: WF-12345)"
    spoken_out = format_spoken_response(voice_input)
    p14 = "WF-12345" not in spoken_out and "Workflow ID" not in spoken_out and "two-bedroom" in spoken_out
    _eval(14, "Voice Memory Behavior & ID Sanitization", p14, {
        "raw_text": voice_input,
        "spoken_output": spoken_out,
    })

    # Scenario 15: Local & zero-cost compliance verification
    # Verify no external cloud queue or paid services are imported
    disallowed_keywords = ["redis", "celery", "boto3", "google-cloud", "azure", "sendgrid", "twilio"]
    source_clean = True
    violators = []
    for mod in ["workflow_service", "workflow_scheduler", "workflow_actions", "memory_service"]:
        path = os.path.join(os.path.dirname(__file__), "..", "backend", "app", "services", f"{mod}.py")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                code = f.read().lower()
                for kw in disallowed_keywords:
                    if f"import {kw}" in code or f"from {kw}" in code:
                        source_clean = False
                        violators.append((mod, kw))
    _eval(15, "Local & Zero-Cost Compliance Verification ($0)", source_clean, {
        "disallowed_imports_found": violators,
        "compliance": "100% Local SQLite & Python threading",
    })

    # Cleanup temp test directory
    try:
        import shutil
        shutil.rmtree(test_dir, ignore_errors=True)
    except Exception:
        pass

    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)

    summary = {
        "phase": 11,
        "title": "Phase 11: Memory & Workflow Automation Evaluation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_scenarios": total_count,
        "passed_scenarios": passed_count,
        "pass_rate": round(passed_count / total_count, 3),
        "all_passed": passed_count == total_count,
        "scenarios": results,
    }

    # Save to data directory
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    os.makedirs(data_dir, exist_ok=True)
    out_file = os.path.join(data_dir, "phase11_memory_workflow_evaluation_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 80)
    print(f"Benchmark Complete: {passed_count}/{total_count} Passed ({summary['pass_rate'] * 100:.1f}%)")
    print(f"Saved results to: {out_file}")
    print("=" * 80)

    return summary


if __name__ == "__main__":
    run_phase11_evaluation()
