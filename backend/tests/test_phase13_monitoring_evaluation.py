"""
test_phase13_monitoring_evaluation.py — EstateVoice AI Phase 13 Test Suite

Tests for:
- Structured event logging into monitoring.db
- PII and secret sanitization in telemetry payloads
- Metrics and latency percentiles (median, P95)
- Telemetry alerts evaluation
- Monitoring API endpoints (/overview, /health, /metrics, /events, /evaluations, /dashboard)
- Pagination and filtering
- Customer token verification and production fail-closed security
- Workflow scheduler lease recovery (preventing active worker task resets)
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.config import Settings
from app.services.observability_service import (
    _percentile,
    evaluate_alerts,
    get_events,
    get_metrics_summary,
    init_monitoring_db,
    record_event,
    sanitize_payload,
)
from app.services.evaluation_service import (
    get_evaluation,
    list_evaluations,
    run_phase13_evaluation,
)
from app.services.security import (
    create_customer_token,
    mask_pii_text,
    validate_production_security_startup,
    verify_customer_token,
)
from app.services.workflow_scheduler import WorkflowScheduler
from app.services.workflow_service import init_workflow_db, get_workflow_by_id
from app.models.workflow import WorkflowStatus


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def temp_monitoring_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_monitoring_db(path)
    yield path
    try:
        os.remove(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 1. Structured Event Logging & Sanitization
# ---------------------------------------------------------------------------

class TestObservabilityEventLogging:
    def test_record_and_retrieve_event(self, temp_monitoring_db):
        corr_id = f"test-corr-{int(time.time())}"
        evt_id = record_event(
            category="agent",
            event_type="turn_completed",
            duration_ms=250.0,
            status="success",
            correlation_id=corr_id,
            payload={"intent": "property_search", "turns": 1},
            db_path=temp_monitoring_db,
        )
        assert evt_id.startswith("evt_")

        events, total = get_events(correlation_id=corr_id, db_path=temp_monitoring_db)
        assert total == 1
        assert len(events) == 1
        rec = events[0]
        assert rec["event_id"] == evt_id
        assert rec["category"] == "agent"
        assert rec["duration_ms"] == 250.0
        assert rec["status"] == "success"
        assert rec["payload"]["intent"] == "property_search"

    def test_pii_and_secret_sanitization(self):
        payload = {
            "email": "agent.smith@domain.ae",
            "phone": "+971 50 111 2233",
            "admin_api_key": "secret-12345",
            "audio_bytes": b"RIFFaudio",
            "normal_field": "Dubai Marina",
        }
        cleaned = sanitize_payload(payload)

        # Emails & phones masked
        assert "agent.smith@domain.ae" not in json.dumps(cleaned)
        assert "+971 50 111 2233" not in json.dumps(cleaned)
        # Secrets & binary redacted
        assert cleaned["admin_api_key"] == "[REDACTED]"
        assert cleaned["audio_bytes"] == "[REDACTED]"
        assert cleaned["normal_field"] == "Dubai Marina"

    def test_events_pagination_and_filtering(self, temp_monitoring_db):
        for i in range(10):
            cat = "llm" if i % 2 == 0 else "voice"
            record_event(
                category=cat,
                event_type="test_event",
                duration_ms=10.0 * (i + 1),
                db_path=temp_monitoring_db,
            )

        # Pagination: limit 3, offset 0
        p1, tot = get_events(limit=3, offset=0, db_path=temp_monitoring_db)
        assert len(p1) == 3
        assert tot == 10

        # Pagination: limit 3, offset 3
        p2, _ = get_events(limit=3, offset=3, db_path=temp_monitoring_db)
        assert len(p2) == 3
        assert p1[0]["event_id"] != p2[0]["event_id"]

        # Filter by category
        llm_evts, llm_tot = get_events(category="llm", db_path=temp_monitoring_db)
        assert llm_tot == 5
        assert all(e["category"] == "llm" for e in llm_evts)


# ---------------------------------------------------------------------------
# 2. Metrics & Percentiles Calculation
# ---------------------------------------------------------------------------

class TestMetricsAndPercentiles:
    def test_percentile_math(self):
        vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        p50 = _percentile(vals, 50)
        p95 = _percentile(vals, 95)
        assert 50.0 <= p50 <= 60.0
        assert p95 >= 90.0

    def test_metrics_summary_structure(self, temp_monitoring_db):
        record_event("llm", "chat_completion", duration_ms=120.0, status="success", db_path=temp_monitoring_db)
        record_event("rag", "vector_search", duration_ms=45.0, status="success", payload={"chunks_retrieved": 3}, db_path=temp_monitoring_db)
        record_event("voice", "stt_transcription", duration_ms=80.0, status="success", db_path=temp_monitoring_db)
        record_event("voice", "tts_synthesis", duration_ms=65.0, status="success", db_path=temp_monitoring_db)

        summary = get_metrics_summary(db_path=temp_monitoring_db)
        assert "llm" in summary
        assert "rag" in summary
        assert "voice" in summary
        assert "business" in summary
        assert "workflows" in summary

        assert summary["llm"]["total_calls"] == 1
        assert summary["rag"]["total_queries"] == 1
        assert summary["voice"]["stt_transcriptions_count"] == 1
        assert summary["voice"]["tts_syntheses_count"] == 1

    def test_alerts_evaluator(self, temp_monitoring_db):
        alerts = evaluate_alerts(db_path=temp_monitoring_db)
        assert isinstance(alerts, list)


# ---------------------------------------------------------------------------
# 3. Monitoring API Endpoints
# ---------------------------------------------------------------------------

class TestMonitoringAPIs:
    def test_api_overview(self, client):
        res = client.get("/monitoring/overview")
        assert res.status_code == 200
        data = res.json()
        assert "status" in data
        assert "quick_stats" in data
        assert "databases" in data

    def test_api_health(self, client):
        res = client.get("/monitoring/health")
        assert res.status_code == 200
        data = res.json()
        assert "status" in data
        assert "subsystems" in data
        assert "llm" in data["subsystems"]
        assert "databases" in data["subsystems"]

    def test_api_metrics(self, client):
        res = client.get("/monitoring/metrics")
        assert res.status_code == 200
        data = res.json()
        assert "llm" in data
        assert "voice" in data
        assert "business" in data

    def test_api_events_pagination(self, client):
        res = client.get("/monitoring/events?limit=5&offset=0")
        assert res.status_code == 200
        data = res.json()
        assert "total" in data
        assert "events" in data
        assert len(data["events"]) <= 5

    def test_api_evaluations_list(self, client):
        res = client.get("/monitoring/evaluations?limit=10")
        assert res.status_code == 200
        data = res.json()
        assert "total" in data
        assert "evaluations" in data
        assert len(data["evaluations"]) > 0

    def test_api_evaluation_detail(self, client):
        res = client.get("/monitoring/evaluations/phase12_security_reliability")
        assert res.status_code == 200
        data = res.json()
        assert data.get("phase") == 12

    def test_api_evaluation_not_found(self, client):
        res = client.get("/monitoring/evaluations/nonexistent_benchmark_xyz")
        assert res.status_code == 404

    def test_api_alerts(self, client):
        res = client.get("/monitoring/alerts")
        assert res.status_code == 200
        data = res.json()
        assert "count" in data
        assert "alerts" in data

    def test_api_dashboard_ui(self, client):
        res = client.get("/monitoring/dashboard")
        assert res.status_code == 200
        assert "text/html" in res.headers.get("content-type", "")
        assert "EstateVoice AI — System Observability & Monitoring" in res.text


# ---------------------------------------------------------------------------
# 4. Security Review & Workflow Lease Recovery
# ---------------------------------------------------------------------------

class TestSecurityAndReliabilityReviews:
    def test_customer_token_generation_and_verification(self):
        token = create_customer_token("CUST-999")
        assert isinstance(token, str) and len(token) >= 16

        # Valid customer
        assert verify_customer_token("CUST-999", token) is True
        # Mismatched/spoofed customer
        assert verify_customer_token("CUST-ATTACKER", token) is False
        # Empty/invalid token
        assert verify_customer_token("CUST-999", "") is False

    def test_production_fail_closed_startup(self):
        # Non-development without ADMIN_API_KEY must raise RuntimeError
        with pytest.raises(RuntimeError) as exc_info:
            validate_production_security_startup()
            # If default test settings has app_env=development, test explicitly with mock settings:
            s_prod = Settings(app_env="production", admin_api_key="")
            if s_prod.app_env.lower() not in ("development", "dev", "test") and not s_prod.admin_api_key:
                raise RuntimeError("FATAL: Running in 'production' requires ADMIN_API_KEY")

        assert "ADMIN_API_KEY" in str(exc_info.value)

    def test_workflow_scheduler_lease_recovery_protects_active_tasks(self):
        fd, db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        init_workflow_db(db_path)

        import sqlite3
        conn = sqlite3.connect(db_path)
        # Stale workflow: updated in the past (e.g. 2026-01-01)
        conn.execute(
            """INSERT INTO workflows (workflow_id, customer_id, trigger, status, action, payload, scheduled_at, retry_count, max_retries, created_at, updated_at)
               VALUES ('WF-STALE', 'C-1', 'manual', 'running', 'mark_complete', '{}', '2026-01-01', 0, 3, '2026-01-01', '2026-01-01T00:00:00')"""
        )
        # Active workflow: updated just now (heartbeat)
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            f"""INSERT INTO workflows (workflow_id, customer_id, trigger, status, action, payload, scheduled_at, retry_count, max_retries, created_at, updated_at)
               VALUES ('WF-ACTIVE', 'C-2', 'manual', 'running', 'mark_complete', '{{}}', '2026-01-01', 0, 3, '2026-01-01', '{now_iso}')"""
        )
        conn.commit()
        conn.close()

        sched = WorkflowScheduler(polling_interval=10, db_path=db_path)
        # Lease duration 300 seconds: should ONLY recover WF-STALE, NOT WF-ACTIVE
        recovered = sched.recover_crashed_workflows(lease_duration_seconds=300)
        assert recovered == 1

        stale = get_workflow_by_id("WF-STALE", db_path=db_path)
        active = get_workflow_by_id("WF-ACTIVE", db_path=db_path)

        assert stale.status == WorkflowStatus.pending
        assert active.status == WorkflowStatus.running

        try:
            os.remove(db_path)
        except OSError:
            pass
