"""
test_phase14_telemetry_reliability.py — Phase 14.2 Telemetry & LLM Reliability Test Suite

Tests:
1. LM Studio proxy bypass: verify LLMService ignores HTTP_PROXY and HTTPS_PROXY.
2. Customer & lead SQL reconciliation: verify correct table names and lead qualification.
3. LLM latency separation: verify successful generation and failure latencies are calculated independently.
4. Test vs production telemetry isolation: verify tests use isolated database and do not pollute production.
5. Voice metrics: verify real STT/TTS latency is separated from sub-millisecond mock test executions.
6. Appointment counters: verify separate confirmed, pending, cancelled, and total metrics.
7. Workflow lifecycle counters: verify pending, completed, cancelled, and terminally failed distinctions.
"""

import os
import sqlite3
import tempfile
import pytest
from unittest.mock import MagicMock, patch

from app.config import get_settings
from app.services.llm_service import LLMService, LLMConnectionError
from app.services.observability_service import (
    get_metrics_summary,
    init_monitoring_db,
    record_event,
)


class TestLMStudioProxyBypass:
    def test_trust_env_is_false(self):
        svc = LLMService()
        assert svc.trust_env is False

    def test_client_creation_ignores_proxy_env(self, monkeypatch):
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:54289")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:54289")
        svc = LLMService()
        client = svc._create_client(timeout=5.0)
        assert client.trust_env is False
        # Proxy pool should not be attached to client
        if hasattr(client._transport, "_pool"):
            assert getattr(client._transport._pool, "_proxy", None) is None

    def test_llm_check_health_with_proxy_set(self, monkeypatch):
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:54289")
        svc = LLMService()
        health = svc.check_health()
        assert isinstance(health, dict)
        assert "connected" in health
        # Should not return HTTP 400 proxy rejection error
        if health.get("error"):
            assert "Direct IP access is not allowed" not in health["error"]


class TestCustomerAndLeadMetrics:
    def test_customer_lead_querying(self, tmp_path):
        db_file = tmp_path / "test_customers.db"
        conn = sqlite3.connect(str(db_file))
        conn.execute("""
            CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY,
                full_name TEXT,
                lead_score INTEGER DEFAULT 0
            )
        """)
        conn.execute("INSERT INTO customers VALUES ('C1', 'Lead High', 75)")
        conn.execute("INSERT INTO customers VALUES ('C2', 'Lead Low', 25)")
        conn.execute("""
            CREATE TABLE escalations (
                escalation_id TEXT PRIMARY KEY,
                reason TEXT
            )
        """)
        conn.execute("INSERT INTO escalations VALUES ('E1', 'Human agent requested')")
        conn.commit()
        conn.close()

        # Point customer_db_path to test DB
        settings = get_settings()
        orig_path = settings.customer_db_path
        settings.customer_db_path = str(db_file)
        try:
            summary = get_metrics_summary()
            assert summary["business"]["total_leads"] == 2
            assert summary["business"]["qualified_leads"] == 1
            assert summary["business"]["escalations_count"] == 1
        finally:
            settings.customer_db_path = orig_path


class TestTelemetryCalculations:
    def test_llm_latency_separation(self, tmp_path):
        mon_db = tmp_path / "test_mon.db"
        init_monitoring_db(str(mon_db))

        # Record 10 fast failures (~15ms)
        for i in range(10):
            record_event(
                category="llm",
                event_type="chat_completion",
                duration_ms=15.0,
                status="error",
                error_message="Test failure",
                db_path=str(mon_db),
            )

        # Record 2 successful generations (~6000ms)
        record_event(
            category="llm",
            event_type="chat_completion",
            duration_ms=5000.0,
            status="success",
            db_path=str(mon_db),
        )
        record_event(
            category="llm",
            event_type="chat_completion",
            duration_ms=7000.0,
            status="success",
            db_path=str(mon_db),
        )

        summary = get_metrics_summary(db_path=str(mon_db))
        # Successful generation latency should be ~6000ms, NOT pulled down to 15ms
        assert summary["llm"]["latency_median_ms"] >= 5000.0
        assert summary["llm"]["failure_latency_median_ms"] == 15.0
        assert summary["llm"]["success_count"] == 2
        assert summary["llm"]["failure_count"] == 10

    def test_llm_recent_24h_window_isolates_legacy_errors(self, tmp_path):
        from datetime import datetime, timedelta, timezone

        mon_db = tmp_path / "test_mon_window.db"
        init_monitoring_db(str(mon_db))

        old_ts = (datetime.now(timezone.utc) - timedelta(days=4)).isoformat()
        conn = sqlite3.connect(str(mon_db))
        for idx in range(5):
            conn.execute(
                """
                INSERT INTO events (
                    event_id, timestamp, category, event_type, correlation_id,
                    duration_ms, status, payload, error_message
                ) VALUES (?, ?, 'llm', 'chat_completion', NULL, 12.0, 'error', '{}', 'Legacy error')
                """,
                (f"evt_old_{idx}", old_ts),
            )
        conn.commit()
        conn.close()

        # Without recent events, summary falls back to all_time
        fallback_summary = get_metrics_summary(db_path=str(mon_db))
        assert fallback_summary["llm"]["window"] == "all_time"
        assert fallback_summary["llm"]["availability_percent"] == 0.0

        # Add fresh successful LLM events -> recent 24h window takes precedence without deleting history
        record_event("llm", "chat_completion", duration_ms=11000.0, status="success", db_path=str(mon_db))
        record_event("llm", "chat_completion", duration_ms=13000.0, status="success", db_path=str(mon_db))

        summary = get_metrics_summary(db_path=str(mon_db))
        assert summary["llm"]["window"] == "24h"
        assert summary["llm"]["total_calls"] == 2
        assert summary["llm"]["success_count"] == 2
        assert summary["llm"]["failure_count"] == 0
        assert summary["llm"]["availability_percent"] == 100.0
        assert summary["llm"]["latency_median_ms"] == 12000.0
        assert summary["llm"]["all_time_total_calls"] == 7
        assert summary["llm"]["all_time_failure_count"] == 5

    def test_voice_metrics_mock_separation(self, tmp_path):
        mon_db = tmp_path / "test_mon.db"
        init_monitoring_db(str(mon_db))

        # Record 10 mock STT calls (< 1ms)
        for i in range(10):
            record_event(
                category="voice",
                event_type="stt_transcription",
                duration_ms=0.05,
                status="success",
                db_path=str(mon_db),
            )

        # Record 2 real STT calls (> 1ms)
        record_event(
            category="voice",
            event_type="stt_transcription",
            duration_ms=600.0,
            status="success",
            db_path=str(mon_db),
        )
        record_event(
            category="voice",
            event_type="stt_transcription",
            duration_ms=800.0,
            status="success",
            db_path=str(mon_db),
        )

        summary = get_metrics_summary(db_path=str(mon_db))
        # Median should reflect real execution (~700ms), not 0.05ms
        assert summary["voice"]["stt_latency_median_ms"] >= 600.0
        assert summary["voice"]["stt_real_transcriptions_count"] == 2
        assert summary["voice"]["stt_transcriptions_count"] == 12
        assert summary["voice"]["latency_scope"] == "server_orchestration_only"

    def test_appointment_metrics_breakdown(self, tmp_path):
        appt_db = tmp_path / "test_appts.db"
        conn = sqlite3.connect(str(appt_db))
        conn.execute("""
            CREATE TABLE appointments (
                appointment_id TEXT PRIMARY KEY,
                status TEXT
            )
        """)
        conn.execute("INSERT INTO appointments VALUES ('A1', 'confirmed')")
        conn.execute("INSERT INTO appointments VALUES ('A2', 'confirmed')")
        conn.execute("INSERT INTO appointments VALUES ('A3', 'pending_confirmation')")
        conn.execute("INSERT INTO appointments VALUES ('A4', 'cancelled')")
        conn.commit()
        conn.close()

        settings = get_settings()
        orig_path = settings.appointment_db_path
        settings.appointment_db_path = str(appt_db)
        try:
            summary = get_metrics_summary()
            assert summary["business"]["appointments_total"] == 4
            assert summary["business"]["appointments_confirmed"] == 2
            assert summary["business"]["appointments_booked"] == 2  # alias
            assert summary["business"]["appointments_pending"] == 1
            assert summary["business"]["appointments_cancelled"] == 1
        finally:
            settings.appointment_db_path = orig_path

    def test_workflow_metrics_breakdown(self, tmp_path):
        wf_db = tmp_path / "test_wf.db"
        conn = sqlite3.connect(str(wf_db))
        conn.execute("""
            CREATE TABLE workflows (
                workflow_id TEXT PRIMARY KEY,
                status TEXT,
                retry_count INTEGER DEFAULT 0
            )
        """)
        conn.execute("INSERT INTO workflows VALUES ('W1', 'pending', 0)")
        conn.execute("INSERT INTO workflows VALUES ('W2', 'pending', 2)")
        conn.execute("INSERT INTO workflows VALUES ('W3', 'completed', 0)")
        conn.execute("INSERT INTO workflows VALUES ('W4', 'cancelled', 0)")
        conn.execute("INSERT INTO workflows VALUES ('W5', 'failed', 3)")
        conn.commit()
        conn.close()

        settings = get_settings()
        orig_path = settings.workflow_db_path
        settings.workflow_db_path = str(wf_db)
        try:
            summary = get_metrics_summary()
            assert summary["workflows"]["total_scheduled"] == 5
            assert summary["workflows"]["pending"] == 2
            assert summary["workflows"]["completed"] == 1
            assert summary["workflows"]["cancelled"] == 1
            assert summary["workflows"]["failed"] == 1
            assert summary["workflows"]["terminally_failed"] == 1
            assert summary["workflows"]["retried"] == 2
        finally:
            settings.workflow_db_path = orig_path


class TestTelemetryDatabaseIsolation:
    def test_test_environment_uses_isolated_db(self):
        settings = get_settings()
        # Verify monitoring_db_path is redirected to a temporary test DB
        assert "data/monitoring.db" not in settings.monitoring_db_path.replace("\\", "/")
        assert os.path.exists(settings.monitoring_db_path)
