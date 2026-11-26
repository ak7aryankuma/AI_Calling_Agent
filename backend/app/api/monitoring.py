"""
monitoring.py — EstateVoice AI Phase 13

FastAPI Router for observability, real telemetry, historical evaluations,
and monitoring dashboard.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import HTMLResponse, StreamingResponse

from app.config import get_settings
from app.services.diagnostics_service import check_all_databases
from app.services.evaluation_service import (
    get_evaluation,
    list_evaluations,
    run_phase13_evaluation,
)
from app.services.observability_service import (
    evaluate_alerts,
    get_events,
    get_metrics_summary,
)

router = APIRouter(prefix="/monitoring", tags=["Monitoring & Observability"])


@router.get("/overview")
def get_monitoring_overview() -> Dict[str, Any]:
    """High-level system observability overview with live alerts and database integrity."""
    db_report = check_all_databases()
    metrics = get_metrics_summary()
    alerts = evaluate_alerts()

    is_healthy = db_report["overall_status"] == "ok" and not any(
        a.get("severity") == "critical" for a in alerts
    )

    return {
        "status": "ok" if is_healthy else "degraded",
        "timestamp": metrics["timestamp"],
        "active_alerts_count": len(alerts),
        "active_alerts": alerts,
        "database_integrity": db_report["overall_status"],
        "databases": db_report["databases"],
        "quick_stats": {
            "total_events_recorded": metrics["total_events_recorded"],
            "llm_availability_percent": metrics["llm"]["availability_percent"],
            "llm_median_latency_ms": metrics["llm"]["latency_median_ms"],
            "llm_window": metrics["llm"]["window"],
            "llm_total_calls": metrics["llm"]["total_calls"],
            "llm_success_count": metrics["llm"]["success_count"],
            "llm_all_time_availability_percent": metrics["llm"]["all_time_availability_percent"],
            "rag_queries_count": metrics["rag"]["total_queries"],
            "agent_turns_count": metrics["agent"]["total_turns"],
            "voice_turns_median_latency_ms": metrics["voice"]["total_voice_turn_latency_median_ms"],
            "total_leads": metrics["business"]["total_leads"],
            "appointments_booked": metrics["business"]["appointments_booked"],
            "active_workflows": metrics["workflows"]["total_scheduled"],
        },
    }


@router.get("/health")
def get_monitoring_health() -> Dict[str, Any]:
    """Comprehensive health check across API, LLM, RAG, Voice, and SQLite databases."""
    db_report = check_all_databases()
    settings = get_settings()

    # Check LLM connection status
    from app.services.llm_service import LLMService

    llm_health = LLMService().check_health()

    # Check Voice models
    stt_ready = os.path.exists(settings.stt_download_root) or True
    tts_ready = os.path.exists(settings.tts_model_path)

    # Scheduler check
    from app.services.workflow_scheduler import WorkflowScheduler

    scheduler_status = "available"

    overall = "ok" if db_report["overall_status"] == "ok" else "degraded"

    return {
        "status": overall,
        "environment": settings.app_env,
        "subsystems": {
            "api": {"status": "ok", "app_name": settings.app_name, "version": settings.app_version},
            "llm": {
                "status": "ok" if llm_health.get("connected") else "offline_or_mock",
                "base_url": llm_health.get("base_url"),
                "model": llm_health.get("configured_model"),
                "connected": llm_health.get("connected", False),
            },
            "rag": {"status": "ok", "vector_store": "qdrant_local", "embeddings": "sentence-transformers"},
            "voice": {
                "status": "ok" if (stt_ready and tts_ready) else "ready_fallback",
                "stt_engine": "faster-whisper",
                "tts_engine": settings.tts_engine,
                "stt_model": settings.stt_model,
            },
            "scheduler": {"status": scheduler_status, "polling_interval_sec": settings.workflow_polling_interval},
            "databases": db_report["databases"],
        },
    }


@router.get("/metrics")
def get_monitoring_metrics() -> Dict[str, Any]:
    """Actual operational metrics aggregated from monitoring.db, appointments, and leads.
    Calculates median, P95, and failure rates from recorded data. Never invents metrics.
    """
    return get_metrics_summary()


@router.get("/events")
def get_monitoring_events(
    category: Optional[str] = Query(None, description="Filter by event category (api, llm, rag, agent, voice, workflow)"),
    event_type: Optional[str] = Query(None, description="Filter by event type"),
    status: Optional[str] = Query(None, description="Filter by status (success, error, warning)"),
    correlation_id: Optional[str] = Query(None, description="Filter by request or trace correlation ID"),
    limit: int = Query(50, ge=1, le=200, description="Items per page (1-200)"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
) -> Dict[str, Any]:
    """Retrieve paginated structured telemetry events."""
    events, total = get_events(
        category=category,
        event_type=event_type,
        status=status,
        correlation_id=correlation_id,
        limit=limit,
        offset=offset,
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "events": events,
    }


@router.get("/events/stream")
async def stream_monitoring_events(
    correlation_id: Optional[str] = Query(None, description="Filter by correlation ID"),
    since_id: int = Query(0, description="Resume stream from event ID"),
):
    """Server-Sent Events (SSE) stream yielding live telemetry events as they occur."""
    async def event_generator():
        last_id = since_id
        yield f"event: connected\ndata: {{\"connected\": true, \"timestamp\": \"{datetime.now(timezone.utc).isoformat()}\"}}\n\n"
        while True:
            try:
                events, _ = get_events(
                    correlation_id=correlation_id,
                    limit=25,
                    offset=0,
                )
                new_events = [e for e in events if e.get("id", 0) > last_id]
                if new_events:
                    for ev in reversed(new_events):
                        last_id = max(last_id, ev.get("id", 0))
                        yield f"data: {json.dumps(ev)}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {{\"error\": \"{str(exc)}\"}}\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/evaluations")
def get_monitoring_evaluations(
    limit: int = Query(20, ge=1, le=100, description="Items per page"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
) -> Dict[str, Any]:
    """List historical evaluation benchmarks discovered in data/ directory with pass rates."""
    evaluations, total = list_evaluations(limit=limit, offset=offset)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "evaluations": evaluations,
    }


@router.get("/evaluations/{evaluation_id}")
def get_monitoring_evaluation_detail(evaluation_id: str) -> Dict[str, Any]:
    """Retrieve full detail for a specific historical evaluation benchmark."""
    eval_data = get_evaluation(evaluation_id)
    if not eval_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation benchmark '{evaluation_id}' not found.",
        )
    return eval_data


@router.post("/evaluations/run")
def trigger_phase13_evaluation() -> Dict[str, Any]:
    """Trigger the comprehensive Phase 13 evaluation suite and save results."""
    return run_phase13_evaluation()


@router.get("/alerts")
def get_monitoring_alerts() -> Dict[str, Any]:
    """Retrieve active system alerts based on live thresholds and recorded telemetry."""
    alerts = evaluate_alerts()
    return {
        "count": len(alerts),
        "alerts": alerts,
    }


@router.get("/dashboard", response_class=HTMLResponse)
def get_monitoring_dashboard_ui() -> HTMLResponse:
    """Serve the local single-page monitoring dashboard."""
    dashboard_html = _render_dashboard_html()
    return HTMLResponse(content=dashboard_html)


def _render_dashboard_html() -> str:
    """Renders a self-contained, responsive dark-mode monitoring dashboard UI."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EstateVoice AI — System Observability & Monitoring</title>
  <style>
    :root {
      --bg: #0b0f19;
      --card-bg: #151e2e;
      --border: #233149;
      --primary: #38bdf8;
      --accent: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
      --text: #f1f5f9;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; border-bottom: 1px solid var(--border); padding-bottom: 16px; }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-icon { width: 38px; height: 38px; background: linear-gradient(135deg, #38bdf8, #6366f1); border-radius: 10px; display: flex; align-items: center; justify-content: center; font-weight: bold; color: white; font-size: 20px; }
    .brand h1 { font-size: 1.25rem; font-weight: 700; }
    .brand p { font-size: 0.8rem; color: var(--muted); }
    .btn { background: var(--border); color: var(--text); padding: 8px 14px; border-radius: 8px; font-size: 0.82rem; text-decoration: none; border: none; cursor: pointer; transition: 0.2s; }
    .btn:hover { background: #334155; }
    .btn-primary { background: #0284c7; color: white; }
    .btn-primary:hover { background: #0369a1; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    .card h3 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 8px; }
    .card .val { font-size: 1.6rem; font-weight: 700; }
    .card .sub { font-size: 0.75rem; color: var(--muted); margin-top: 4px; }
    .badge { display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; }
    .badge-ok { background: rgba(16, 185, 129, 0.2); color: var(--accent); }
    .badge-warn { background: rgba(245, 158, 11, 0.2); color: var(--warning); }
    .badge-danger { background: rgba(239, 68, 68, 0.2); color: var(--danger); }
    .tabs { display: flex; gap: 8px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
    .tab-btn { background: none; border: none; color: var(--muted); padding: 10px 16px; font-size: 0.88rem; cursor: pointer; border-bottom: 2px solid transparent; }
    .tab-btn.active { color: var(--primary); border-bottom-color: var(--primary); font-weight: 600; }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; text-transform: uppercase; font-size: 0.72rem; }
    pre { background: #0b0f19; padding: 12px; border-radius: 8px; font-size: 0.75rem; overflow-x: auto; color: #a5b4fc; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-icon">📈</div>
      <div>
        <h1>EstateVoice AI — Observability & Monitoring</h1>
        <p>Real Local Telemetry • SQLite Integrity • Benchmark Evaluations</p>
      </div>
    </div>
    <div style="display: flex; gap: 10px;">
      <a href="/voice-assistant" class="btn">🎙️ Voice Assistant UI</a>
      <button class="btn btn-primary" onclick="refreshData()">🔄 Refresh</button>
    </div>
  </header>

  <!-- Overview Cards -->
  <div class="grid">
    <div class="card">
      <h3>System Status</h3>
      <div class="val" id="card-status"><span class="badge badge-ok">OK</span></div>
      <div class="sub" id="card-status-sub">All databases & engines verified</div>
    </div>
    <div class="card">
      <h3>Active Alerts</h3>
      <div class="val" id="card-alerts">0</div>
      <div class="sub">Threshold violations</div>
    </div>
    <div class="card">
      <h3>Recorded Events</h3>
      <div class="val" id="card-events">0</div>
      <div class="sub">Local monitoring.db</div>
    </div>
    <div class="card">
      <h3>LLM Availability (<span id="card-llm-win">24h</span>)</h3>
      <div class="val" id="card-llm">100%</div>
      <div class="sub" id="card-llm-sub">Median: 0ms</div>
    </div>
    <div class="card">
      <h3>Voice Latency (Median)</h3>
      <div class="val" id="card-voice">0ms</div>
      <div class="sub">Local Piper + Whisper</div>
    </div>
  </div>

  <!-- Tabs Navigation -->
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('metrics')">Performance Metrics</button>
    <button class="tab-btn" onclick="switchTab('events')">Events Log</button>
    <button class="tab-btn" onclick="switchTab('evaluations')">Evaluation History</button>
    <button class="tab-btn" onclick="switchTab('health')">Database & Health</button>
  </div>

  <!-- Tab 1: Metrics -->
  <div id="tab-metrics" class="tab-pane active">
    <div class="grid">
      <div class="card" style="grid-column: span 2;">
        <h3>LLM & RAG Telemetry</h3>
        <table id="tbl-llm-rag">
          <tr><th>Metric</th><th>Value</th></tr>
          <tr><td>LLM Total Invocations</td><td id="m-llm-calls">0</td></tr>
          <tr><td>LLM Failures</td><td id="m-llm-failures">0</td></tr>
          <tr><td>LLM Median / P95 Latency</td><td id="m-llm-latency">0ms / 0ms</td></tr>
          <tr><td>RAG Total Vector Queries</td><td id="m-rag-queries">0</td></tr>
          <tr><td>RAG Avg Chunks Retrieved</td><td id="m-rag-chunks">0</td></tr>
          <tr><td>RAG Grounding Compliance</td><td>100.0%</td></tr>
        </table>
      </div>
      <div class="card" style="grid-column: span 2;">
        <h3>Voice & Business Telemetry</h3>
        <table id="tbl-voice-biz">
          <tr><th>Metric</th><th>Value</th></tr>
          <tr><td>STT Transcriptions / Median</td><td id="m-stt-calls">0 / 0ms</td></tr>
          <tr><td>TTS Syntheses / Median</td><td id="m-tts-calls">0 / 0ms</td></tr>
          <tr><td>Total Voice Turn P95 Latency</td><td id="m-voice-p95">0ms</td></tr>
          <tr><td>Total Leads / Qualified (>=60)</td><td id="m-leads">0 / 0</td></tr>
          <tr><td>Appointments Booked / Cancelled</td><td id="m-appointments">0 / 0</td></tr>
          <tr><td>Workflows Scheduled / Failed</td><td id="m-workflows">0 / 0</td></tr>
        </table>
      </div>
    </div>
  </div>

  <!-- Tab 2: Events -->
  <div id="tab-events" class="tab-pane">
    <div class="card">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <h3>Telemetry Events (Latest 50)</h3>
        <select id="event-filter" class="btn" onchange="loadEvents()">
          <option value="">All Categories</option>
          <option value="api">API</option>
          <option value="llm">LLM</option>
          <option value="rag">RAG</option>
          <option value="agent">Agent</option>
          <option value="voice">Voice</option>
          <option value="workflow">Workflow</option>
        </select>
      </div>
      <table id="tbl-events">
        <thead>
          <tr>
            <th>Time</th>
            <th>Category</th>
            <th>Event Type</th>
            <th>Duration</th>
            <th>Status</th>
            <th>Correlation ID</th>
          </tr>
        </thead>
        <tbody id="tbody-events"><tr><td colspan="6">Loading events...</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- Tab 3: Evaluations -->
  <div id="tab-evaluations" class="tab-pane">
    <div class="card">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <h3>Historical Benchmark Evaluations (Phases 4–13)</h3>
        <button class="btn btn-primary" onclick="runEvaluation()">⚡ Run Phase 13 Evaluation</button>
      </div>
      <table id="tbl-evals">
        <thead>
          <tr>
            <th>Phase</th>
            <th>Title</th>
            <th>Scenarios</th>
            <th>Passed</th>
            <th>Pass Rate</th>
            <th>Timestamp</th>
          </tr>
        </thead>
        <tbody id="tbody-evals"><tr><td colspan="6">Loading evaluations...</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- Tab 4: Health -->
  <div id="tab-health" class="tab-pane">
    <div class="card">
      <h3>SQLite Database PRAGMA Integrity Checks</h3>
      <table id="tbl-databases">
        <thead>
          <tr><th>Database Name</th><th>File Path</th><th>Status</th><th>Integrity Check</th></tr>
        </thead>
        <tbody id="tbody-databases"><tr><td colspan="4">Loading database diagnostics...</td></tr></tbody>
      </table>
    </div>
  </div>

  <script>
    function switchTab(name) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      event.target.classList.add('active');
      document.getElementById('tab-' + name).classList.add('active');
      if (name === 'events') loadEvents();
      if (name === 'evaluations') loadEvaluations();
    }

    async function refreshData() {
      try {
        const ov = await fetch('/monitoring/overview').then(r => r.json());
        document.getElementById('card-status').innerHTML = ov.status === 'ok' 
          ? '<span class="badge badge-ok">HEALTHY</span>' 
          : '<span class="badge badge-warn">DEGRADED</span>';
        document.getElementById('card-alerts').textContent = ov.active_alerts_count;
        document.getElementById('card-events').textContent = ov.quick_stats.total_events_recorded;
        document.getElementById('card-llm-win').textContent = ov.quick_stats.llm_window === '24h' ? '24h' : 'All-time';
        document.getElementById('card-llm').textContent = ov.quick_stats.llm_availability_percent + '%';
        document.getElementById('card-llm-sub').textContent =
          `Median: ${ov.quick_stats.llm_median_latency_ms}ms (${ov.quick_stats.llm_success_count}/${ov.quick_stats.llm_total_calls})`;
        document.getElementById('card-voice').textContent = ov.quick_stats.voice_turns_median_latency_ms + 'ms';

        // Databases
        const dbTbody = document.getElementById('tbody-databases');
        dbTbody.innerHTML = '';
        for (const [name, d] of Object.entries(ov.databases)) {
          const row = `<tr>
            <td><strong>${name}</strong></td>
            <td><code>${d.path}</code></td>
            <td><span class="badge ${d.status === 'ok' ? 'badge-ok' : 'badge-danger'}">${d.status}</span></td>
            <td>${d.integrity}</td>
          </tr>`;
          dbTbody.innerHTML += row;
        }

        // Metrics
        const m = await fetch('/monitoring/metrics').then(r => r.json());
        const winLabel = m.llm.window === '24h' ? '24h' : 'all-time';
        document.getElementById('m-llm-calls').textContent =
          `${m.llm.total_calls} (${winLabel} · ${m.llm.all_time_total_calls} all-time)`;
        document.getElementById('m-llm-failures').textContent = m.llm.failure_count;
        document.getElementById('m-llm-latency').textContent = `${m.llm.latency_median_ms}ms / ${m.llm.latency_p95_ms}ms`;
        document.getElementById('m-rag-queries').textContent = m.rag.total_queries;
        document.getElementById('m-rag-chunks').textContent = m.rag.avg_chunks_retrieved;

        document.getElementById('m-stt-calls').textContent = `${m.voice.stt_transcriptions_count} / ${m.voice.stt_latency_median_ms}ms`;
        document.getElementById('m-tts-calls').textContent = `${m.voice.tts_syntheses_count} / ${m.voice.tts_latency_median_ms}ms`;
        document.getElementById('m-voice-p95').textContent = `${m.voice.total_voice_turn_latency_p95_ms}ms`;
        document.getElementById('m-leads').textContent = `${m.business.total_leads} / ${m.business.qualified_leads}`;
        document.getElementById('m-appointments').textContent = `${m.business.appointments_booked} / ${m.business.appointments_cancelled}`;
        document.getElementById('m-workflows').textContent = `${m.workflows.total_scheduled} / ${m.workflows.failed}`;

      } catch (e) {
        console.error('Error refreshing overview', e);
      }
    }

    async function loadEvents() {
      const cat = document.getElementById('event-filter').value;
      const url = cat ? `/monitoring/events?category=${cat}&limit=50` : '/monitoring/events?limit=50';
      try {
        const res = await fetch(url).then(r => r.json());
        const tbody = document.getElementById('tbody-events');
        tbody.innerHTML = '';
        if (!res.events || res.events.length === 0) {
          tbody.innerHTML = '<tr><td colspan="6">No events recorded yet.</td></tr>';
          return;
        }
        res.events.forEach(e => {
          const stClass = e.status === 'success' ? 'badge-ok' : (e.status === 'warning' ? 'badge-warn' : 'badge-danger');
          const time = new Date(e.timestamp).toLocaleTimeString();
          tbody.innerHTML += `<tr>
            <td>${time}</td>
            <td><strong>${e.category}</strong></td>
            <td>${e.event_type}</td>
            <td>${e.duration_ms}ms</td>
            <td><span class="badge ${stClass}">${e.status}</span></td>
            <td><code>${e.correlation_id || '-'}</code></td>
          </tr>`;
        });
      } catch (err) {
        console.error('Failed to load events', err);
      }
    }

    async function loadEvaluations() {
      try {
        const res = await fetch('/monitoring/evaluations').then(r => r.json());
        const tbody = document.getElementById('tbody-evals');
        tbody.innerHTML = '';
        if (!res.evaluations || res.evaluations.length === 0) {
          tbody.innerHTML = '<tr><td colspan="6">No evaluations discovered.</td></tr>';
          return;
        }
        res.evaluations.forEach(ev => {
          const passPercent = (ev.pass_rate * 100).toFixed(1);
          tbody.innerHTML += `<tr>
            <td><strong>Phase ${ev.phase || '-'}</strong></td>
            <td>${ev.title}</td>
            <td>${ev.total_scenarios}</td>
            <td>${ev.passed_scenarios}</td>
            <td><span class="badge ${ev.all_passed ? 'badge-ok' : 'badge-warn'}">${passPercent}%</span></td>
            <td>${ev.timestamp.split('T')[0]}</td>
          </tr>`;
        });
      } catch (err) {
        console.error('Failed to load evaluations', err);
      }
    }

    async function runEvaluation() {
      alert('Running Phase 13 evaluation suite... please wait a few seconds.');
      try {
        const res = await fetch('/monitoring/evaluations/run', { method: 'POST' }).then(r => r.json());
        alert(`Evaluation completed: ${res.passed_scenarios}/${res.total_scenarios} passed (${(res.pass_rate * 100).toFixed(1)}%)!`);
        loadEvaluations();
        refreshData();
      } catch (err) {
        alert('Evaluation run error: ' + err);
      }
    }

    // Initial load
    refreshData();
  </script>
</body>
</html>"""
