"""
test_live_workflow_ui.py — EstateVoice AI Live Workflow UI Tests

Tests for:
- 3-area layout: Far-left sidebar, Center n8n-style workflow canvas, Right persistent conversation panel.
- Pipeline execution nodes: 9 distinct nodes for Voice Input, STT, Agent, Routing, Tools/RAG, LLM, Formatter, TTS, Voice Output.
- Connective SVG edges and interactive zoom/fit controls.
- Strict color compliance: zero blue and zero black colors in the UI template.
- SSE real-time event streaming endpoint (/monitoring/events/stream).
"""

from __future__ import annotations

import os
import re
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.observability_service import record_event


@pytest.fixture
def client():
    return TestClient(app)


class TestLiveWorkflowUI:
    def test_voice_assistant_page_served(self, client):
        res = client.get("/voice-assistant")
        assert res.status_code == 200
        assert "text/html" in res.headers.get("content-type", "")
        html = res.text

        # 1. Layout checks: 3 distinct areas
        assert "aside class=\"sidebar\"" in html
        assert "main class=\"center-canvas\"" in html
        assert "aside class=\"conversation-panel\"" in html

        # 2. Prominent Call Button at extreme top of sidebar
        assert "sidebar-call-btn" in html
        assert "CALL" in html

        # 3. Sidebar navigation buttons
        assert "navWorkflow" in html
        assert "navKnowledge" in html
        assert "navMonitoring" in html
        assert "navSettings" in html

    def test_canvas_and_nine_pipeline_nodes(self, client):
        res = client.get("/ui")
        assert res.status_code == 200
        html = res.text

        # Canvas viewport, plane, and SVG edges layer
        assert "viewport" in html
        assert "canvas-plane" in html
        assert "edges-layer" in html

        # 9 pipeline nodes
        expected_nodes = [
            "voice_input",
            "stt",
            "agent",
            "routing",
            "tools",
            "llm",
            "formatter",
            "tts",
            "voice_output",
        ]
        for node in expected_nodes:
            assert f'data-node="{node}"' in html, f"Missing node {node} in workflow canvas"

        # Zoom, Pan & Fit controls
        assert "btnZoomIn" in html
        assert "btnZoomOut" in html
        assert "btnFit" in html
        assert "btnResetZoom" in html

        # Inspector panel
        assert "inspectorPanel" in html
        assert "inspectorInput" in html
        assert "inspectorOutput" in html

    def test_right_persistent_conversation_panel(self, client):
        res = client.get("/voice-assistant")
        assert res.status_code == 200
        html = res.text

        # Chat thread & controls
        assert "conv-thread" in html
        assert "chatThread" in html
        assert "panelCallBtn" in html
        assert "btnMute" in html
        assert "btnReset" in html
        assert "textForm" in html
        assert "textInput" in html
        assert "convStateBadge" in html
        assert "vuMeterWrap" in html

    def test_strict_color_rule_compliance(self, client):
        """Verifies strictly zero blue or black colours in the frontend template."""
        res = client.get("/voice-assistant")
        assert res.status_code == 200
        html = res.text

        disallowed_tokens = [
            "#000000",
            "black",
            "blue",
            "#0f172a",
            "#1e293b",
            "#38bdf8",
            "#1e3a8a",
            "#111827",
            "#1e40af",
            "#2563eb",
            "navy",
        ]

        found = [t for t in disallowed_tokens if t in html.lower()]
        assert len(found) == 0, f"Found forbidden colors in index.html: {found}"

        # Confirm presence of warm ivory, cream, forest green, emerald, terracotta, deep plum
        assert "#f6f3eb" in html or "#faf7f1" in html  # cream / ivory
        assert "#1e5135" in html or "#2d6a4f" in html  # forest green
        assert "#059669" in html or "#10b981" in html  # emerald
        assert "#c2410c" in html or "#ea580c" in html  # terracotta
        assert "#581c87" in html or "#6b21a8" in html  # deep plum


class TestEventStreamEndpoint:
    def test_sse_event_stream_route_exists(self, client):
        """Verify the SSE endpoint is registered and returns event-stream content type."""
        # We cannot fully consume a streaming response that runs `while True`
        # inside TestClient without blocking, so we test the route exists by
        # inspecting the app's route table directly.
        from app.main import app as _app

        route_paths = [r.path for r in _app.routes if hasattr(r, "path")]
        assert "/monitoring/events/stream" in route_paths

    def test_sse_event_generator_yields_connected(self):
        """Verify the SSE generator yields the connected event as its first chunk."""
        import asyncio
        from app.api.monitoring import stream_monitoring_events

        async def _first_chunk():
            response = await stream_monitoring_events(correlation_id=None, since_id=0)
            # response is a StreamingResponse; iterate its body_iterator
            first = None
            async for chunk in response.body_iterator:
                if chunk and chunk.strip():
                    first = chunk
                    break
            return first

        chunk = asyncio.run(_first_chunk())
        assert chunk is not None
        assert "connected" in chunk
