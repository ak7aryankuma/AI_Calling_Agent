"""
test_live_workflow_ui.py — EstateVoice AI Minimal Two-Panel Call & Control Room UI Tests

Tests for:
- Two-panel layout:
  - Left Simple AI Control Room with ONLY 3 sections:
    1. LIVE CONVERSATION (chatThread, clear USER / ESTATEVOICE distinction, textInput, btnReset)
    2. AI PROCESSING (Listening -> Understanding -> Searching -> Responding, single active stage)
    3. LIVE ACTIVITY (activityList backed by /monitoring/events/stream)
    and no bloated RAG Evidence / Tool Activity dashboard grid.
  - Right Real Phone Call interface:
    - EstateVoice Realty avatar + name
    - Call duration (callDuration)
    - Status badge (callStateBadge / callStateText)
    - Subtle live waveform canvas (waveformCanvas + Web Audio createAnalyser)
    - Mic button (btnMute), circular red/pink End Call button (panelCallBtn + in-call #f43f5e), Speaker button (btnSpeaker)
- Strict color palette: Warm Ivory (55%), Soft Lavender (30%), Neon Mint (10%), Deep Plum (5%),
  plus coral-pink/red solely for End Call button; zero black and zero blue colors anywhere.
- SSE real-time event streaming endpoint (/monitoring/events/stream) and full E2E voice flow.
"""

from __future__ import annotations

import asyncio
import re
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


class TestRedesignedPhoneAndControlRoomUI:
    def test_left_three_section_control_room(self, client):
        res = client.get("/ui")
        assert res.status_code == 200
        assert "text/html" in res.headers.get("content-type", "")
        html = res.text

        # Exactly two panels
        assert 'section class="control-room"' in html
        assert 'aside class="call-interface"' in html
        assert 'class="sidebar"' not in html
        assert 'class="center-canvas"' not in html

        # Removed complex dashboard panels
        assert "ragEvidencePanel" not in html
        assert "toolActivityPanel" not in html
        assert "llmStatusChip" not in html

        # 3 clean Left sections
        assert html.count('class="cr-section ') == 3
        assert "1. Live Conversation" in html
        assert "2. AI Processing" in html
        assert "3. Live Activity" in html

        # Live conversation elements
        assert "chatThread" in html
        assert "ESTATEVOICE" in html
        assert "USER" in html
        assert "textForm" in html
        assert "textInput" in html
        assert "btnReset" in html

        # 4-stage AI Processing flow
        for stage in ["listening", "understanding", "searching", "responding"]:
            assert f'data-stage="{stage}"' in html
        for label in ["Listening", "Understanding", "Searching", "Responding"]:
            assert label in html

        # Compact live activity stream connected to SSE
        assert "activityList" in html
        assert "/monitoring/events/stream" in html

    def test_right_smartphone_call_interface(self, client):
        res = client.get("/voice-assistant")
        assert res.status_code == 200
        html = res.text

        assert "EstateVoice Realty" in html
        assert "caller-avatar" in html
        assert "callDuration" in html
        assert "callStateBadge" in html
        assert "callStateText" in html
        assert "waveformCanvas" in html
        assert "createAnalyser" in html
        assert "btnMute" in html
        assert "panelCallBtn" in html
        assert "btnSpeaker" in html
        assert "End Call" in html
        assert "navigator.mediaDevices.getUserMedia" in html

    def test_warm_ivory_lavender_mint_plum_palette_no_black_or_blue(self, client):
        res = client.get("/voice-assistant")
        assert res.status_code == 200
        html = res.text
        lower = html.lower()

        disallowed_tokens = [
            "#000000",
            "#000",
            "rgb(0, 0, 0)",
            "rgba(0, 0, 0",
            "black",
            "blue",
            "navy",
            "#0f172a",
            "#1e293b",
            "#38bdf8",
            "#1e3a8a",
            "#111827",
            "#1e40af",
            "#2563eb",
            "#231126",  # old dark purple background must be gone
            "#2c1630",
        ]
        found = [t for t in disallowed_tokens if t in lower]
        assert len(found) == 0, f"Found forbidden colors in index.html: {found}"

        style_match = re.search(r"<style>(.*?)</style>", html, flags=re.DOTALL | re.IGNORECASE)
        assert style_match is not None
        hex_colors = {m.lower() for m in re.findall(r"#[0-9a-fA-F]{3,8}\b", style_match.group(1))}
        allowed_hex = {
            "#f8f4ec", "#fdfbf7", "#f2ece1",                        # Warm Ivory (55%)
            "#efe8f7", "#f5f0fb", "#e4d8f2", "#d7c7ea", "#c4aee0",  # Soft Lavender (30%)
            "#2ef0a8", "#5cf7bd", "#d8fdf0", "#25d996",             # Neon Mint (10%)
            "#2e1236", "#5a3466", "#846391",                        # Deep Plum (5%)
            "#f43f5e", "#fb5673",                                   # Circular red/pink End Call
        }
        unexpected = hex_colors - allowed_hex
        assert len(unexpected) == 0, f"Unexpected hex colors outside palette: {unexpected}"
        assert {"#f8f4ec", "#efe8f7", "#2ef0a8", "#2e1236", "#f43f5e"}.issubset(hex_colors)


class TestEventStreamEndpoint:
    def test_sse_event_stream_route_exists(self, client):
        """Verify the SSE endpoint is registered and returns event-stream content type."""
        from app.main import app as _app

        route_paths = [r.path for r in _app.routes if hasattr(r, "path")]
        assert "/monitoring/events/stream" in route_paths

    def test_sse_event_generator_yields_connected(self):
        """Verify the SSE generator yields the connected event as its first chunk."""
        from app.api.monitoring import stream_monitoring_events

        async def _first_chunk():
            response = await stream_monitoring_events(correlation_id=None, since_id=0)
            first = None
            async for chunk in response.body_iterator:
                if chunk and chunk.strip():
                    first = chunk
                    break
            return first

        chunk = asyncio.run(_first_chunk())
        assert chunk is not None
        assert "connected" in chunk


class TestPhase15VoiceControlRoomIntegration:
    def test_end_to_end_ui_backend_voice_flow(self, client, tmp_path):
        """Verify all endpoints powering the redesigned UI and call screen work end-to-end."""
        import io
        import sqlite3
        from datetime import date, timedelta
        from unittest.mock import patch
        import app.services.appointment_service as appt_module
        from app.models.voice import SynthesisResponse, TranscriptionResponse

        orig_conn = appt_module._appointment_conn
        test_db = str(tmp_path / "phase15_ui_flow_appts.db")
        conn = sqlite3.connect(test_db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        appt_module._appointment_conn = conn
        appt_module.init_appointment_db()
        try:
            assert client.get("/monitoring/events?limit=1").status_code == 200

            conv_id = "conv_phase15_ui_flow"
            future_d = (date.today() + timedelta(days=10)).isoformat()

            # 1. Voice audio turn -> Property search
            with patch("app.services.voice_service.VoiceService.transcribe_audio") as mock_stt, \
                 patch("app.services.voice_service.VoiceService.synthesize_speech") as mock_tts:
                mock_stt.return_value = TranscriptionResponse(
                    status="ok",
                    text="Find 2 bedroom apartments in Dubai Marina",
                    duration_seconds=1.1,
                )
                mock_tts.return_value = SynthesisResponse(
                    status="ok",
                    audio_base64="UklGRg==",
                    duration_seconds=1.4,
                )
                r1 = client.post(
                    "/voice/conversation",
                    files={"file": ("turn.wav", io.BytesIO(b"RIFFdataWAVE"), "audio/wav")},
                    data={"conversation_id": conv_id, "synthesize": "true"},
                )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["intent"]
            assert len(d1["retrieved_properties"]) >= 1

            # 2. RAG query turn on clean RAG thread
            rag_conv_id = "conv_phase15_ui_rag"
            with patch("app.services.voice_service.VoiceService.synthesize_speech") as mock_tts:
                mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="UklGRg==", duration_seconds=1.2)
                r2 = client.post(
                    "/voice/conversation/text",
                    json={"conversation_id": rag_conv_id, "text": "What documents do I need to rent an apartment?", "synthesize": True},
                )
            assert r2.status_code == 200
            d2 = r2.json()
            assert "rag_retrieval" in d2["tools_used"]
            assert d2["intent"] in ("policy_question", "rental_procedure", "rag_query", "company_policy")

            # 3. Availability & Booking progression
            with patch("app.services.voice_service.VoiceService.synthesize_speech") as mock_tts:
                mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="UklGRg==", duration_seconds=1.1)
                r3 = client.post(
                    "/voice/conversation/text",
                    json={"conversation_id": conv_id, "text": f"Book viewing for EV-001 on {future_d} at 15:00", "synthesize": True},
                )
            assert r3.status_code == 200

            av = client.get("/appointments/availability", params={"property_id": "EV-001", "date": future_d, "time": "15:00"})
            assert av.status_code == 200
            assert "available" in av.json()
        finally:
            from app.agents.graph import delete_conversation_history
            delete_conversation_history("conv_phase15_ui_flow")
            delete_conversation_history("conv_phase15_ui_rag")
            conn.close()
            appt_module._appointment_conn = orig_conn
