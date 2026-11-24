"""
test_voice_agent.py — EstateVoice AI Phase 10 Tests

Tests for the end-to-end voice assistant:
- STT -> Agent -> TTS integration
- Conversation continuity and ID persistence
- Property search & RAG over voice
- Customer lead collection over voice
- Appointment confirmation safeguards (mandatory explicit confirmation)
- Empty speech, corrupted audio, and graceful error handling
- Text fallback API
- Browser UI endpoint serving
"""

import io
import json
import os
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from datetime import date, timedelta
from app.main import app
from app.models.voice import (
    SynthesisResponse,
    TranscriptionResponse,
    VoiceConversationResponse,
)
from app.services.voice_orchestrator import VoiceOrchestrator, get_voice_orchestrator

client = TestClient(app)


def _get_future_business_date(days_ahead: int = 14) -> str:
    target = date.today() + timedelta(days=days_ahead)
    while target.weekday() > 5:
        target += timedelta(days=1)
    return target.isoformat()


class TestVoiceOrchestrationUnit(unittest.TestCase):
    """Unit tests for VoiceOrchestrator logic with mocked engines."""

    def setUp(self):
        self.mock_voice_svc = MagicMock()
        self.mock_stt = MagicMock()
        self.mock_tts = MagicMock()
        self.mock_voice_svc.stt = self.mock_stt
        self.mock_voice_svc.tts = self.mock_tts
        self.mock_stt.model_name = "test-whisper-tiny"
        self.mock_tts.engine_name = "test-piper"
        self.orchestrator = VoiceOrchestrator(voice_service=self.mock_voice_svc)

    @patch("app.agents.graph.run_agent_turn")
    def test_complete_voice_turn_success(self, mock_run_agent):
        # 1. Setup mocks
        self.mock_voice_svc.transcribe_audio.return_value = TranscriptionResponse(
            status="ok",
            text="Are there 2-bedroom apartments in Dubai Marina?",
            language="en",
            duration_seconds=2.5,
        )
        mock_run_agent.return_value = {
            "conversation_id": "test_conv_1",
            "message": "Are there 2-bedroom apartments in Dubai Marina?",
            "response": "Yes, we have luxury 2-bedroom apartments available in Dubai Marina.",
            "intent": "property_search",
            "tools_used": ["search_properties"],
            "retrieved_properties": [{"id": 101, "title": "Marina View"}],
            "requires_followup": False,
        }
        self.mock_voice_svc.synthesize_speech.return_value = SynthesisResponse(
            status="ok",
            text="Yes, we have luxury 2-bedroom apartments available in Dubai Marina.",
            audio_base64="UklGRiQAAABXQVZFZm10IBAAAAABAAEA",
            duration_seconds=3.2,
        )

        # 2. Execute
        res = self.orchestrator.process_voice_turn(
            audio_input="dummy_audio.wav",
            conversation_id="test_conv_1",
            synthesize_audio=True,
        )

        # 3. Assertions
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.conversation_id, "test_conv_1")
        self.assertEqual(res.transcript, "Are there 2-bedroom apartments in Dubai Marina?")
        self.assertIn("Marina", res.agent_response)
        self.assertEqual(res.intent, "property_search")
        self.assertEqual(res.audio_base64, "UklGRiQAAABXQVZFZm10IBAAAAABAAEA")
        self.assertEqual(len(res.retrieved_properties), 1)
        self.assertIn("stt_seconds", res.processing_metadata)
        self.assertIn("agent_seconds", res.processing_metadata)
        self.assertIn("tts_seconds", res.processing_metadata)

    @patch("app.agents.graph.run_agent_turn")
    def test_conversation_id_generation_when_omitted(self, mock_run_agent):
        self.mock_voice_svc.transcribe_audio.return_value = TranscriptionResponse(
            status="ok",
            text="Hello",
        )
        mock_run_agent.return_value = {
            "conversation_id": "auto_id",
            "response": "Hello! How can I help you?",
            "intent": "general",
            "tools_used": [],
        }
        self.mock_voice_svc.synthesize_speech.return_value = SynthesisResponse(status="ok")

        res = self.orchestrator.process_voice_turn(audio_input="dummy.wav", conversation_id=None)
        self.assertTrue(res.conversation_id.startswith("conv_"))

    def test_empty_speech_returns_graceful_prompt(self):
        self.mock_voice_svc.transcribe_audio.return_value = TranscriptionResponse(
            status="ok",
            text="",  # silent / no speech detected
        )
        self.mock_voice_svc.synthesize_speech.return_value = SynthesisResponse(
            status="ok",
            audio_base64="dummy_b64",
            duration_seconds=1.5,
        )

        res = self.orchestrator.process_voice_turn(audio_input="silent.wav")
        self.assertEqual(res.status, "empty_speech")
        self.assertIn("didn't catch that", res.agent_response)
        self.assertTrue(res.requires_followup)

    def test_stt_failure_handled_gracefully(self):
        self.mock_voice_svc.transcribe_audio.return_value = TranscriptionResponse(
            status="error",
            text="",
            error="Decoder crashed",
        )
        self.mock_voice_svc.synthesize_speech.return_value = SynthesisResponse(status="ok")

        res = self.orchestrator.process_voice_turn(audio_input="corrupt.wav")
        self.assertEqual(res.status, "error")
        self.assertIn("Decoder crashed", res.error)
        self.assertIn("issue processing your audio", res.agent_response)

    @patch("app.agents.graph.run_agent_turn")
    def test_tts_failure_preserves_text_reply(self, mock_run_agent):
        self.mock_voice_svc.transcribe_audio.return_value = TranscriptionResponse(
            status="ok",
            text="Tell me about renting",
        )
        mock_run_agent.return_value = {
            "conversation_id": "conv_tts_fail",
            "response": "Renting in Dubai requires an Emirates ID and passport.",
            "intent": "rag_query",
        }
        self.mock_voice_svc.synthesize_speech.return_value = SynthesisResponse(
            status="error",
            error="Piper model not found",
        )

        res = self.orchestrator.process_voice_turn(audio_input="audio.wav", conversation_id="conv_tts_fail")
        self.assertEqual(res.status, "tts_error")
        self.assertIn("Emirates ID", res.agent_response)
        self.assertIsNone(res.audio_base64)

    @patch("app.agents.graph.run_agent_turn")
    def test_text_fallback_turn(self, mock_run_agent):
        mock_run_agent.return_value = {
            "conversation_id": "conv_text_1",
            "response": "We have 3 villas in Palm Jumeirah.",
            "intent": "property_search",
        }
        self.mock_voice_svc.synthesize_speech.return_value = SynthesisResponse(
            status="ok",
            audio_base64="audio_for_text",
        )

        res = self.orchestrator.process_voice_turn(
            text_input="Show me villas in Palm Jumeirah",
            conversation_id="conv_text_1",
            synthesize_audio=True,
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.transcript, "Show me villas in Palm Jumeirah")
        self.assertEqual(res.audio_base64, "audio_for_text")
        self.mock_voice_svc.transcribe_audio.assert_not_called()


class TestVoiceAgentAPI(unittest.TestCase):
    """Integration tests for FastAPI endpoints: /voice/conversation and /ui."""

    @patch("app.api.voice.get_voice_orchestrator")
    def test_api_voice_conversation_audio_upload(self, mock_get_orch):
        mock_orch = MagicMock()
        mock_get_orch.return_value = mock_orch
        mock_orch.process_voice_turn.return_value = VoiceConversationResponse(
            status="ok",
            conversation_id="test_api_conv",
            transcript="Show apartments in Downtown",
            agent_response="Here are downtown apartments.",
            intent="property_search",
            audio_base64="ZHVtbXlhdWRpbw==",
        )

        fake_wav = io.BytesIO(b"RIFF....WAVEfmt ....data....")
        response = client.post(
            "/voice/conversation",
            files={"file": ("speech.wav", fake_wav, "audio/wav")},
            data={"conversation_id": "test_api_conv", "synthesize": "true"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["conversation_id"], "test_api_conv")
        self.assertEqual(data["transcript"], "Show apartments in Downtown")
        self.assertEqual(data["audio_base64"], "ZHVtbXlhdWRpbw==")

    def test_api_voice_conversation_unsupported_format(self):
        bad_file = io.BytesIO(b"malicious executable or text")
        response = client.post(
            "/voice/conversation",
            files={"file": ("malicious.exe", bad_file, "application/octet-stream")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unsupported audio format", response.json()["detail"])

    def test_api_voice_conversation_empty_file(self):
        empty_file = io.BytesIO(b"")
        response = client.post(
            "/voice/conversation",
            files={"file": ("empty.wav", empty_file, "audio/wav")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("empty", response.json()["detail"])

    def test_api_voice_conversation_missing_all_inputs(self):
        response = client.post("/voice/conversation", data={})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Either an audio file or text input must be provided", response.json()["detail"])

    @patch("app.api.voice.get_voice_orchestrator")
    def test_api_voice_conversation_text_form_fallback(self, mock_get_orch):
        mock_orch = MagicMock()
        mock_get_orch.return_value = mock_orch
        mock_orch.process_voice_turn.return_value = VoiceConversationResponse(
            status="ok",
            conversation_id="conv_fallback_1",
            transcript="Hello via text",
            agent_response="Hello there!",
            intent="general",
        )

        response = client.post(
            "/voice/conversation",
            data={"text": "Hello via text", "conversation_id": "conv_fallback_1"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["transcript"], "Hello via text")

    @patch("app.api.voice.get_voice_orchestrator")
    def test_api_voice_conversation_text_json_endpoint(self, mock_get_orch):
        mock_orch = MagicMock()
        mock_get_orch.return_value = mock_orch
        mock_orch.process_voice_turn.return_value = VoiceConversationResponse(
            status="ok",
            conversation_id="conv_json_text",
            transcript="What is the deposit?",
            agent_response="Standard deposit is 5%.",
            intent="rag_query",
        )

        response = client.post(
            "/voice/conversation/text",
            json={"text": "What is the deposit?", "conversation_id": "conv_json_text"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["agent_response"], "Standard deposit is 5%.")

    def test_ui_endpoints_serve_html(self):
        res1 = client.get("/ui")
        self.assertEqual(res1.status_code, 200)
        self.assertIn("text/html", res1.headers["content-type"])
        self.assertIn("EstateVoice AI", res1.text)
        self.assertIn("navigator.mediaDevices.getUserMedia", res1.text)

        res2 = client.get("/voice-assistant")
        self.assertEqual(res2.status_code, 200)
        self.assertIn("text/html", res2.headers["content-type"])


class TestVoiceAgentConversationalSafeguards(unittest.TestCase):
    """End-to-end integration tests through actual LangGraph state machine."""

    def setUp(self):
        import app.services.appointment_service as appt_module
        self._orig_conn = appt_module._appointment_conn
        self._temp_dir = tempfile.TemporaryDirectory()
        test_db = os.path.join(self._temp_dir.name, "test_voice_appts.db")
        conn = sqlite3.connect(test_db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        appt_module._appointment_conn = conn
        appt_module.init_appointment_db()

    def tearDown(self):
        import app.services.appointment_service as appt_module
        if appt_module._appointment_conn is not None:
            appt_module._appointment_conn.close()
        appt_module._appointment_conn = self._orig_conn
        self._temp_dir.cleanup()

    @patch("app.services.voice_service.VoiceService.transcribe_audio")
    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_voice_appointment_declined_flow(self, mock_tts, mock_stt):
        """
        Verify that saying no / declining during voice booking prevents confirmation.
        """
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_voice_decline_{os.getpid()}_{int(time.time())}"

        future_d = _get_future_business_date(75)
        # Turn 1: Request viewing
        mock_stt.return_value = TranscriptionResponse(
            status="ok",
            text=f"I want to book a viewing for EV-002 on {future_d} at 14:00",
        )
        res1 = client.post(
            "/voice/conversation",
            files={"file": ("view.wav", io.BytesIO(b"RIFF....WAVE"), "audio/wav")},
            data={"conversation_id": conv_id},
        )
        self.assertEqual(res1.status_code, 200)
        d1 = res1.json()
        self.assertIn("confirm", d1["agent_response"].lower())

        # Turn 2: Decline ("No, cancel that")
        mock_stt.return_value = TranscriptionResponse(
            status="ok",
            text="No, cancel that",
        )
        res2 = client.post(
            "/voice/conversation",
            files={"file": ("decline.wav", io.BytesIO(b"RIFF....WAVE"), "audio/wav")},
            data={"conversation_id": conv_id},
        )
        self.assertEqual(res2.status_code, 200)
        d2 = res2.json()
        self.assertIn("not been booked", d2["agent_response"].lower())
        self.assertNotIn("confirmed and scheduled", d2["agent_response"].lower())

    @patch("app.services.voice_service.VoiceService.transcribe_audio")
    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_voice_appointment_confirmation_flow(self, mock_tts, mock_stt):
        """
        Verify that saying yes / confirm during voice booking confirms the viewing and generates an email.
        """
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_voice_confirm_{os.getpid()}_{int(time.time())}"

        future_d = _get_future_business_date(85)
        # Turn 1: Request viewing
        mock_stt.return_value = TranscriptionResponse(
            status="ok",
            text=f"I want to book a viewing for EV-003 on {future_d} at 14:00",
        )
        res1 = client.post(
            "/voice/conversation",
            files={"file": ("view.wav", io.BytesIO(b"RIFF....WAVE"), "audio/wav")},
            data={"conversation_id": conv_id},
        )
        self.assertEqual(res1.status_code, 200)
        d1 = res1.json()
        self.assertIn("confirm", d1["agent_response"].lower())

        # Turn 2: Confirm ("Yes, please confirm")
        mock_stt.return_value = TranscriptionResponse(
            status="ok",
            text="Yes, please confirm",
        )
        res2 = client.post(
            "/voice/conversation",
            files={"file": ("confirm.wav", io.BytesIO(b"RIFF....WAVE"), "audio/wav")},
            data={"conversation_id": conv_id},
        )
        self.assertEqual(res2.status_code, 200)
        d2 = res2.json()
        self.assertIn("confirmed", d2["agent_response"].lower())
        self.assertIn("confirmation email", d2["agent_response"].lower())


if __name__ == "__main__":
    unittest.main()
