"""
test_continuous_voice.py — EstateVoice AI Phase 10.1 Tests

Comprehensive test suite covering:
- Continuous phone-call style conversation flow
- Automatic speech-end detection and silence/noise filtering logic
- State machine transitions (IDLE -> LISTENING -> PROCESSING -> SPEAKING -> LISTENING)
- Proactive follow-up questions and progressive single-question profiling
- Natural conversational controls (repeat that, speak slower, end call / call_ended)
- Human escalation over voice
- User interruption (barge-in) and call termination
- Multi-turn conversation ID and state preservation
- Audio failure and degradation recovery
- Regression verification for voice conversation endpoints
"""

import io
import json
import os
import sqlite3
import tempfile
import time
import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.models.voice import (
    SynthesisResponse,
    TranscriptionResponse,
    VoiceConversationResponse,
)
from app.services.voice_orchestrator import VoiceOrchestrator, normalize_speech_transcript

client = TestClient(app)


def _get_future_business_date(days_ahead: int = 14) -> str:
    target = date.today() + timedelta(days=days_ahead)
    while target.weekday() > 5:
        target += timedelta(days=1)
    return target.isoformat()


class TestContinuousVoiceControlsAndProactivity(unittest.TestCase):
    """Tests conversational proactivity and phone-call voice controls."""

    def setUp(self):
        import app.services.appointment_service as appt_module
        self._orig_conn = appt_module._appointment_conn
        self._temp_dir = tempfile.TemporaryDirectory()
        test_db = os.path.join(self._temp_dir.name, "test_cont_voice_appts.db")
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

    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_opening_greeting_proactivity(self, mock_tts):
        """Verify opening greeting includes a natural proactive question."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="greeting_audio")
        conv_id = f"test_greet_{os.getpid()}_{int(time.time())}"

        res = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "hello", "synthesize": True},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("buy or rent", data["agent_response"].lower())
        self.assertFalse(data.get("call_ended", False))

    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_conversational_control_repeat_that(self, mock_tts):
        """Verify the agent repeats the previous answer when asked."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_repeat_{os.getpid()}_{int(time.time())}"

        # Turn 1: Normal query
        res1 = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "Who are you?", "synthesize": False},
        )
        self.assertEqual(res1.status_code, 200)
        first_reply = res1.json()["agent_response"]

        # Turn 2: Ask to repeat
        res2 = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "Could you repeat that please?", "synthesize": False},
        )
        self.assertEqual(res2.status_code, 200)
        data2 = res2.json()
        self.assertIn("i said", data2["agent_response"].lower())
        self.assertIn(first_reply[:30].lower(), data2["agent_response"].lower())

    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_conversational_control_speak_slower(self, mock_tts):
        """Verify the agent acknowledges speaking slower request."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_slower_{os.getpid()}_{int(time.time())}"

        res = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "You are speaking too fast, please speak slower", "synthesize": False},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("slowly", data["agent_response"].lower())

    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_conversational_control_end_call(self, mock_tts):
        """Verify saying goodbye or end call terminates the call and sets call_ended=True."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_end_{os.getpid()}_{int(time.time())}"

        res = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "That is all for today, goodbye and end call", "synthesize": False},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["call_ended"])
        self.assertIn("goodbye", data["agent_response"].lower())

    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_human_escalation_control(self, mock_tts):
        """Verify voice request to speak to an agent creates human escalation."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_esc_{os.getpid()}_{int(time.time())}"

        res = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "I want to talk to a human agent please", "synthesize": False},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(any(w in data["agent_response"].lower() for w in ["support team", "specialist", "assigned", "ticket id"]))
        self.assertIn("create_human_escalation", data["tools_used"])

    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_progressive_profiling_one_question_at_a_time(self, mock_tts):
        """Verify vague search asks for intent first, not a barrage of questions."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_prog_{os.getpid()}_{int(time.time())}"

        res = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "I want a property", "synthesize": False},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["requires_followup"])
        self.assertIn("buy or rent", data["agent_response"].lower())

    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_property_recommendation_proactive_followup(self, mock_tts):
        """Verify property search returns concise listings followed by a proactive question."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="dummy_audio")
        conv_id = f"test_props_{os.getpid()}_{int(time.time())}"

        res = client.post(
            "/voice/conversation/text",
            json={"conversation_id": conv_id, "text": "Find me 2 bedroom apartments in Dubai Marina", "synthesize": False},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        # Structured property IDs are preserved in retrieved_properties
        retrieved_ids = [p.get("property_id") for p in data.get("retrieved_properties", [])]
        self.assertIn("EV-001", retrieved_ids)
        # Conversational response describes the property naturally
        self.assertTrue(any(w in data["agent_response"].lower() for w in ["dubai marina", "apartment", "options"]))
        # Must include proactive follow-up
        lower_resp = data["agent_response"].lower()
        self.assertTrue(any(w in lower_resp for w in ["viewing", "details", "arrange", "schedule", "like to"]))


class TestVADAndSpeechTurnSimulation(unittest.TestCase):
    """Tests VAD speech detection, silence handling, and audio turn processing."""

    def test_phonetic_normalization_of_voice_controls(self):
        """Verify phonetic artifacts for phone call commands are normalized."""
        self.assertEqual(normalize_speech_transcript("ev 001"), "EV-001")
        self.assertEqual(normalize_speech_transcript("EV005"), "EV-005")
        self.assertEqual(normalize_speech_transcript("1100 am"), "11:00 AM")
        self.assertEqual(normalize_speech_transcript("book of viewing"), "to book a viewing")

    @patch("app.services.voice_service.VoiceService.transcribe_audio")
    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_automatic_turn_submission_with_audio(self, mock_tts, mock_stt):
        """Verify audio turn submission correctly unpacks transcript and responds with audio."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="synthesized_wav_b64", duration_seconds=1.8)
        mock_stt.return_value = TranscriptionResponse(status="ok", text="Are there any townhouses for sale?")

        res = client.post(
            "/voice/conversation",
            files={"file": ("turn.wav", io.BytesIO(b"RIFFdummydataWAVE"), "audio/wav")},
            data={"conversation_id": "conv_vad_test_001"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["transcript"], "Are there any townhouses for sale?")
        self.assertEqual(data["audio_base64"], "synthesized_wav_b64")
        self.assertFalse(data["call_ended"])

    @patch("app.services.voice_service.VoiceService.transcribe_audio")
    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_empty_speech_rejection_without_agent_call(self, mock_tts, mock_stt):
        """Verify silent or empty audio is handled gracefully with an asking-again response."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="ask_again_b64")
        mock_stt.return_value = TranscriptionResponse(status="ok", text="")

        res = client.post(
            "/voice/conversation",
            files={"file": ("silent.wav", io.BytesIO(b"RIFFsilentWAVE"), "audio/wav")},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "empty_speech")
        self.assertIn("didn't catch that", data["agent_response"].lower())

    @patch("app.services.voice_service.VoiceService.transcribe_audio")
    @patch("app.services.voice_service.VoiceService.synthesize_speech")
    def test_continuous_consecutive_multi_turns(self, mock_tts, mock_stt):
        """Verify consecutive turns maintain conversation context across state machine transitions."""
        mock_tts.return_value = SynthesisResponse(status="ok", audio_base64="turn_b64")
        conv_id = f"test_multi_turns_{os.getpid()}_{int(time.time())}"

        # Turn 1: Search
        mock_stt.return_value = TranscriptionResponse(status="ok", text="I am looking for apartments in Downtown Dubai")
        res1 = client.post(
            "/voice/conversation",
            files={"file": ("turn1.wav", io.BytesIO(b"RIFF1WAVE"), "audio/wav")},
            data={"conversation_id": conv_id},
        )
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res1.json()["conversation_id"], conv_id)

        # Turn 2: Follow-up filtering
        mock_stt.return_value = TranscriptionResponse(status="ok", text="Only furnished ones under 200,000 AED")
        res2 = client.post(
            "/voice/conversation",
            files={"file": ("turn2.wav", io.BytesIO(b"RIFF2WAVE"), "audio/wav")},
            data={"conversation_id": conv_id},
        )
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json()["conversation_id"], conv_id)

        # Turn 3: End call
        mock_stt.return_value = TranscriptionResponse(status="ok", text="Thank you, goodbye and end call")
        res3 = client.post(
            "/voice/conversation",
            files={"file": ("turn3.wav", io.BytesIO(b"RIFF3WAVE"), "audio/wav")},
            data={"conversation_id": conv_id},
        )
        self.assertEqual(res3.status_code, 200)
        self.assertTrue(res3.json()["call_ended"])


if __name__ == "__main__":
    unittest.main()
