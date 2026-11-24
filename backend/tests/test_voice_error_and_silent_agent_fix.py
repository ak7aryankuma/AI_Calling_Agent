"""
test_voice_error_and_silent_agent_fix.py — EstateVoice AI Voice Error & Silent Agent Fix Tests

Validates:
1. STT -> agent text response
2. agent response -> speech formatting
3. speech formatting -> TTS
4. valid WAV generation
5. full /voice/conversation response
6. TTS failure handling (graceful error capture, structured logging)
7. empty/invalid TTS output rejection
8. browser-compatible audio response (base64-encoded 16-bit mono WAV)
9. normal property-search voice turn
10. multi-turn voice conversation
"""

import io
import os
import tempfile
import wave
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.tts_service import TTSService, get_tts_service
from app.services.voice_formatter import format_speech_for_tts, format_spoken_response
from app.services.voice_orchestrator import get_voice_orchestrator


@pytest.fixture
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. STT -> Agent Text Response
# ---------------------------------------------------------------------------

def test_stt_to_agent_text_response():
    orchestrator = get_voice_orchestrator()
    res = orchestrator.process_voice_turn(
        text_input="Hello, I am looking for an apartment in Dubai",
        conversation_id="test_stt_to_agent_1",
        synthesize_audio=False,
    )
    assert res.status == "ok"
    assert res.agent_response != ""
    assert "error" not in res.intent.lower()
    assert "I apologize, but I encountered an error" not in res.agent_response


# ---------------------------------------------------------------------------
# 2. Agent Response -> Speech Formatting
# ---------------------------------------------------------------------------

def test_agent_response_to_speech_formatting():
    raw_response = (
        "Property EV-001: 2BR apartment in Dubai Marina for rent at AED 110,000/year at 09:30. "
        "Certainly! According to our database, this is available."
    )
    spoken = format_speech_for_tts(raw_response)
    assert "EV-001" not in spoken
    assert "AED" not in spoken
    assert "110,000 dirhams per year" in spoken
    assert "two-bedroom" in spoken.lower()
    assert "9:30 AM" in spoken
    assert "Certainly!" not in spoken
    assert "database" not in spoken.lower()


# ---------------------------------------------------------------------------
# 3. Speech Formatting -> TTS
# ---------------------------------------------------------------------------

def test_speech_formatting_to_tts():
    tts = get_tts_service()
    raw_text = "Two-bedroom apartment in Dubai Marina for 110,000 dirhams per year."
    res = tts.synthesize(raw_text, return_base64=True)
    assert res.status == "ok"
    assert res.audio_path is not None
    assert os.path.exists(res.audio_path)
    assert res.duration_seconds > 0.5
    assert res.audio_base64 is not None
    assert len(res.audio_base64) > 1000


# ---------------------------------------------------------------------------
# 4. Valid WAV Generation
# ---------------------------------------------------------------------------

def test_valid_wav_generation():
    tts = get_tts_service()
    out_wav = tempfile.mktemp(suffix=".wav")
    try:
        res = tts.synthesize("Hello, I can help you find a property.", output_path=out_wav)
        assert res.status == "ok"
        assert os.path.exists(out_wav)
        assert os.path.getsize(out_wav) > 1000

        with wave.open(out_wav, "rb") as wf:
            assert wf.getnchannels() == 1  # Mono
            assert wf.getsampwidth() == 2  # 16-bit PCM
            assert wf.getframerate() == 16000
            assert wf.getnframes() > 0
    finally:
        if os.path.exists(out_wav):
            os.remove(out_wav)


# ---------------------------------------------------------------------------
# 5. Full /voice/conversation Response
# ---------------------------------------------------------------------------

def test_full_voice_conversation_endpoint(client: TestClient):
    payload = {
        "conversation_id": "test_full_voice_conv_endpoint",
        "text": "Hello, what properties do you have?",
        "synthesize": True,
    }
    res = client.post("/voice/conversation/text", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert len(data["agent_response"]) > 0
    assert len(data["spoken_response"]) > 0
    assert data["audio_base64"] is not None
    assert data["duration_seconds"] > 0.0
    assert data["audio_format"] == "audio/wav"


# ---------------------------------------------------------------------------
# 6. TTS Failure Handling
# ---------------------------------------------------------------------------

def test_tts_failure_handling_with_invalid_model_path():
    bad_tts = TTSService(model_path="nonexistent/fake/model.onnx")
    res = bad_tts.synthesize("This will fail to find model.")
    assert res.status == "error"
    assert "not found" in res.error.lower() or "failed" in res.error.lower()


# ---------------------------------------------------------------------------
# 7. Empty / Invalid TTS Output Rejection
# ---------------------------------------------------------------------------

def test_empty_or_invalid_tts_output():
    tts = get_tts_service()
    res_empty = tts.synthesize("")
    assert res_empty.status == "error"
    assert "empty" in res_empty.error.lower()

    res_spaces = tts.synthesize("     ")
    assert res_spaces.status == "error"
    assert "empty" in res_spaces.error.lower()


# ---------------------------------------------------------------------------
# 8. Browser-Compatible Audio Response (Base64 WAV)
# ---------------------------------------------------------------------------

def test_browser_compatible_audio_response(client: TestClient):
    res = client.post("/voice/synthesize", json={"text": "Hello, I can help you find a property."})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["audio_base64"] is not None
    # Must be valid base64 representation of a WAV file (starts with RIFF header 'UklGR' in base64)
    assert data["audio_base64"].startswith("UklGR")
    assert data["sample_rate"] == 16000
    assert data["channels"] == 1


# ---------------------------------------------------------------------------
# 9. Normal Property-Search Voice Turn
# ---------------------------------------------------------------------------

def test_normal_property_search_voice_turn():
    orchestrator = get_voice_orchestrator()
    res = orchestrator.process_voice_turn(
        text_input="Show me two bedroom apartments in Dubai Marina",
        conversation_id="test_normal_prop_search_turn",
        synthesize_audio=True,
    )
    assert res.status == "ok"
    assert "Property EV-" not in res.spoken_response
    assert "two-bedroom" in res.spoken_response.lower()
    assert res.audio_base64 is not None
    assert res.duration_seconds > 0.0


# ---------------------------------------------------------------------------
# 10. Multi-Turn Voice Conversation
# ---------------------------------------------------------------------------

def test_multi_turn_voice_conversation():
    orchestrator = get_voice_orchestrator()
    conv_id = "test_multi_turn_voice_conv_1"

    # Turn 1: Greeting
    t1 = orchestrator.process_voice_turn(
        text_input="hello",
        conversation_id=conv_id,
        synthesize_audio=True,
    )
    assert t1.status == "ok"
    assert t1.audio_base64 is not None
    assert t1.duration_seconds > 0.0

    # Turn 2: Search inquiry
    t2 = orchestrator.process_voice_turn(
        text_input="I want to rent an apartment in Downtown Dubai under 200,000 AED",
        conversation_id=conv_id,
        synthesize_audio=True,
    )
    assert t2.status == "ok"
    assert t2.audio_base64 is not None
    assert t2.duration_seconds > 0.0

    # Turn 3: Viewing question
    t3 = orchestrator.process_voice_turn(
        text_input="Can I view it tomorrow at 10 AM?",
        conversation_id=conv_id,
        synthesize_audio=True,
    )
    assert t3.status == "ok"
    assert t3.audio_base64 is not None
    assert t3.duration_seconds > 0.0
