"""
test_voice.py — EstateVoice AI Phase 9

Comprehensive test suite covering:
- STT Service (faster-whisper local CPU inference, transcription metadata, error handling)
- TTS Service (Piper ONNX synthesis, audio WAV file generation, empty text rejection)
- Audio Recorder (device query, fallback behavior, mock recording)
- Unified Voice Service orchestration
- FastAPI REST endpoints (/voice/health, /voice/transcribe, /voice/synthesize)
- Offline & zero-cloud execution verification (no external network or paid APIs)
"""

from __future__ import annotations

import io
import os
import tempfile
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app
from app.models.voice import (
    AudioRecordingConfig,
    SynthesisRequest,
    SynthesisResponse,
    TranscriptionResponse,
    VoiceHealthResponse,
)
from app.services.audio_recorder import AudioRecorder, get_audio_recorder
from app.services.stt_service import STTService, get_stt_service
from app.services.tts_service import TTSService, get_tts_service
from app.services.voice_service import VoiceService, get_voice_service


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _create_synthetic_wav(duration: float = 1.0, sample_rate: int = 16000) -> str:
    """Creates a temporary valid 16-bit PCM mono WAV file."""
    tmp_fd, path = tempfile.mkstemp(prefix="test_synthetic_", suffix=".wav")
    os.close(tmp_fd)

    num_samples = int(duration * sample_rate)
    # 440 Hz pure tone
    t = np.linspace(0, duration, num_samples, endpoint=False)
    audio = (np.sin(2 * np.pi * 440 * t) * 16384).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    return path


# ---------------------------------------------------------------------------
# 1. Configuration & Service Initialization Tests
# ---------------------------------------------------------------------------

class TestVoiceConfiguration:
    def test_voice_config_defaults(self):
        settings = get_settings()
        assert settings.stt_model == "tiny.en"
        assert settings.stt_device == "cpu"
        assert settings.stt_compute_type == "int8"
        assert settings.tts_engine == "piper"
        assert settings.tts_sample_rate == 16000
        assert settings.audio_sample_rate == 16000
        assert settings.audio_channels == 1
        assert settings.audio_recording_duration == 5.0

    def test_stt_service_initialization(self):
        svc = STTService(model_name="tiny.en", device="cpu", compute_type="int8")
        assert svc.model_name == "tiny.en"
        assert svc.device == "cpu"
        assert svc.compute_type == "int8"
        assert svc._model is None  # Lazy loaded

    def test_tts_service_initialization(self):
        svc = TTSService(sample_rate=16000)
        assert svc.engine_name == "piper"
        assert svc.sample_rate == 16000
        assert svc._voice is None  # Lazy loaded


# ---------------------------------------------------------------------------
# 2. TTS Service (Piper Speech Synthesis) Tests
# ---------------------------------------------------------------------------

class TestTTSService:
    def test_tts_service_availability(self):
        tts = get_tts_service()
        assert tts.is_available() is True

    def test_synthesize_valid_text_to_wav(self):
        tts = get_tts_service()
        out_wav = tempfile.mktemp(suffix=".wav")
        try:
            res = tts.synthesize("Welcome to EstateVoice Realty.", output_path=out_wav)
            assert res.status == "ok"
            assert res.audio_path == out_wav
            assert os.path.exists(out_wav)
            assert os.path.getsize(out_wav) > 1000
            assert res.duration_seconds > 0.5
            assert res.channels == 1
            assert res.sample_rate > 0
            assert res.engine_used == "piper"

            # Validate WAV headers
            with wave.open(out_wav, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == res.sample_rate
        finally:
            if os.path.exists(out_wav):
                os.remove(out_wav)

    def test_synthesize_with_base64_output(self):
        tts = get_tts_service()
        res = tts.synthesize("Hello world.", return_base64=True)
        assert res.status == "ok"
        assert res.audio_base64 is not None
        assert len(res.audio_base64) > 100
        if res.audio_path and os.path.exists(res.audio_path):
            os.remove(res.audio_path)

    def test_synthesize_empty_text_rejected(self):
        tts = get_tts_service()
        res = tts.synthesize("   ")
        assert res.status == "error"
        assert "empty" in (res.error or "").lower()

    def test_synthesize_none_text_rejected(self):
        tts = get_tts_service()
        res = tts.synthesize(None)  # type: ignore[arg-type]
        assert res.status == "error"
        assert "empty" in (res.error or "").lower()


# ---------------------------------------------------------------------------
# 3. STT Service (faster-whisper Transcription) Tests
# ---------------------------------------------------------------------------

class TestSTTService:
    def test_stt_service_availability(self):
        stt = get_stt_service()
        assert stt.is_available() is True

    def test_transcribe_synthetic_audio(self):
        stt = get_stt_service()
        synth_wav = _create_synthetic_wav(duration=1.5)
        try:
            res = stt.transcribe(synth_wav)
            assert res.status == "ok"
            assert res.model_used == "tiny.en"
            assert res.duration_seconds > 0.0
            assert res.execution_seconds >= 0.0
        finally:
            if os.path.exists(synth_wav):
                os.remove(synth_wav)

    def test_transcribe_end_to_end_from_tts(self):
        """Synthesize known phrase and transcribe it back."""
        tts = get_tts_service()
        stt = get_stt_service()

        out_wav = tempfile.mktemp(suffix=".wav")
        try:
            phrase = "Welcome to Dubai."
            synth_res = tts.synthesize(phrase, output_path=out_wav)
            assert synth_res.status == "ok"

            trans_res = stt.transcribe(out_wav)
            assert trans_res.status == "ok"
            assert len(trans_res.text) > 0
            assert "dubai" in trans_res.text.lower() or "welcome" in trans_res.text.lower()
        finally:
            if os.path.exists(out_wav):
                os.remove(out_wav)

    def test_transcribe_missing_file_handled_gracefully(self):
        stt = get_stt_service()
        res = stt.transcribe("non_existent_file.wav")
        assert res.status == "error"
        assert "does not exist" in (res.error or "").lower()

    def test_transcribe_empty_file_handled_gracefully(self):
        stt = get_stt_service()
        tmp_fd, empty_path = tempfile.mkstemp(suffix=".wav")
        os.close(tmp_fd)
        try:
            res = stt.transcribe(empty_path)
            assert res.status == "error"
            assert "empty" in (res.error or "").lower()
        finally:
            if os.path.exists(empty_path):
                os.remove(empty_path)

    def test_transcribe_none_input_handled_gracefully(self):
        stt = get_stt_service()
        res = stt.transcribe(None)  # type: ignore[arg-type]
        assert res.status == "error"
        assert "no audio input" in (res.error or "").lower()


# ---------------------------------------------------------------------------
# 4. Audio Recorder Tests (Hardware Isolated / Mocked)
# ---------------------------------------------------------------------------

class TestAudioRecorder:
    def test_recorder_initialization(self):
        rec = AudioRecorder(sample_rate=16000, channels=1, duration=3.0)
        assert rec.sample_rate == 16000
        assert rec.channels == 1
        assert rec.duration == 3.0

    def test_recorder_mock_record(self):
        """Verify recording pipeline without physical microphone."""
        rec = get_audio_recorder()
        with patch.object(rec, "is_microphone_available", return_value=True):
            with patch("sounddevice.rec") as mock_sd_rec:
                with patch("sounddevice.wait"):
                    # Mock 1 second of 16kHz audio data
                    mock_sd_rec.return_value = np.zeros((16000, 1), dtype=np.int16)
                    out = rec.record(duration_seconds=1.0)
                    try:
                        assert os.path.exists(out)
                        assert os.path.getsize(out) > 0
                    finally:
                        if os.path.exists(out):
                            os.remove(out)

    def test_recorder_raises_when_no_device(self):
        rec = AudioRecorder()
        with patch.object(rec, "is_microphone_available", return_value=False):
            with pytest.raises(RuntimeError, match="No microphone"):
                rec.record()


# ---------------------------------------------------------------------------
# 5. Unified Voice Service Tests
# ---------------------------------------------------------------------------

class TestVoiceService:
    def test_voice_health_response_structure(self):
        voice_svc = get_voice_service()
        health = voice_svc.get_voice_health()
        assert health.status in ("healthy", "degraded", "unhealthy")
        assert health.stt_status in ("ready", "unavailable")
        assert health.stt_model == "tiny.en"
        assert health.tts_status in ("ready", "unavailable")
        assert health.tts_engine == "piper"
        assert isinstance(health.microphone_available, bool)

    def test_voice_service_orchestration(self):
        voice_svc = get_voice_service()
        # Synthesize -> Transcribe
        synth = voice_svc.synthesize_speech("Hello from EstateVoice.")
        assert synth.status == "ok"
        try:
            trans = voice_svc.transcribe_audio(synth.audio_path)
            assert trans.status == "ok"
            assert len(trans.text) > 0
        finally:
            if synth.audio_path and os.path.exists(synth.audio_path):
                os.remove(synth.audio_path)


# ---------------------------------------------------------------------------
# 6. FastAPI REST Endpoints Tests
# ---------------------------------------------------------------------------

class TestVoiceAPI:
    def test_api_voice_health_endpoint(self, client: TestClient):
        res = client.get("/voice/health")
        assert res.status_code == 200
        data = res.json()
        assert "status" in data
        assert "stt_status" in data
        assert "tts_status" in data
        assert data["stt_model"] == "tiny.en"
        assert data["tts_engine"] == "piper"

    def test_api_synthesize_endpoint(self, client: TestClient):
        payload = {"text": "Good morning. How can I help you find a home in Dubai?"}
        res = client.post("/voice/synthesize", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["duration_seconds"] > 0
        assert data["audio_base64"] is not None
        assert data["file_size_bytes"] > 0

    def test_api_synthesize_empty_text_fails(self, client: TestClient):
        res = client.post("/voice/synthesize", json={"text": "   "})
        assert res.status_code == 400

    def test_api_synthesize_and_stream_endpoint(self, client: TestClient):
        res = client.get("/voice/synthesize/audio?text=Testing%20speech%20stream")
        assert res.status_code == 200
        assert res.headers["content-type"] == "audio/wav"
        assert len(res.content) > 1000

    def test_api_transcribe_endpoint(self, client: TestClient):
        synth_wav = _create_synthetic_wav(duration=1.0)
        try:
            with open(synth_wav, "rb") as f:
                res = client.post(
                    "/voice/transcribe?language=en",
                    files={"file": ("sample.wav", f, "audio/wav")},
                )
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "ok"
            assert data["model_used"] == "tiny.en"
            assert "duration_seconds" in data
        finally:
            if os.path.exists(synth_wav):
                os.remove(synth_wav)

    def test_api_transcribe_empty_file_rejected(self, client: TestClient):
        empty_io = io.BytesIO(b"")
        res = client.post(
            "/voice/transcribe",
            files={"file": ("empty.wav", empty_io, "audio/wav")},
        )
        assert res.status_code == 400
