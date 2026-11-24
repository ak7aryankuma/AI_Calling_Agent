"""
voice_service.py — EstateVoice AI Phase 9

Unified Voice Service coordinating local STT (faster-whisper),
TTS (Piper ONNX), and microphone audio capture.
"""

from __future__ import annotations

import logging
from typing import Any, BinaryIO, Dict, Optional, Union

import numpy as np

from app.config import get_settings
from app.models.voice import (
    SynthesisResponse,
    TranscriptionResponse,
    VoiceHealthResponse,
)
from app.services.audio_recorder import AudioRecorder, get_audio_recorder
from app.services.stt_service import STTService, get_stt_service
from app.services.tts_service import TTSService, get_tts_service

logger = logging.getLogger(__name__)


class VoiceService:
    """
    High-level orchestrator for local voice input and output operations.
    """

    def __init__(
        self,
        stt: Optional[STTService] = None,
        tts: Optional[TTSService] = None,
        recorder: Optional[AudioRecorder] = None,
    ):
        self.stt = stt or get_stt_service()
        self.tts = tts or get_tts_service()
        self.recorder = recorder or get_audio_recorder()

    def transcribe_audio(
        self,
        audio_input: Union[str, bytes, np.ndarray, BinaryIO],
        language: str = "en",
    ) -> TranscriptionResponse:
        """Transcribe speech audio using local faster-whisper."""
        return self.stt.transcribe(audio_input, language=language)

    def synthesize_speech(
        self,
        text: str,
        output_path: Optional[str] = None,
        return_base64: bool = False,
    ) -> SynthesisResponse:
        """Synthesize text into WAV audio using local Piper TTS."""
        return self.tts.synthesize(text, output_path=output_path, return_base64=return_base64)

    def record_and_transcribe(
        self,
        duration_seconds: Optional[float] = None,
    ) -> TranscriptionResponse:
        """Record from local microphone and transcribe the resulting audio."""
        wav_path = self.recorder.record(duration_seconds=duration_seconds)
        return self.stt.transcribe(wav_path)

    def get_voice_health(self) -> VoiceHealthResponse:
        """Returns readiness and diagnostics for all local voice components."""
        settings = get_settings()
        stt_ok = self.stt.is_available()
        tts_ok = self.tts.is_available()
        mic_ok = self.recorder.is_microphone_available()
        mic_info = self.recorder.get_default_device_info()

        overall = "healthy" if (stt_ok and tts_ok) else ("degraded" if (stt_ok or tts_ok) else "unhealthy")

        return VoiceHealthResponse(
            status=overall,
            stt_status="ready" if stt_ok else "unavailable",
            stt_model=self.stt.model_name,
            stt_device=self.stt.device,
            tts_status="ready" if tts_ok else "unavailable",
            tts_engine=self.tts.engine_name,
            tts_model_path=self.tts.model_path,
            microphone_available=mic_ok,
            default_device_name=mic_info["name"] if mic_info else None,
        )


# ---------------------------------------------------------------------------
# Singleton Factory
# ---------------------------------------------------------------------------

_voice_service_instance: Optional[VoiceService] = None


def get_voice_service() -> VoiceService:
    """Returns the singleton VoiceService instance."""
    global _voice_service_instance
    if _voice_service_instance is None:
        _voice_service_instance = VoiceService()
    return _voice_service_instance
