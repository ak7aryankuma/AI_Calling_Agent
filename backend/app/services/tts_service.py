"""
tts_service.py — EstateVoice AI Phase 9

Local Text-to-Speech (TTS) service powered by Piper TTS (ONNX neural synthesis).
Produces deterministic 16-bit mono WAV audio with zero cloud dependencies ($0 cost).
"""

from __future__ import annotations

import base64
import logging
import os
import tempfile
import time
import wave
from typing import Optional

import numpy as np

from app.config import get_settings
from app.models.voice import SynthesisResponse

logger = logging.getLogger(__name__)


class TTSService:
    """
    Local Piper TTS speech synthesizer.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        sample_rate: Optional[int] = None,
        length_scale: Optional[float] = None,
        noise_scale: Optional[float] = None,
        noise_w_scale: Optional[float] = None,
        volume: Optional[float] = None,
    ):
        settings = get_settings()
        from app.config import resolve_project_path
        raw_path = model_path or settings.tts_model_path
        self.model_path = resolve_project_path(raw_path)
        self.sample_rate = sample_rate or settings.tts_sample_rate
        self.length_scale = length_scale if length_scale is not None else getattr(settings, "tts_length_scale", 1.06)
        self.noise_scale = noise_scale if noise_scale is not None else getattr(settings, "tts_noise_scale", 0.667)
        self.noise_w_scale = noise_w_scale if noise_w_scale is not None else getattr(settings, "tts_noise_w_scale", 0.8)
        self.volume = volume if volume is not None else getattr(settings, "tts_volume", 1.0)
        self.engine_name = settings.tts_engine
        self._voice = None

    def _get_voice(self):
        """Lazy-loads the PiperVoice ONNX model."""
        if self._voice is None:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Piper voice model not found at '{self.model_path}'. "
                    f"Please ensure the local .onnx and .onnx.json files exist."
                )
            from piper import PiperVoice
            logger.info(f"Loading local Piper voice from '{self.model_path}'...")
            self._voice = PiperVoice.load(self.model_path)
        return self._voice

    def is_available(self) -> bool:
        """Returns True if the voice model exists and can be loaded."""
        try:
            self._get_voice()
            return True
        except Exception as exc:
            logger.warning(f"TTS service unavailable: {exc}")
            return False

    def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        return_base64: bool = False,
    ) -> SynthesisResponse:
        """
        Synthesizes text into a standard 16-bit mono WAV file.
        """
        start_time = time.perf_counter()
        clean_text = (text or "").strip()

        if not clean_text:
            return SynthesisResponse(
                status="error",
                text="",
                error="Input text cannot be empty.",
                engine_used=self.engine_name,
            )

        # Create temporary file if no destination path specified
        dest_path = output_path
        if not dest_path:
            tmp_fd, dest_path = tempfile.mkstemp(prefix="estatevoice_tts_", suffix=".wav")
            os.close(tmp_fd)

        parent_dir = os.path.dirname(os.path.abspath(dest_path))
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

        try:
            from app.services.voice_formatter import format_speech_for_tts
            tts_text = format_speech_for_tts(clean_text)
            if not tts_text:
                tts_text = clean_text

            voice = self._get_voice()
            actual_sample_rate = voice.config.sample_rate if hasattr(voice, "config") else self.sample_rate
            actual_channels = 1
            total_samples = 0

            from piper.config import SynthesisConfig
            syn_config = SynthesisConfig(
                length_scale=self.length_scale,
                noise_scale=self.noise_scale,
                noise_w_scale=self.noise_w_scale,
                volume=self.volume,
            )

            with wave.open(dest_path, "wb") as wf:
                wf.setnchannels(actual_channels)
                wf.setsampwidth(2)  # 16-bit PCM
                wf.setframerate(actual_sample_rate)

                for chunk in voice.synthesize(tts_text, syn_config=syn_config):
                    if hasattr(chunk, "audio_float_array"):
                        int16_data = (chunk.audio_float_array * 32767).astype(np.int16)
                        wf.writeframes(int16_data.tobytes())
                        total_samples += len(int16_data)
                    elif hasattr(chunk, "audio_int16_bytes"):
                        wf.writeframes(chunk.audio_int16_bytes)

            file_size = os.path.getsize(dest_path)
            duration_sec = total_samples / actual_sample_rate if actual_sample_rate > 0 else 0.0

            b64_str: Optional[str] = None
            if return_base64:
                with open(dest_path, "rb") as f:
                    b64_str = base64.b64encode(f.read()).decode("utf-8")

            elapsed = time.perf_counter() - start_time

            return SynthesisResponse(
                status="ok",
                text=tts_text,
                audio_path=dest_path,
                duration_seconds=round(duration_sec, 2),
                sample_rate=actual_sample_rate,
                channels=actual_channels,
                file_size_bytes=file_size,
                audio_base64=b64_str,
                engine_used=self.engine_name,
                execution_seconds=round(elapsed, 3),
            )

        except Exception as exc:
            logger.exception(f"Error during TTS synthesis: {exc}")
            elapsed = time.perf_counter() - start_time
            return SynthesisResponse(
                status="error",
                text=clean_text,
                error=f"TTS synthesis failed: {str(exc)}",
                engine_used=self.engine_name,
                execution_seconds=round(elapsed, 3),
            )


# ---------------------------------------------------------------------------
# Singleton Factory
# ---------------------------------------------------------------------------

_tts_service_instance: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    """Returns the singleton TTSService instance."""
    global _tts_service_instance
    if _tts_service_instance is None:
        _tts_service_instance = TTSService()
    return _tts_service_instance
