"""
stt_service.py — EstateVoice AI Phase 9

Local Speech-to-Text (STT) service powered by faster-whisper.
Runs completely offline on local CPU using INT8 quantization ($0 cost).
"""

from __future__ import annotations

import io
import logging
import os
import time
import wave
from typing import BinaryIO, List, Optional, Union

import numpy as np

from app.config import get_settings
from app.models.voice import TranscriptionResponse, TranscriptionSegment

logger = logging.getLogger(__name__)


class STTService:
    """
    Local faster-whisper STT inference wrapper.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        download_root: Optional[str] = None,
    ):
        settings = get_settings()
        from app.config import resolve_project_path
        self.model_name = model_name or settings.stt_model
        self.device = device or settings.stt_device
        self.compute_type = compute_type or settings.stt_compute_type
        self.download_root = resolve_project_path(download_root or settings.stt_download_root)
        self._model = None

    def _get_model(self):
        """Lazy-loads the faster-whisper WhisperModel instance."""
        if self._model is None:
            from faster_whisper import WhisperModel
            os.makedirs(self.download_root, exist_ok=True)
            logger.info(
                f"Loading local Whisper model '{self.model_name}' on {self.device} ({self.compute_type})..."
            )
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                download_root=self.download_root,
                local_files_only=False,
            )
        return self._model

    def is_available(self) -> bool:
        """Checks if the faster-whisper runtime can be initialized."""
        try:
            self._get_model()
            return True
        except Exception as exc:
            logger.error(f"STT service is not available: {exc}")
            return False

    def transcribe(
        self,
        audio_input: Union[str, bytes, np.ndarray, BinaryIO],
        language: Optional[str] = "en",
    ) -> TranscriptionResponse:
        """
        Transcribes audio from a file path, raw bytes, or numpy waveform array.
        """
        start_time = time.perf_counter()

        if audio_input is None:
            return TranscriptionResponse(
                status="error",
                text="",
                model_used=self.model_name,
                error="No audio input provided.",
            )

        # Handle file path validation
        if isinstance(audio_input, str):
            if not os.path.exists(audio_input):
                return TranscriptionResponse(
                    status="error",
                    text="",
                    model_used=self.model_name,
                    error=f"Audio file '{audio_input}' does not exist.",
                )
            if os.path.getsize(audio_input) == 0:
                return TranscriptionResponse(
                    status="error",
                    text="",
                    model_used=self.model_name,
                    error=f"Audio file '{audio_input}' is empty (0 bytes).",
                )

        # Convert bytes to in-memory buffer if needed
        audio_target = audio_input
        if isinstance(audio_input, bytes):
            if len(audio_input) == 0:
                return TranscriptionResponse(
                    status="error",
                    text="",
                    model_used=self.model_name,
                    error="Provided audio byte array is empty.",
                )
            audio_target = io.BytesIO(audio_input)

        try:
            model = self._get_model()
            segments_iter, info = model.transcribe(
                audio_target,
                language=language,
                beam_size=5,
            )

            segments: List[TranscriptionSegment] = []
            transcribed_parts: List[str] = []

            for seg in segments_iter:
                text_clean = seg.text.strip()
                if text_clean:
                    transcribed_parts.append(text_clean)
                segments.append(
                    TranscriptionSegment(
                        id=seg.id,
                        start=round(seg.start, 2),
                        end=round(seg.end, 2),
                        text=text_clean,
                        avg_logprob=round(seg.avg_logprob, 3) if seg.avg_logprob is not None else None,
                        no_speech_prob=round(seg.no_speech_prob, 3) if seg.no_speech_prob is not None else None,
                    )
                )

            full_text = " ".join(transcribed_parts).strip()
            elapsed = time.perf_counter() - start_time

            return TranscriptionResponse(
                status="ok",
                text=full_text,
                language=info.language or "en",
                language_probability=round(info.language_probability, 3) if info.language_probability else 1.0,
                duration_seconds=round(info.duration, 2) if info.duration else 0.0,
                segments=segments,
                model_used=self.model_name,
                execution_seconds=round(elapsed, 3),
            )

        except Exception as exc:
            logger.exception(f"Error during local STT transcription: {exc}")
            elapsed = time.perf_counter() - start_time
            return TranscriptionResponse(
                status="error",
                text="",
                model_used=self.model_name,
                execution_seconds=round(elapsed, 3),
                error=f"Transcription failed: {str(exc)}",
            )


# ---------------------------------------------------------------------------
# Singleton Factory
# ---------------------------------------------------------------------------

_stt_service_instance: Optional[STTService] = None


def get_stt_service() -> STTService:
    """Returns the singleton STTService instance."""
    global _stt_service_instance
    if _stt_service_instance is None:
        _stt_service_instance = STTService()
    return _stt_service_instance
