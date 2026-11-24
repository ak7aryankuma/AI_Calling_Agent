"""
audio_recorder.py — EstateVoice AI Phase 9

Local microphone audio capture service using sounddevice.
Isolates hardware interaction so the rest of the application can run
and be tested in environments without physical audio hardware.
"""

from __future__ import annotations

import logging
import os
import tempfile
import wave
from typing import Any, Dict, Optional, Tuple

import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


class AudioRecorder:
    """
    Manages local microphone capture and WAV persistence.
    """

    def __init__(
        self,
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
        duration: Optional[float] = None,
    ):
        settings = get_settings()
        self.sample_rate = sample_rate or settings.audio_sample_rate
        self.channels = channels or settings.audio_channels
        self.duration = duration or settings.audio_recording_duration

    def is_microphone_available(self) -> bool:
        """Returns True if at least one audio input device is detected."""
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            input_devices = [d for d in devices if d.get("max_input_channels", 0) > 0]
            return len(input_devices) > 0
        except Exception as exc:
            logger.warning(f"Error checking microphone devices: {exc}")
            return False

    def get_default_device_info(self) -> Optional[Dict[str, Any]]:
        """Returns metadata about the default recording device."""
        try:
            import sounddevice as sd
            default_input_idx = sd.default.device[0]
            if default_input_idx != -1:
                info = sd.query_devices(default_input_idx)
                return {
                    "index": default_input_idx,
                    "name": info.get("name", "Unknown"),
                    "max_input_channels": info.get("max_input_channels", 0),
                    "default_samplerate": info.get("default_samplerate", 16000),
                }
        except Exception:
            pass
        return None

    def record(
        self,
        duration_seconds: Optional[float] = None,
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
        output_path: Optional[str] = None,
    ) -> str:
        """
        Records audio from the default microphone and writes to a WAV file.
        Returns the absolute path to the generated WAV file.
        """
        import sounddevice as sd

        rec_duration = duration_seconds or self.duration
        rec_sr = sample_rate or self.sample_rate
        rec_ch = channels or self.channels

        if not self.is_microphone_available():
            raise RuntimeError("No microphone or audio input device found.")

        dest = output_path
        if not dest:
            tmp_fd, dest = tempfile.mkstemp(prefix="estatevoice_mic_", suffix=".wav")
            os.close(tmp_fd)

        logger.info(f"Recording {rec_duration:.1f}s of audio ({rec_sr}Hz, {rec_ch}ch)...")
        num_frames = int(rec_duration * rec_sr)
        recording = sd.rec(
            num_frames,
            samplerate=rec_sr,
            channels=rec_ch,
            dtype="int16",
        )
        sd.wait()

        with wave.open(dest, "wb") as wf:
            wf.setnchannels(rec_ch)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(rec_sr)
            wf.writeframes(recording.tobytes())

        logger.info(f"Microphone recording saved to '{dest}'.")
        return dest


# ---------------------------------------------------------------------------
# Singleton Factory
# ---------------------------------------------------------------------------

_recorder_instance: Optional[AudioRecorder] = None


def get_audio_recorder() -> AudioRecorder:
    """Returns the singleton AudioRecorder instance."""
    global _recorder_instance
    if _recorder_instance is None:
        _recorder_instance = AudioRecorder()
    return _recorder_instance
