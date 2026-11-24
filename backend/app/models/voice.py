"""
voice.py — EstateVoice AI Phase 9

Pydantic models for speech-to-text (STT), text-to-speech (TTS),
and voice health status diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# STT Models
# ---------------------------------------------------------------------------

class TranscriptionSegment(BaseModel):
    """Timestamped segment from audio transcription."""
    id: int = 0
    start: float = 0.0
    end: float = 0.0
    text: str = ""
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None


class TranscriptionResponse(BaseModel):
    """Result of speech-to-text audio transcription."""
    model_config = {"protected_namespaces": ()}

    status: str = "ok"
    text: str = Field(..., description="Full transcribed text content.")
    language: str = "en"
    language_probability: float = 1.0
    duration_seconds: float = 0.0
    segments: List[TranscriptionSegment] = Field(default_factory=list)
    model_used: str = "tiny.en"
    execution_seconds: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# TTS Models
# ---------------------------------------------------------------------------

class SynthesisRequest(BaseModel):
    """Input payload for text-to-speech synthesis."""
    text: str = Field(..., min_length=1, max_length=2000, description="Text to synthesize to audio.")
    voice_model: Optional[str] = Field(default=None, description="Optional custom voice or model name.")
    output_path: Optional[str] = Field(default=None, description="Optional destination WAV file path.")


class SynthesisResponse(BaseModel):
    """Result of text-to-speech audio synthesis."""
    status: str = "ok"
    text: str = ""
    audio_path: Optional[str] = None
    duration_seconds: float = 0.0
    sample_rate: int = 16000
    channels: int = 1
    file_size_bytes: int = 0
    audio_base64: Optional[str] = None
    engine_used: str = "piper"
    execution_seconds: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Audio Recording & Diagnostics
# ---------------------------------------------------------------------------

class AudioRecordingConfig(BaseModel):
    """Parameters for microphone audio capture."""
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    channels: int = Field(default=1, ge=1, le=2)
    duration_seconds: float = Field(default=5.0, ge=0.5, le=60.0)


class VoiceHealthResponse(BaseModel):
    """Diagnostics and operational readiness of the local voice engine."""
    status: str = Field(..., description="Overall voice engine status: healthy, degraded, or unhealthy.")
    stt_status: str
    stt_model: str
    stt_device: str
    tts_status: str
    tts_engine: str
    tts_model_path: str
    microphone_available: bool
    default_device_name: Optional[str] = None


# ---------------------------------------------------------------------------
# Phase 10: Voice Agent Conversation Models
# ---------------------------------------------------------------------------

class VoiceConversationTextRequest(BaseModel):
    """Payload for text input fallback to voice agent."""
    conversation_id: Optional[str] = Field(default=None, description="Optional conversation thread ID.")
    text: str = Field(..., min_length=1, max_length=2000, description="User message text.")
    synthesize: bool = Field(default=True, description="Whether to synthesize response to audio.")


class VoiceConversationResponse(BaseModel):
    """Unified response for end-to-end voice conversation turns."""
    model_config = {"protected_namespaces": ()}

    status: str = Field(default="ok", description="Status: ok, empty_speech, error, tts_error.")
    conversation_id: str = Field(..., description="Active conversation thread ID.")
    transcript: str = Field(default="", description="Transcribed user speech or text input.")
    agent_response: str = Field(default="", description="Grounded response from LangGraph agent.")
    spoken_response: Optional[str] = Field(default=None, description="Conversational text synthesized to speech.")
    intent: Optional[str] = Field(default=None, description="Detected intent.")
    audio_base64: Optional[str] = Field(default=None, description="Base64-encoded WAV audio.")
    audio_format: str = Field(default="audio/wav", description="Audio MIME format.")
    duration_seconds: float = Field(default=0.0, description="Duration of synthesized audio.")
    tools_used: List[str] = Field(default_factory=list, description="Tools invoked by agent.")
    retrieved_properties: List[Dict[str, Any]] = Field(default_factory=list, description="Property listings retrieved.")
    requires_followup: bool = Field(default=False, description="Whether multi-turn follow-up is expected.")
    call_ended: bool = Field(default=False, description="Whether the phone call should be terminated.")
    customer_profile: Optional[Dict[str, Any]] = Field(default=None, description="Current extracted customer contact profile.")
    pending_appointment: Optional[Dict[str, Any]] = Field(default=None, description="Active pending appointment details.")
    processing_metadata: Dict[str, Any] = Field(default_factory=dict, description="Execution timing and details.")
    error: Optional[str] = Field(default=None, description="Error message if any step failed.")

