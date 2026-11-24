"""
voice.py — EstateVoice AI Phase 9

FastAPI endpoints for local speech-to-text (STT) transcription,
text-to-speech (TTS) synthesis, and voice system health.
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from app.models.voice import (
    SynthesisRequest,
    SynthesisResponse,
    TranscriptionResponse,
    VoiceConversationResponse,
    VoiceConversationTextRequest,
    VoiceHealthResponse,
)
from app.services.voice_orchestrator import get_voice_orchestrator
from app.services.voice_service import get_voice_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/voice", tags=["Voice Engine (Local STT & TTS)"])


# ---------------------------------------------------------------------------
# Health / Diagnostics
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=VoiceHealthResponse,
    summary="Voice Engine Health Check",
    description="Inspect operational readiness for local faster-whisper STT and Piper TTS engines.",
)
async def get_voice_health() -> VoiceHealthResponse:
    voice_svc = get_voice_service()
    return voice_svc.get_voice_health()


# ---------------------------------------------------------------------------
# STT Transcription
# ---------------------------------------------------------------------------

@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    summary="Transcribe Audio File (Local STT)",
    description="Upload an audio file (WAV, MP3, etc.) to transcribe speech into text via faster-whisper.",
)
async def transcribe_audio_file(
    file: UploadFile = File(..., description="Audio file to transcribe."),
    language: str = Query(default="en", description="Spoken language code (e.g. 'en')."),
) -> TranscriptionResponse:
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename.",
        )

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty (0 bytes).",
        )

    # Save to temp file for robust multi-format decoding
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="estatevoice_upload_", suffix=suffix)
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(content)

        voice_svc = get_voice_service()
        res = voice_svc.transcribe_audio(tmp_path, language=language)
        if res.status == "error":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=res.error or "Transcription failed.",
            )
        return res
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# TTS Synthesis
# ---------------------------------------------------------------------------

@router.post(
    "/synthesize",
    response_model=SynthesisResponse,
    summary="Synthesize Text to Speech (Local TTS)",
    description="Convert text into deterministic 16-bit mono WAV speech audio via local Piper TTS.",
)
async def synthesize_text(payload: SynthesisRequest) -> SynthesisResponse:
    if not payload.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text cannot be empty.",
        )

    voice_svc = get_voice_service()
    res = voice_svc.synthesize_speech(
        text=payload.text,
        output_path=payload.output_path,
        return_base64=True,
    )
    if res.status == "error":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=res.error or "Speech synthesis failed.",
        )
    return res


@router.get(
    "/synthesize/audio",
    summary="Stream Synthesized Audio File",
    description="Synthesizes text and streams the binary WAV file directly.",
)
async def synthesize_and_stream(
    text: str = Query(..., min_length=1, max_length=1000, description="Text to speak."),
) -> FileResponse:
    voice_svc = get_voice_service()
    res = voice_svc.synthesize_speech(text=text)
    if res.status == "error" or not res.audio_path or not os.path.exists(res.audio_path):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=res.error or "Failed to generate speech audio.",
        )
    return FileResponse(
        path=res.audio_path,
        media_type="audio/wav",
        filename="speech.wav",
    )


# ---------------------------------------------------------------------------
# Phase 10: End-to-End Voice Agent Conversation
# ---------------------------------------------------------------------------

MAX_AUDIO_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".webm", ".m4a", ".aac", ".flac"}


@router.post(
    "/conversation",
    response_model=VoiceConversationResponse,
    summary="End-to-End Voice Conversation Turn",
    description=(
        "Receives speech audio or text fallback, transcribes via local faster-whisper, "
        "processes turn via LangGraph agent with checkpointed state, synthesizes response via local Piper TTS, "
        "and returns transcript, agent answer, and playable audio."
    ),
)
async def voice_conversation(
    file: Optional[UploadFile] = File(default=None, description="Audio file of user speech."),
    conversation_id: Optional[str] = Form(default=None, description="Active conversation thread ID."),
    text: Optional[str] = Form(default=None, description="Text input fallback (if not sending audio)."),
    synthesize: bool = Form(default=True, description="Whether to synthesize response audio."),
) -> VoiceConversationResponse:
    orchestrator = get_voice_orchestrator()

    # Case A: Audio file uploaded
    if file is not None and file.filename:
        # Validate extension
        ext = os.path.splitext(file.filename)[1].lower()
        if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported audio format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}",
            )

        content = await file.read()
        if len(content) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file is empty (0 bytes).",
            )
        if len(content) > MAX_AUDIO_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Audio file exceeds maximum allowed size of {MAX_AUDIO_SIZE_BYTES // (1024*1024)}MB.",
            )

        # Write to secure temporary file
        suffix = ext or ".wav"
        tmp_fd, tmp_path = tempfile.mkstemp(prefix="estatevoice_voice_turn_", suffix=suffix)
        try:
            with os.fdopen(tmp_fd, "wb") as f:
                f.write(content)

            return orchestrator.process_voice_turn(
                audio_input=tmp_path,
                conversation_id=conversation_id,
                synthesize_audio=synthesize,
            )
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    # Case B: Text fallback provided
    elif text is not None and text.strip():
        return orchestrator.process_voice_turn(
            text_input=text,
            conversation_id=conversation_id,
            synthesize_audio=synthesize,
        )

    # Case C: Neither provided
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either an audio file or text input must be provided.",
        )


@router.post(
    "/conversation/text",
    response_model=VoiceConversationResponse,
    summary="Text Input Fallback for Voice Agent",
    description="JSON endpoint allowing text input to the voice agent with optional audio synthesis.",
)
async def voice_conversation_text(
    payload: VoiceConversationTextRequest,
) -> VoiceConversationResponse:
    if not payload.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text input cannot be empty.",
        )

    orchestrator = get_voice_orchestrator()
    return orchestrator.process_voice_turn(
        text_input=payload.text,
        conversation_id=payload.conversation_id,
        synthesize_audio=payload.synthesize,
    )

