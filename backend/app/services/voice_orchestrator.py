"""
voice_orchestrator.py — EstateVoice AI Phase 10

Voice Orchestration Service coordinating:
Browser Audio -> Local STT (faster-whisper) -> LangGraph Agent -> Local TTS (Piper ONNX) -> Playable Audio
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any, BinaryIO, Dict, Optional, Union

from app.models.voice import VoiceConversationResponse
from app.services.voice_service import VoiceService, get_voice_service

logger = logging.getLogger(__name__)


def normalize_speech_transcript(text: str) -> str:
    """
    Normalizes common STT phonetic transcription artifacts:
    - 'EV 001', 'ev 002', 'EV005', 'EV00 for' -> 'EV-001', 'EV-002', 'EV-005', 'EV-004'
    - '10 00 I am', '1100 am', '10 a.m.' -> '10:00 AM', '11:00 AM', '10 AM'
    - '10 00 PM', '1400 pm', '3 p.m.' -> '10:00 PM', '14:00 PM', '3 PM'
    - 'a book of viewing' -> 'to book a viewing'
    """
    if not text:
        return text
    # EV 001, EV005, easy 006, ED0006 -> EV-001, EV-005, EV-006
    text = re.sub(r"\b(?:easy|ez|ee\s*vee|e\s*v|ed)[\s\-]*00*(\d+)\b", r"EV-00\1", text, flags=re.I)
    text = re.sub(r"\bEV[\s\-]*00\s*for\b", "EV-004", text, flags=re.I)
    text = re.sub(r"\bEV[\s\-]*0*(\d+)\b", r"EV-00\1", text, flags=re.I)
    # Whisper year acoustic artifact: 'twenty twenty-six' -> '20206' / '200026' -> '2026'
    text = re.sub(r"\b200+2(\d)\b", r"202\1", text)
    text = re.sub(r"\b2020(\d)\b", r"202\1", text)
    # 10 a.m. / 3 p.m. / 10 00M -> 10:00 AM
    text = re.sub(r"\ba\.m\.", "AM", text, flags=re.I)
    text = re.sub(r"\bp\.m\.", "PM", text, flags=re.I)
    text = re.sub(r"\b(\d{1,2})\s*00\s*M\b", r"\1:00 AM", text, flags=re.I)
    text = re.sub(r"\b(\d{1,2})\s+(\d{2})\s*M\b", r"\1:\2 AM", text, flags=re.I)
    # 1100 am / 1100 pm
    text = re.sub(r"\b(\d{1,2})(\d{2})\s*(?:am|i\s*am)\b", r"\1:\2 AM", text, flags=re.I)
    text = re.sub(r"\b(\d{1,2})(\d{2})\s*pm\b", r"\1:\2 PM", text, flags=re.I)
    # 10 00 I am / 10 00 am -> 10:00 AM
    text = re.sub(r"\b(\d{1,2})\s+(\d{2})\s*(?:i\s*am|am)\b", r"\1:\2 AM", text, flags=re.I)
    text = re.sub(r"\b(\d{1,2})\s+(\d{2})\s*pm\b", r"\1:\2 PM", text, flags=re.I)
    text = re.sub(r"\b(\d{1,2})\s*(?:i\s*am)\b", r"\1 AM", text, flags=re.I)
    # at 10 00 -> at 10:00, at 10000 -> at 10:00
    text = re.sub(r"\bat\s+(\d{1,2})000?\b", r"at \1:00", text, flags=re.I)
    text = re.sub(r"\bat\s+(\d{1,2})\s+(\d{2})\b", r"at \1:\2", text, flags=re.I)
    # Phonetic booking artifacts
    text = re.sub(r"\b(?:a\s+)?book\s+of\s+(?:a\s+)?viewing\b", "to book a viewing", text, flags=re.I)
    # Phonetic property/bedroom artifacts from Faster-Whisper tiny.en
    text = re.sub(r"\btwo\s+by\s+two\s+department\b", "2 bedroom apartment", text, flags=re.I)
    text = re.sub(
        r"\b(one|1|two|2|three|3|four|4|five|5)\s*[-\s]+(?:bed(?:room)?s?|br)\s+department\b",
        r"\1 bedroom apartment",
        text,
        flags=re.I,
    )
    text = re.sub(r"\b(?:to|too)[-\s]+bedrooms?\b", "two bedroom", text, flags=re.I)
    # Phonetic location artifacts: 'do by Marina' -> 'Dubai Marina'
    text = re.sub(r"\b(?:do\s*by|doo\s*bye)\b", "Dubai", text, flags=re.I)
    return text




class VoiceOrchestrator:
    """
    Coordinates end-to-end voice turns:
    Audio/Text -> Transcription -> Agent Execution -> Speech Synthesis -> Formatted Result.
    """

    def __init__(self, voice_service: Optional[VoiceService] = None):
        self.voice_service = voice_service or get_voice_service()

    def process_voice_turn(
        self,
        audio_input: Optional[Union[str, bytes, BinaryIO]] = None,
        text_input: Optional[str] = None,
        conversation_id: Optional[str] = None,
        language: str = "en",
        synthesize_audio: bool = True,
    ) -> VoiceConversationResponse:
        """
        Executes a complete voice or text-fallback conversational turn.
        """
        total_start = time.perf_counter()
        stt_time = 0.0
        agent_time = 0.0
        tts_time = 0.0

        # 1. Resolve or generate persistent conversation_id
        active_conv_id = (conversation_id or "").strip()
        if not active_conv_id:
            active_conv_id = f"conv_{uuid.uuid4().hex[:12]}"

        user_message: str = ""
        stt_error: Optional[str] = None

        # 2. Speech Transcription (if audio provided)
        if audio_input is not None:
            t0 = time.perf_counter()
            try:
                trans_res = self.voice_service.transcribe_audio(audio_input, language=language)
                stt_time = time.perf_counter() - t0

                if trans_res.status == "error":
                    stt_error = trans_res.error or "Audio transcription failed."
                    user_message = ""
                else:
                    user_message = normalize_speech_transcript((trans_res.text or "").strip())
            except Exception as exc:
                stt_time = time.perf_counter() - t0
                safe_error = str(exc).replace("\n", " ")[:200]
                logger.error(
                    f"[VoicePipeline:STT] CorrelationID={active_conv_id} | Stage=STT_Transcription | "
                    f"ExceptionType={type(exc).__name__} | Details={safe_error}"
                )
                stt_error = f"{type(exc).__name__}: {safe_error}"
                user_message = ""

            # Check for empty / silent / inaudible speech
            if not user_message:
                fallback_msg = (
                    "I didn't catch that. Could you please speak again, or type your message?"
                    if not stt_error
                    else "I encountered an issue processing your audio. Please try again or type your message."
                )
                tts_b64 = None
                duration_sec = 0.0
                if synthesize_audio:
                    t_tts = time.perf_counter()
                    try:
                        synth = self.voice_service.synthesize_speech(fallback_msg, return_base64=True)
                        if synth.status == "ok":
                            tts_b64 = synth.audio_base64
                            duration_sec = synth.duration_seconds
                    except Exception:
                        pass
                    tts_time = time.perf_counter() - t_tts

                total_time = time.perf_counter() - total_start
                return VoiceConversationResponse(
                    status="empty_speech" if not stt_error else "error",
                    conversation_id=active_conv_id,
                    transcript="",
                    agent_response=fallback_msg,
                    spoken_response=fallback_msg,
                    intent="empty_speech",
                    audio_base64=tts_b64,
                    audio_format="audio/wav",
                    duration_seconds=round(duration_sec, 2),
                    tools_used=[],
                    retrieved_properties=[],
                    requires_followup=True,
                    processing_metadata={
                        "stt_seconds": round(stt_time, 3),
                        "agent_seconds": 0.0,
                        "tts_seconds": round(tts_time, 3),
                        "total_turn_seconds": round(total_time, 3),
                    },
                    error=stt_error,
                )

        # 3. Text fallback (if no audio provided)
        elif text_input is not None:
            user_message = text_input.strip()
            if not user_message:
                total_time = time.perf_counter() - total_start
                return VoiceConversationResponse(
                    status="empty_speech",
                    conversation_id=active_conv_id,
                    transcript="",
                    agent_response="Please enter a valid message or speak into your microphone.",
                    intent="empty_speech",
                    audio_base64=None,
                    requires_followup=True,
                    processing_metadata={"total_turn_seconds": round(total_time, 3)},
                    error="Empty text message.",
                )
        else:
            total_time = time.perf_counter() - total_start
            return VoiceConversationResponse(
                status="error",
                conversation_id=active_conv_id,
                transcript="",
                agent_response="No speech audio or text message was received.",
                intent="error",
                audio_base64=None,
                requires_followup=False,
                processing_metadata={"total_turn_seconds": round(total_time, 3)},
                error="Neither audio nor text was provided.",
            )

        # 4. LangGraph Agent Turn
        t_agent = time.perf_counter()
        try:
            from app.agents.graph import run_agent_turn
            turn_result = run_agent_turn(
                conversation_id=active_conv_id,
                message=user_message,
            )
            agent_time = time.perf_counter() - t_agent
        except Exception as exc:
            agent_time = time.perf_counter() - t_agent
            safe_error = str(exc).replace("\n", " ")[:200]
            logger.error(
                f"[VoicePipeline:Agent] CorrelationID={active_conv_id} | Stage=LangGraph_Execution | "
                f"ExceptionType={type(exc).__name__} | Details={safe_error}"
            )
            turn_result = {
                "conversation_id": active_conv_id,
                "message": user_message,
                "response": "I apologize, but I encountered an error while processing your request. Please try again or rephrase your question.",
                "intent": "error",
                "tools_used": [],
                "retrieved_properties": [],
                "requires_followup": False,
                "error": f"{type(exc).__name__}: {safe_error}",
            }

        agent_reply = turn_result.get("response", "").strip()
        detected_intent = turn_result.get("intent")
        tools_used = turn_result.get("tools_used", [])
        retrieved_properties = turn_result.get("retrieved_properties", [])
        requires_followup = turn_result.get("requires_followup", False)
        call_ended = bool(turn_result.get("call_ended", False))
        if any(w in user_message.lower() for w in ["end call", "hang up", "bye", "goodbye", "end the call", "disconnect"]):
            call_ended = True
        agent_error = turn_result.get("error")

        # 5. Conversational Spoken Presentation Layer & Local Piper TTS Synthesis
        t_format = time.perf_counter()
        from app.services.voice_formatter import (
            format_spoken_response,
            strip_and_rephrase_property_ids,
            is_asking_for_id,
            format_speech_for_tts,
        )
        ask_id = is_asking_for_id(user_message)
        spoken_reply = format_spoken_response(
            agent_reply,
            retrieved_properties=retrieved_properties,
            intent=detected_intent,
            user_message=user_message,
        )

        # FINAL SAFETY CHECK IMMEDIATELY BEFORE TTS:
        # Guarantee no EV property IDs reach Piper TTS unless caller explicitly asked for the ID
        spoken_reply = strip_and_rephrase_property_ids(spoken_reply, user_asked_id=ask_id)

        # Natural Speech Formatting: ensure human-like consultant cadence, dirham pronunciation, and 12-hr times
        spoken_reply = format_speech_for_tts(spoken_reply, user_asked_id=ask_id)
        formatting_time = time.perf_counter() - t_format

        audio_b64: Optional[str] = None
        duration_sec: float = 0.0
        tts_error: Optional[str] = None

        if synthesize_audio and spoken_reply:
            t_tts = time.perf_counter()
            try:
                synth_res = self.voice_service.synthesize_speech(spoken_reply, return_base64=True)
                tts_time = time.perf_counter() - t_tts
                if synth_res.status == "ok":
                    audio_b64 = synth_res.audio_base64
                    duration_sec = synth_res.duration_seconds
                else:
                    tts_error = synth_res.error
                    logger.error(
                        f"[VoicePipeline:TTS] CorrelationID={active_conv_id} | Stage=TTS_Synthesis | "
                        f"ExceptionType=SynthesisError | Details={tts_error}"
                    )
            except Exception as exc:
                tts_time = time.perf_counter() - t_tts
                safe_error = str(exc).replace("\n", " ")[:200]
                tts_error = f"{type(exc).__name__}: {safe_error}"
                logger.error(
                    f"[VoicePipeline:TTS] CorrelationID={active_conv_id} | Stage=TTS_Synthesis | "
                    f"ExceptionType={type(exc).__name__} | Details={safe_error}"
                )

        total_time = time.perf_counter() - total_start

        # Determine overall status
        status = "ok"
        if agent_error:
            status = "error"
        elif tts_error and synthesize_audio:
            status = "tts_error"

        exec_stats = turn_result.get("execution_stats") or {}
        llm_sec = float(exec_stats.get("llm_generation_seconds", 0.0))
        langgraph_tool_sec = max(0.0, agent_time - llm_sec)
        is_llm_backed = llm_sec > 0.0

        metadata = {
            "stt_seconds": round(stt_time, 3),
            "llm_seconds": round(llm_sec, 3),
            "langgraph_tool_seconds": round(langgraph_tool_sec, 3),
            "response_formatting_seconds": round(formatting_time, 3),
            "tts_seconds": round(tts_time, 3),
            "total_server_orchestration_seconds": round(total_time, 3),
            "agent_seconds": round(agent_time, 3),
            "is_llm_backed": is_llm_backed,
            "mode": "llm_backed" if is_llm_backed else "deterministic_fallback",
            "stt_model": getattr(self.voice_service.stt, "model_name", "faster-whisper"),
            "tts_engine": getattr(self.voice_service.tts, "engine_name", "piper"),
            "tools_used": tools_used,
            "requires_followup": requires_followup,
            "call_ended": call_ended,
            "spoken_response": spoken_reply,
        }

        # Phase 13/14 Observability event logging
        try:
            from app.services.observability_service import record_event
            if audio_input is not None and stt_time > 0:
                record_event(
                    category="voice",
                    event_type="stt_transcription",
                    duration_ms=stt_time * 1000.0,
                    status="success" if not stt_error else "error",
                    correlation_id=active_conv_id,
                    payload={"language": language},
                    error_message=stt_error,
                )
            if synthesize_audio and tts_time > 0:
                record_event(
                    category="voice",
                    event_type="tts_synthesis",
                    duration_ms=tts_time * 1000.0,
                    status="success" if not tts_error else "error",
                    correlation_id=active_conv_id,
                    payload={"duration_sec": duration_sec},
                    error_message=tts_error,
                )
            record_event(
                category="voice",
                event_type="voice_turn",
                duration_ms=total_time * 1000.0,
                status="success" if status == "ok" else "error",
                correlation_id=active_conv_id,
                payload={
                    "intent": detected_intent,
                    "tools_used": tools_used,
                    "is_llm_backed": is_llm_backed,
                    "mode": "llm_backed" if is_llm_backed else "deterministic_fallback",
                    "breakdown_ms": {
                        "stt": round(stt_time * 1000.0, 1),
                        "llm": round(llm_sec * 1000.0, 1),
                        "langgraph_tool": round(langgraph_tool_sec * 1000.0, 1),
                        "response_formatting": round(formatting_time * 1000.0, 1),
                        "tts": round(tts_time * 1000.0, 1),
                    },
                },
                error_message=agent_error or tts_error,
            )
        except Exception:
            pass

        return VoiceConversationResponse(
            status=status,
            conversation_id=active_conv_id,
            transcript=user_message,
            agent_response=agent_reply,
            spoken_response=spoken_reply,
            intent=detected_intent,
            audio_base64=audio_b64,
            audio_format="audio/wav",
            duration_seconds=round(duration_sec, 2),
            tools_used=tools_used,
            retrieved_properties=retrieved_properties,
            requires_followup=requires_followup,
            call_ended=call_ended,
            customer_profile=turn_result.get("customer_profile"),
            pending_appointment=turn_result.get("pending_appointment"),
            processing_metadata=metadata,
            error=agent_error or tts_error,
        )


# ---------------------------------------------------------------------------
# Singleton Factory
# ---------------------------------------------------------------------------

_orchestrator_instance: Optional[VoiceOrchestrator] = None


def get_voice_orchestrator() -> VoiceOrchestrator:
    """Returns singleton VoiceOrchestrator instance."""
    global _orchestrator_instance
    if _orchestrator_instance is None:
        _orchestrator_instance = VoiceOrchestrator()
    return _orchestrator_instance
