"""
smoke_test_voice_agent.py — EstateVoice AI Phase 10 Local End-to-End Smoke Test

Validates complete local voice agent loop using actual local models:
1. Synthesizes a real user question audio file via local Piper TTS.
2. Feeds the synthesized WAV into VoiceOrchestrator.
3. Transcribes user speech via local faster-whisper.
4. Executes LangGraph turn with property search tool and RAG context.
5. Synthesizes agent reply back to playable WAV audio via local Piper TTS.
6. Verifies multi-turn state continuation with persisted conversation_id.

100% Free & Local ($0).
"""

import os
import sys
import tempfile
import time

# Ensure backend root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.voice_orchestrator import get_voice_orchestrator
from app.services.voice_service import get_voice_service


def run_voice_agent_smoke_test():
    print("=" * 70)
    print("EstateVoice AI — Phase 10 Voice Agent Local End-to-End Smoke Test")
    print("=" * 70)

    voice_svc = get_voice_service()
    orchestrator = get_voice_orchestrator()

    # 1. Check local models readiness
    print("[1/5] Verifying local voice engines (STT & TTS)...")
    health = voice_svc.get_voice_health()
    print(f"      STT Status : {health.stt_status} ({health.stt_model} on {health.stt_device})")
    print(f"      TTS Status : {health.tts_status} ({health.tts_engine} at {health.tts_model_path})")
    assert health.stt_status == "ready", "STT engine not ready"
    assert health.tts_status == "ready", "TTS engine not ready"

    # 2. Synthesize test audio of a user query
    user_prompt = "What two bedroom apartments are available in Dubai Marina?"
    print(f"[2/5] Generating real test speech audio: '{user_prompt}'...")
    tmp_input_wav = tempfile.mktemp(prefix="smoke_input_", suffix=".wav")
    try:
        synth_input = voice_svc.synthesize_speech(user_prompt, output_path=tmp_input_wav)
        assert synth_input.status == "ok", f"Input audio synthesis failed: {synth_input.error}"
        print(f"      Generated {synth_input.file_size_bytes} bytes of WAV audio ({synth_input.duration_seconds}s)")

        # 3. Process Turn 1 through Voice Orchestrator
        print("[3/5] Processing Turn 1 (Audio -> faster-whisper -> LangGraph Agent -> Piper TTS)...")
        t0 = time.perf_counter()
        turn1 = orchestrator.process_voice_turn(
            audio_input=tmp_input_wav,
            synthesize_audio=True,
        )
        t_elapsed = time.perf_counter() - t0
        print(f"      Turn 1 Completed in {t_elapsed:.2f}s")
        print(f"      Assigned Conv ID : {turn1.conversation_id}")
        print(f"      STT Transcript   : '{turn1.transcript}'")
        print(f"      Detected Intent  : {turn1.intent}")
        print(f"      Tools Executed   : {turn1.tools_used}")
        print(f"      Agent Response   : {turn1.agent_response[:120]}...")
        print(f"      Playable Audio   : {len(turn1.audio_base64 or '')} chars base64 ({turn1.duration_seconds}s)")

        assert turn1.status == "ok", f"Turn 1 failed: {turn1.error}"
        assert turn1.conversation_id is not None
        assert len(turn1.transcript) > 0, "Empty transcript"
        assert len(turn1.agent_response) > 0, "Empty agent response"
        assert turn1.audio_base64 is not None, "Missing synthesized audio"

        # 4. Process Turn 2 (Multi-turn continuation with the same conversation ID)
        print("[4/5] Processing Turn 2 (Continuation with conversation_id)...")
        followup_prompt = "Tell me more about the first apartment."
        synth_followup = voice_svc.synthesize_speech(followup_prompt, output_path=tmp_input_wav)
        assert synth_followup.status == "ok"

        turn2 = orchestrator.process_voice_turn(
            audio_input=tmp_input_wav,
            conversation_id=turn1.conversation_id,
            synthesize_audio=True,
        )
        print(f"      Turn 2 Conv ID   : {turn2.conversation_id}")
        print(f"      STT Transcript   : '{turn2.transcript}'")
        print(f"      Agent Response   : {turn2.agent_response[:120]}...")
        assert turn2.status == "ok", f"Turn 2 failed: {turn2.error}"
        assert turn2.conversation_id == turn1.conversation_id, "Conversation ID was not preserved across turns"

        # 5. Process Text Fallback Turn
        print("[5/5] Processing Turn 3 (Text Fallback with audio synthesis)...")
        turn3 = orchestrator.process_voice_turn(
            text_input="What documents are needed to rent?",
            conversation_id=turn1.conversation_id,
            synthesize_audio=True,
        )
        print(f"      Turn 3 Conv ID   : {turn3.conversation_id}")
        print(f"      Agent Response   : {turn3.agent_response[:120]}...")
        assert turn3.status == "ok"
        assert turn3.audio_base64 is not None

    finally:
        if os.path.exists(tmp_input_wav):
            try:
                os.remove(tmp_input_wav)
            except Exception:
                pass

    print("=" * 70)
    print("ALL 5 SMOKE TEST STEPS PASSED SUCCESSFULLY (100% LOCAL & FREE)!")
    print("=" * 70)


if __name__ == "__main__":
    run_voice_agent_smoke_test()
