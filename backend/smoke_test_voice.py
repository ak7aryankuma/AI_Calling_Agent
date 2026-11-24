"""
smoke_test_voice.py — EstateVoice AI Phase 9 Local Smoke Test

Verifies the local voice engine offline:
1. STT service initialization & model check (faster-whisper)
2. TTS service initialization & model check (Piper ONNX)
3. Synthesis of text into a valid WAV file
4. WAV header and data structure verification
5. Transcription of synthesized WAV through the STT pipeline
"""

import os
import sys
import tempfile
import wave

# Ensure backend root in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.stt_service import get_stt_service
from app.services.tts_service import get_tts_service
from app.services.voice_service import get_voice_service


def run_smoke_test():
    print("=" * 60)
    print("EstateVoice AI — Phase 9 Voice Engine Smoke Test")
    print("=" * 60)

    # 1. Initialize services
    print("[1/5] Checking service initialisation...")
    voice_svc = get_voice_service()
    stt = get_stt_service()
    tts = get_tts_service()
    print("      STT Service:", stt.model_name, f"({stt.device}, {stt.compute_type})")
    print("      TTS Service:", tts.engine_name, f"({tts.model_path})")

    # 2. Check component availability
    print("[2/5] Testing component availability...")
    stt_ok = stt.is_available()
    tts_ok = tts.is_available()
    print(f"      STT Available: {stt_ok}")
    print(f"      TTS Available: {tts_ok}")
    assert stt_ok, "STT service failed to load"
    assert tts_ok, "TTS service failed to load"

    # 3. Synthesize test sentence to WAV
    test_phrase = "Welcome to EstateVoice Realty in Dubai."
    print(f"[3/5] Synthesizing speech: '{test_phrase}'...")
    tmp_wav = tempfile.mktemp(suffix=".wav")
    try:
        synth_res = tts.synthesize(test_phrase, output_path=tmp_wav)
        assert synth_res.status == "ok", f"Synthesis failed: {synth_res.error}"
        print(f"      Audio generated: {synth_res.file_size_bytes} bytes, duration: {synth_res.duration_seconds}s")
        assert os.path.exists(tmp_wav), "Target WAV file was not written"

        # 4. Verify WAV file structure
        print("[4/5] Verifying WAV audio structure...")
        with wave.open(tmp_wav, "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sample_width = wf.getsampwidth()
            frames = wf.getnframes()
            print(f"      Channels: {channels}, Sample Rate: {sample_rate} Hz, Width: {sample_width * 8}-bit, Frames: {frames}")
            assert channels == 1, f"Expected mono audio, got {channels} channels"
            assert sample_width == 2, f"Expected 16-bit audio, got {sample_width} bytes"
            assert frames > 0, "Audio file has no frames"

        # 5. Transcribe generated WAV back to text
        print("[5/5] Transcribing generated WAV through STT interface...")
        trans_res = stt.transcribe(tmp_wav)
        assert trans_res.status == "ok", f"Transcription failed: {trans_res.error}"
        print(f"      Transcribed Text: '{trans_res.text}'")
        print(f"      Detected Language: {trans_res.language} (p={trans_res.language_probability})")
        print(f"      Execution Latency: {trans_res.execution_seconds}s")
        assert len(trans_res.text) > 0, "Transcription returned empty text"

    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass

    print("=" * 60)
    print("ALL 5 SMOKE TEST STEPS PASSED SUCCESSFULLY (100% LOCAL, $0)!")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_test()
