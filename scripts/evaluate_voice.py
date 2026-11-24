"""
evaluate_voice.py — EstateVoice AI Phase 9 Benchmark

Comprehensive evaluation of local Voice Engine (STT & TTS):
- STT service availability and transcription performance
- TTS service availability, format validation, and synthesis speed
- Error handling (empty files, missing files, invalid text)
- End-to-end speech round-trip (Text -> TTS -> WAV -> STT -> Transcript)
- REST API endpoint verification
- Local-only execution ($0, zero external inference or cloud APIs)

Saves results to data/phase9_voice_evaluation_results.json without
modifying any previous phase baselines.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from typing import Any, Dict, List

# Ensure backend root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.stt_service import get_stt_service
from app.services.tts_service import get_tts_service
from app.services.voice_service import get_voice_service


def _create_synthetic_tone(duration: float = 1.0, sample_rate: int = 16000) -> str:
    tmp_fd, path = tempfile.mkstemp(prefix="eval_tone_", suffix=".wav")
    os.close(tmp_fd)
    t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
    audio = (np.sin(2 * np.pi * 440 * t) * 16384).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    return path


def run_voice_benchmark() -> Dict[str, Any]:
    print("=" * 70)
    print("EstateVoice AI — Phase 9 Local Voice Engine Benchmark (15 Scenarios)")
    print("=" * 70)

    results: List[Dict[str, Any]] = []
    client = TestClient(app)
    stt = get_stt_service()
    tts = get_tts_service()
    voice_svc = get_voice_service()

    # -----------------------------------------------------------------------
    # Scenario 1: STT Service Availability
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    stt_ok = stt.is_available()
    passed1 = stt_ok is True
    results.append({
        "scenario_id": 1,
        "name": "Local STT (faster-whisper) Availability",
        "category": "STT",
        "passed": passed1,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Model: {stt.model_name}, Device: {stt.device}, Available: {stt_ok}",
    })

    # -----------------------------------------------------------------------
    # Scenario 2: TTS Service Availability
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    tts_ok = tts.is_available()
    passed2 = tts_ok is True
    results.append({
        "scenario_id": 2,
        "name": "Local TTS (Piper ONNX) Availability",
        "category": "TTS",
        "passed": passed2,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Engine: {tts.engine_name}, Model Path: {tts.model_path}, Available: {tts_ok}",
    })

    # -----------------------------------------------------------------------
    # Scenario 3: TTS Speech Synthesis to Valid WAV
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    tmp_wav = tempfile.mktemp(suffix=".wav")
    synth_res = tts.synthesize("Welcome to EstateVoice Realty in Dubai Marina.", output_path=tmp_wav)
    passed3 = (synth_res.status == "ok" and os.path.exists(tmp_wav)
               and synth_res.file_size_bytes > 1000 and synth_res.duration_seconds > 1.0)
    results.append({
        "scenario_id": 3,
        "name": "Text to Speech Synthesis to WAV",
        "category": "TTS",
        "passed": passed3,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Bytes: {synth_res.file_size_bytes}, Duration: {synth_res.duration_seconds}s",
    })

    # -----------------------------------------------------------------------
    # Scenario 4: WAV Audio Format Validity
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    with wave.open(tmp_wav, "rb") as wf:
        n_ch = wf.getnchannels()
        s_rate = wf.getframerate()
        s_width = wf.getsampwidth()
        n_frames = wf.getnframes()
    passed4 = (n_ch == 1 and s_rate == 16000 and s_width == 2 and n_frames > 0)
    results.append({
        "scenario_id": 4,
        "name": "Synthesized WAV Format Verification (16kHz, 16-bit, Mono)",
        "category": "TTS",
        "passed": passed4,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Channels: {n_ch}, Rate: {s_rate}Hz, Width: {s_width * 8}-bit, Frames: {n_frames}",
    })

    # -----------------------------------------------------------------------
    # Scenario 5: Multi-Sentence Synthesis
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    long_text = "Are you looking to buy or rent? We have villas in Palm Jumeirah and apartments in Downtown."
    synth_multi = tts.synthesize(long_text)
    passed5 = (synth_multi.status == "ok" and synth_multi.duration_seconds > 2.5)
    if synth_multi.audio_path and os.path.exists(synth_multi.audio_path):
        os.remove(synth_multi.audio_path)
    results.append({
        "scenario_id": 5,
        "name": "Multi-Sentence Speech Synthesis",
        "category": "TTS",
        "passed": passed5,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Duration: {synth_multi.duration_seconds}s, Engine: {synth_multi.engine_used}",
    })

    # -----------------------------------------------------------------------
    # Scenario 6: Base64 Audio Output Generation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    synth_b64 = tts.synthesize("Confirmation email has been sent.", return_base64=True)
    passed6 = (synth_b64.status == "ok" and synth_b64.audio_base64 is not None
               and len(synth_b64.audio_base64) > 1000)
    if synth_b64.audio_path and os.path.exists(synth_b64.audio_path):
        os.remove(synth_b64.audio_path)
    results.append({
        "scenario_id": 6,
        "name": "Base64 Audio Output Serialization",
        "category": "TTS",
        "passed": passed6,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Base64 Length: {len(synth_b64.audio_base64 or '')} chars",
    })

    # -----------------------------------------------------------------------
    # Scenario 7: Empty Text Rejection
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    err_empty = tts.synthesize("   ")
    passed7 = err_empty.status == "error" and "empty" in (err_empty.error or "").lower()
    results.append({
        "scenario_id": 7,
        "name": "Empty Text Input Error Handling",
        "category": "Error Handling",
        "passed": passed7,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Correctly rejected: {err_empty.error}",
    })

    # -----------------------------------------------------------------------
    # Scenario 8: End-to-End Audio Round-Trip (TTS -> STT)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    roundtrip_text = "I want to rent a two bedroom apartment in Dubai Marina."
    rt_wav = tempfile.mktemp(suffix=".wav")
    try:
        tts.synthesize(roundtrip_text, output_path=rt_wav)
        trans_res = stt.transcribe(rt_wav)
        passed8 = (trans_res.status == "ok" and len(trans_res.text) > 0
                   and any(w in trans_res.text.lower() for w in ["rent", "apartment", "dubai", "marina"]))
    finally:
        if os.path.exists(rt_wav):
            os.remove(rt_wav)
    results.append({
        "scenario_id": 8,
        "name": "End-to-End Voice Round-Trip (TTS -> STT)",
        "category": "Round-Trip",
        "passed": passed8,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Original: '{roundtrip_text}' -> Transcribed: '{trans_res.text}'",
    })

    # -----------------------------------------------------------------------
    # Scenario 9: Synthetic Pure Tone Transcription Handling
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    tone_wav = _create_synthetic_tone(duration=1.0)
    try:
        res_tone = stt.transcribe(tone_wav)
        passed9 = res_tone.status == "ok"
    finally:
        if os.path.exists(tone_wav):
            os.remove(tone_wav)
    results.append({
        "scenario_id": 9,
        "name": "Synthetic Tone Audio Transcription Robustness",
        "category": "STT",
        "passed": passed9,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Duration: {res_tone.duration_seconds}s, Status: {res_tone.status}",
    })

    # -----------------------------------------------------------------------
    # Scenario 10: Missing Audio File Error Handling
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    err_missing = stt.transcribe("non_existent_audio_path.wav")
    passed10 = err_missing.status == "error" and "does not exist" in (err_missing.error or "").lower()
    results.append({
        "scenario_id": 10,
        "name": "Missing Audio File Error Handling",
        "category": "Error Handling",
        "passed": passed10,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Correctly handled: {err_missing.error}",
    })

    # -----------------------------------------------------------------------
    # Scenario 11: Empty Audio File Error Handling
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    tmp_fd_e, empty_wav = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd_e)
    try:
        err_empty_file = stt.transcribe(empty_wav)
        passed11 = err_empty_file.status == "error" and "empty" in (err_empty_file.error or "").lower()
    finally:
        if os.path.exists(empty_wav):
            os.remove(empty_wav)
    results.append({
        "scenario_id": 11,
        "name": "Empty Audio File Error Handling",
        "category": "Error Handling",
        "passed": passed11,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Correctly handled: {err_empty_file.error}",
    })

    # -----------------------------------------------------------------------
    # Scenario 12: Unified Voice Health Diagnostic API
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    health_api = client.get("/voice/health")
    passed12 = (health_api.status_code == 200
                and health_api.json().get("stt_status") == "ready"
                and health_api.json().get("tts_status") == "ready")
    results.append({
        "scenario_id": 12,
        "name": "REST API Voice Health Diagnostic (/voice/health)",
        "category": "REST API",
        "passed": passed12,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"STT: {health_api.json().get('stt_status')}, TTS: {health_api.json().get('tts_status')}",
    })

    # -----------------------------------------------------------------------
    # Scenario 13: REST API Speech Synthesis Endpoint
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    synth_api = client.post("/voice/synthesize", json={"text": "Your viewing appointment is confirmed for tomorrow."})
    passed13 = (synth_api.status_code == 200
                and synth_api.json().get("status") == "ok"
                and synth_api.json().get("audio_base64") is not None)
    results.append({
        "scenario_id": 13,
        "name": "REST API Speech Synthesis Endpoint (/voice/synthesize)",
        "category": "REST API",
        "passed": passed13,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Status: {synth_api.status_code}, Duration: {synth_api.json().get('duration_seconds')}s",
    })

    # -----------------------------------------------------------------------
    # Scenario 14: REST API Audio Streaming Endpoint
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    stream_api = client.get("/voice/synthesize/audio?text=Hello%20Dubai")
    passed14 = (stream_api.status_code == 200
                and stream_api.headers.get("content-type") == "audio/wav"
                and len(stream_api.content) > 1000)
    results.append({
        "scenario_id": 14,
        "name": "REST API Audio Stream Endpoint (/voice/synthesize/audio)",
        "category": "REST API",
        "passed": passed14,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Status: {stream_api.status_code}, Bytes: {len(stream_api.content)}",
    })

    # -----------------------------------------------------------------------
    # Scenario 15: REST API Audio Upload & Transcription Endpoint
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    with open(tmp_wav, "rb") as f:
        trans_api = client.post(
            "/voice/transcribe?language=en",
            files={"file": ("test_eval.wav", f, "audio/wav")},
        )
    passed15 = (trans_api.status_code == 200
                and trans_api.json().get("status") == "ok"
                and trans_api.json().get("model_used") == "tiny.en")
    results.append({
        "scenario_id": 15,
        "name": "REST API Audio Upload & Transcription (/voice/transcribe)",
        "category": "REST API",
        "passed": passed15,
        "latency_seconds": round(time.perf_counter() - t0, 4),
        "details": f"Status: {trans_api.status_code}, Model: {trans_api.json().get('model_used')}",
    })

    # Cleanup Scenario 3 WAV
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    total_scenarios = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    pass_rate = round((passed_count / total_scenarios) * 100, 1)

    print("\nBenchmark Results Summary:")
    print("-" * 70)
    for r in results:
        status_str = "PASS" if r["passed"] else "FAIL"
        print(f"[{status_str}] Scenario {r['scenario_id']:02d}: {r['name']} ({r['latency_seconds']}s)")
        print(f"       Details: {r['details']}")
    print("-" * 70)
    print(f"Total: {passed_count}/{total_scenarios} Passed ({pass_rate}%)")
    print("=" * 70)

    summary_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 9: Local Voice Engine (STT & TTS)",
        "stt_engine": "faster-whisper",
        "stt_model": stt.model_name,
        "stt_device": stt.device,
        "stt_compute_type": stt.compute_type,
        "tts_engine": tts.engine_name,
        "tts_model_path": tts.model_path,
        "total_scenarios": total_scenarios,
        "passed_scenarios": passed_count,
        "failed_scenarios": total_scenarios - passed_count,
        "pass_rate_percentage": pass_rate,
        "scenarios": results,
    }

    output_path = os.path.join("data", "phase9_voice_evaluation_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Evaluation results successfully saved to {output_path}")

    return summary_data


if __name__ == "__main__":
    run_voice_benchmark()
