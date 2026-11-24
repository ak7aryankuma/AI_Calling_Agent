"""
benchmark_voice.py — Natural Voice Upgrade Benchmark
Measures TTS synthesis latency, audio duration, and Real-Time Factor (RTF)
comparing raw baseline speech vs upgraded natural human voice presentation.
"""

import time
import os
import wave
import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig

from app.services.voice_formatter import format_speech_for_tts, clean_robotic_phrasing

MODEL_PATH = "data/models/piper/en/en_US/lessac/low/en_US-lessac-low.onnx"

BENCHMARK_PROMPTS = [
    {
        "name": "Single Property",
        "raw": "Property EV-001: Located in Dubai Marina, this 2BR apartment is furnished and available for rent at AED 110,000/year. Would you like to schedule a viewing?",
    },
    {
        "name": "Two Properties Comparison",
        "raw": "Certainly! According to our database, I found two 2BR apartments for you. The first is in Jumeirah for AED 300,000 and is furnished, and the second is in Al Barsha for AED 90,000 and is unfurnished. Which property do you prefer?",
    },
    {
        "name": "Appointment Confirmation",
        "raw": "Your viewing appointment on 2026-11-27 at 09:30 has been confirmed! Please arrive 5 minutes early with Emirates ID.",
    },
    {
        "name": "Alternative Time Slots",
        "raw": "Sorry, that slot is not available. We have openings on 2026-11-28 at 10:00, 11:30, or 14:00. Would one of those work for you?",
    },
    {
        "name": "High-Value Luxury Listing",
        "raw": "We have an ultra-luxury 4BR villa on Palm Jumeirah available for AED 12.5M with private beach access. Would you like more details?",
    },
]

def run_benchmark():
    print("=" * 70)
    print("ESTATEVOICE AI — NATURAL HUMAN VOICE UPGRADE BENCHMARK")
    print("=" * 70)

    voice = PiperVoice.load(MODEL_PATH)
    sample_rate = voice.config.sample_rate

    # Baseline configuration
    baseline_cfg = SynthesisConfig(length_scale=1.0)
    # Upgraded natural consultant configuration
    upgraded_cfg = SynthesisConfig(length_scale=1.06, noise_scale=0.667, noise_w_scale=0.8)

    print(f"Model: {MODEL_PATH}")
    print(f"Sample Rate: {sample_rate} Hz\n")

    baseline_latencies = []
    baseline_durations = []
    upgraded_latencies = []
    upgraded_durations = []

    for item in BENCHMARK_PROMPTS:
        name = item["name"]
        raw_text = item["raw"]
        upgraded_text = format_speech_for_tts(raw_text)

        # 1. Benchmark Baseline
        t0 = time.perf_counter()
        samples_base = 0
        for chunk in voice.synthesize(raw_text, syn_config=baseline_cfg):
            if hasattr(chunk, "audio_float_array"):
                samples_base += len(chunk.audio_float_array)
        t_base = (time.perf_counter() - t0) * 1000  # ms
        dur_base = samples_base / sample_rate
        rtf_base = (t_base / 1000) / dur_base if dur_base > 0 else 0

        # 2. Benchmark Upgraded
        t1 = time.perf_counter()
        samples_upg = 0
        for chunk in voice.synthesize(upgraded_text, syn_config=upgraded_cfg):
            if hasattr(chunk, "audio_float_array"):
                samples_upg += len(chunk.audio_float_array)
        t_upg = (time.perf_counter() - t1) * 1000  # ms
        dur_upg = samples_upg / sample_rate
        rtf_upg = (t_upg / 1000) / dur_upg if dur_upg > 0 else 0

        baseline_latencies.append(t_base)
        baseline_durations.append(dur_base)
        upgraded_latencies.append(t_upg)
        upgraded_durations.append(dur_upg)

        print(f"Prompt: [{name}]")
        print(f"  Raw Text     : {raw_text}")
        print(f"  Upgraded Spoken: {upgraded_text}")
        print(f"  Baseline     : Latency={t_base:.1f}ms | Audio={dur_base:.2f}s | RTF={rtf_base:.3f}")
        print(f"  Upgraded     : Latency={t_upg:.1f}ms | Audio={dur_upg:.2f}s | RTF={rtf_upg:.3f}")
        print("-" * 70)

    avg_base_lat = np.mean(baseline_latencies)
    avg_base_dur = np.mean(baseline_durations)
    avg_upg_lat = np.mean(upgraded_latencies)
    avg_upg_dur = np.mean(upgraded_durations)

    print("\nBENCHMARK SUMMARY:")
    print(f"  Baseline Avg Latency : {avg_base_lat:.1f} ms | Avg Audio Duration: {avg_base_dur:.2f} s | Avg RTF: {(avg_base_lat/1000)/avg_base_dur:.3f}")
    print(f"  Upgraded Avg Latency : {avg_upg_lat:.1f} ms | Avg Audio Duration: {avg_upg_dur:.2f} s | Avg RTF: {(avg_upg_lat/1000)/avg_upg_dur:.3f}")
    print(f"  Pacing Adjustment    : +{((avg_upg_dur - avg_base_dur)/avg_base_dur)*100:.1f}% duration (comfortable consultant cadence)")
    print("=" * 70)

if __name__ == "__main__":
    run_benchmark()
