"""
stt_eval_harness.py — EstateVoice AI Phase 14.4

STT Evaluation Harness for calculating:
- Word Error Rate (WER)
- Character Error Rate (CER)
- Exact Phone-Number Accuracy
- Exact Customer Name Accuracy

Accepts real human speech clips (.wav/.mp3) + reference transcripts in a manifest.
If no human audio clips are loaded, truthfully reports:
`STT accuracy: not yet measured`
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _levenshtein_distance(seq1: List[str], seq2: List[str]) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1],  # substitution
                )
    return dp[n][m]


def calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculate Word Error Rate (WER) between reference and hypothesis."""
    ref_words = re.sub(r"[^\w\s]", "", reference.lower()).split()
    hyp_words = re.sub(r"[^\w\s]", "", hypothesis.lower()).split()

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    edit_dist = _levenshtein_distance(ref_words, hyp_words)
    return min(1.0, edit_dist / len(ref_words))


def calculate_cer(reference: str, hypothesis: str) -> float:
    """Calculate Character Error Rate (CER) between reference and hypothesis."""
    ref_chars = list(re.sub(r"\s+", "", reference.lower()))
    hyp_chars = list(re.sub(r"\s+", "", hypothesis.lower()))

    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0

    edit_dist = _levenshtein_distance(ref_chars, hyp_chars)
    return min(1.0, edit_dist / len(ref_chars))


@dataclass
class STTClipResult:
    clip_id: str
    audio_path: str
    reference_transcript: str
    hypothesis_transcript: str
    wer: float
    cer: float
    reference_phone: Optional[str] = None
    extracted_phone: Optional[str] = None
    phone_exact_match: Optional[bool] = None
    reference_name: Optional[str] = None
    extracted_name: Optional[str] = None
    name_exact_match: Optional[bool] = None
    duration_sec: float = 0.0
    inference_time_sec: float = 0.0


def evaluate_stt_batch(
    manifest_path: Optional[str] = None,
    samples: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a batch of audio clips against reference transcripts.
    If no valid audio files or manifest exist, returns truthful status:
    'STT accuracy: not yet measured'
    """
    items: List[Dict[str, Any]] = []

    if samples:
        items = samples
    elif manifest_path and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data.get("samples") or data if isinstance(data, list) else []
        except Exception as exc:
            logger.warning(f"Failed to read STT manifest {manifest_path}: {exc}")

    # Check for actual audio files
    valid_items = [
        item for item in items
        if item.get("audio_path") and os.path.exists(item["audio_path"])
    ]

    if not valid_items:
        return {
            "status": "not_yet_measured",
            "message": "STT accuracy: not yet measured",
            "total_clips": len(items),
            "valid_clips_found": 0,
            "mean_wer": None,
            "mean_cer": None,
            "phone_exact_match_rate": None,
            "name_exact_match_rate": None,
            "results": [],
        }

    from app.services.voice_service import get_voice_service
    from app.services.contact_extractor import extract_name, extract_phone_number
    import time

    voice_service = get_voice_service()
    results: List[STTClipResult] = []

    total_wer = 0.0
    total_cer = 0.0
    phone_matches = 0
    phone_eval_count = 0
    name_matches = 0
    name_eval_count = 0

    for idx, item in enumerate(valid_items):
        audio_p = item["audio_path"]
        ref_text = item.get("reference_transcript", "")
        ref_phone = item.get("reference_phone")
        ref_name = item.get("reference_name")

        t0 = time.perf_counter()
        stt_res = voice_service.transcribe_audio(audio_p)
        elapsed = time.perf_counter() - t0
        hyp_text = stt_res.text if stt_res.status == "ok" else ""

        wer = calculate_wer(ref_text, hyp_text)
        cer = calculate_cer(ref_text, hyp_text)
        total_wer += wer
        total_cer += cer

        # Phone extraction test
        extracted_phone = extract_phone_number(hyp_text)
        phone_match = None
        if ref_phone:
            phone_eval_count += 1
            ref_digits = re.sub(r"\D", "", ref_phone)
            hyp_digits = re.sub(r"\D", "", extracted_phone or "")
            phone_match = (ref_digits == hyp_digits) and bool(ref_digits)
            if phone_match:
                phone_matches += 1

        # Name extraction test
        extracted_name = extract_name(hyp_text)
        name_match = None
        if ref_name:
            name_eval_count += 1
            clean_ref = ref_name.strip().lower()
            clean_hyp = (extracted_name or "").strip().lower()
            name_match = (clean_ref == clean_hyp) and bool(clean_ref)
            if name_match:
                name_matches += 1

        results.append(
            STTClipResult(
                clip_id=item.get("clip_id", f"clip_{idx:03d}"),
                audio_path=audio_p,
                reference_transcript=ref_text,
                hypothesis_transcript=hyp_text,
                wer=round(wer, 4),
                cer=round(cer, 4),
                reference_phone=ref_phone,
                extracted_phone=extracted_phone,
                phone_exact_match=phone_match,
                reference_name=ref_name,
                extracted_name=extracted_name,
                name_exact_match=name_match,
                duration_sec=getattr(stt_res, "duration_seconds", 0.0),
                inference_time_sec=round(elapsed, 3),
            )
        )

    n = len(valid_items)
    return {
        "status": "evaluated",
        "total_clips": n,
        "mean_wer": round(total_wer / n, 4) if n > 0 else 0.0,
        "mean_cer": round(total_cer / n, 4) if n > 0 else 0.0,
        "phone_exact_match_rate": round(phone_matches / phone_eval_count, 4) if phone_eval_count > 0 else None,
        "name_exact_match_rate": round(name_matches / name_eval_count, 4) if name_eval_count > 0 else None,
        "results": [r.__dict__ for r in results],
    }
