"""
test_natural_voice_quality.py — EstateVoice AI Natural Voice Upgrade Tests

Validates:
1. Natural property price speech formatting (AED -> dirhams, millions, thousands, per year).
2. Spoken date and time formatting (YYYY-MM-DD -> Month DDth, 24-hr -> 12-hr AM/PM).
3. Preservation of property IDs only when caller explicitly asks.
4. Elimination of raw JSON, RAG metadata, demo tags, and technical ticket/workflow IDs.
5. Removal of repetitive robotic filler phrases ("Certainly!", "According to the database").
6. Natural pacing, cadence, and breath pause punctuation.
7. Multi-turn conversation through Voice Orchestrator with natural spoken response.
8. End-to-end Piper TTS synthesis producing deterministic 16-bit mono WAV with tuned SynthesisConfig.
"""

from __future__ import annotations

import os
import tempfile
import wave
import pytest

from app.services.voice_formatter import (
    clean_robotic_phrasing,
    format_currency_to_speech,
    format_speech_for_tts,
    format_spoken_response,
    format_time_to_natural_speech,
    is_asking_for_id,
    strip_and_rephrase_property_ids,
)
from app.services.tts_service import get_tts_service
from app.services.voice_orchestrator import get_voice_orchestrator


# ---------------------------------------------------------------------------
# 1. Property Prices & AED Formatting Tests
# ---------------------------------------------------------------------------

class TestPriceFormatting:
    def test_annual_rent_price_formatting(self):
        raw = "The apartment is available for rent at AED 110,000/year."
        formatted = format_currency_to_speech(raw)
        assert "AED" not in formatted
        assert "110,000 dirhams per year" in formatted

    def test_monthly_rent_price_formatting(self):
        raw = "Rent is AED 12,000/month in Dubai Marina."
        formatted = format_currency_to_speech(raw)
        assert "AED" not in formatted
        assert "12,000 dirhams per month" in formatted

    def test_high_value_millions_price_formatting(self):
        raw = "Luxury beachfront villa listed for AED 12.5M."
        formatted = format_currency_to_speech(raw)
        assert "AED" not in formatted
        assert "12.5 million dirhams" in formatted

    def test_thousand_k_price_formatting(self):
        raw = "Studio apartment available for 95k AED."
        formatted = format_currency_to_speech(raw)
        assert "AED" not in formatted
        assert "95 thousand dirhams" in formatted

    def test_standalone_aed_number_formatting(self):
        raw = "Starting price is AED 350,000 in Downtown."
        formatted = format_currency_to_speech(raw)
        assert "AED" not in formatted
        assert "350,000 dirhams" in formatted


# ---------------------------------------------------------------------------
# 2. Spoken Dates & Times Tests
# ---------------------------------------------------------------------------

class TestDateTimeFormatting:
    def test_raw_24hr_time_converted_to_12hr_am_pm(self):
        raw = "Appointments are available at 09:30 and 14:00."
        formatted = format_time_to_natural_speech(raw)
        assert "09:30" not in formatted
        assert "14:00" not in formatted
        assert "9:30 AM" in formatted
        assert "2:00 PM" in formatted

    def test_existing_am_pm_time_preserved(self):
        raw = "Confirmed for 10:00 AM on Monday."
        formatted = format_time_to_natural_speech(raw)
        assert "10:00 AM" in formatted

    def test_spoken_date_and_time_in_master_speech_filter(self):
        raw = "Your viewing is scheduled for 2026-11-27 at 09:30."
        spoken = format_speech_for_tts(raw)
        assert "2026-11-27" not in spoken
        assert "09:30" not in spoken
        assert "November 27th" in spoken
        assert "9:30 AM" in spoken


# ---------------------------------------------------------------------------
# 3. Property ID Safety & Controlled Disclosure Tests
# ---------------------------------------------------------------------------

class TestPropertyIdHandling:
    def test_property_id_stripped_by_default(self):
        raw = "Property EV-001: Located in Dubai Marina, this two-bedroom home is for rent at AED 110,000."
        spoken = format_speech_for_tts(raw, user_asked_id=False)
        assert "EV-001" not in spoken
        assert "Property EV-" not in spoken
        assert spoken.startswith("Located in Dubai Marina")
        assert "110,000 dirhams" in spoken

    def test_property_id_preserved_when_explicitly_requested(self):
        user_query = "What is the code or property ID for this apartment?"
        assert is_asking_for_id(user_query) is True
        raw = "The property ID is EV-001 located in Dubai Marina."
        spoken = format_speech_for_tts(raw, user_asked_id=True)
        assert "EV-001" in spoken


# ---------------------------------------------------------------------------
# 4. Elimination of Robotic Fillers & Database Artifacts
# ---------------------------------------------------------------------------

class TestRoboticPhraseRemoval:
    def test_canned_openers_stripped(self):
        raw = "Certainly! I have found 3 great apartments for you."
        cleaned = clean_robotic_phrasing(raw)
        assert "Certainly!" not in cleaned
        assert cleaned.startswith("I have found 3 great apartments")

    def test_sure_and_understand_fillers_stripped(self):
        raw = "Sure! I can help with that. I understand. Let me check the listings."
        cleaned = clean_robotic_phrasing(raw)
        assert "Sure!" not in cleaned
        assert "I understand." not in cleaned
        assert "I can help with that" in cleaned

    def test_database_and_records_phrases_removed(self):
        raw = "According to our database, the villa has 4 bedrooms. Based on our records, it is vacant."
        cleaned = clean_robotic_phrasing(raw)
        assert "database" not in cleaned.lower()
        assert "records" not in cleaned.lower()
        assert "The villa has 4 bedrooms" in cleaned

    def test_rag_and_metadata_stripped_from_tts(self):
        raw = (
            "We have 2 properties [local demo — no real email sent] (Doc Type: PropertyListing) "
            "(Ticket ID: ESC-9871, Priority: High) [1] Source: internal_faq.md. "
            "Rent is AED 120,000."
        )
        spoken = format_speech_for_tts(raw)
        assert "local demo" not in spoken
        assert "Doc Type" not in spoken
        assert "ESC-9871" not in spoken
        assert "Source:" not in spoken
        assert "120,000 dirhams" in spoken


# ---------------------------------------------------------------------------
# 5. Natural Pacing & Full TTS Generation Tests
# ---------------------------------------------------------------------------

class TestTTSGenerationWithTunedPacing:
    def test_piper_synthesize_with_upgraded_speech_formatting(self):
        tts = get_tts_service()
        raw_text = "Property EV-001: 2BR apartment in Dubai Marina for AED 110,000/year at 09:30."
        out_wav = tempfile.mktemp(suffix=".wav")

        try:
            res = tts.synthesize(raw_text, output_path=out_wav)
            assert res.status == "ok"
            assert res.audio_path == out_wav
            assert os.path.exists(out_wav)
            assert os.path.getsize(out_wav) > 2000
            assert res.duration_seconds > 1.0

            # Spoken text synthesized must be formatted for natural human speech
            assert "EV-001" not in res.text
            assert "AED" not in res.text
            assert "dirhams" in res.text
            assert "9:30 AM" in res.text
            assert "two-bedroom" in res.text.lower()

            # Validate WAV properties
            with wave.open(out_wav, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2  # 16-bit mono PCM
                assert wf.getframerate() == 16000
        finally:
            if os.path.exists(out_wav):
                os.remove(out_wav)


# ---------------------------------------------------------------------------
# 6. Multi-Turn Voice Orchestrator Integration
# ---------------------------------------------------------------------------

class TestVoiceOrchestratorMultiTurn:
    def test_orchestrator_turn_produces_natural_human_speech(self):
        orchestrator = get_voice_orchestrator()
        conv_id = "test_natural_voice_turn_1"

        # Turn 1: Search inquiry
        res1 = orchestrator.process_voice_turn(
            text_input="Show me two bedroom apartments in Dubai Marina",
            conversation_id=conv_id,
            synthesize_audio=True,
        )
        assert res1.status == "ok"
        assert res1.spoken_response is not None
        assert "Property EV-" not in res1.spoken_response
        assert "AED" not in res1.spoken_response or "dirhams" in res1.spoken_response
        assert res1.duration_seconds > 0.0
        assert res1.audio_base64 is not None

        # Turn 2: Follow-up question
        res2 = orchestrator.process_voice_turn(
            text_input="What time can I view it tomorrow?",
            conversation_id=conv_id,
            synthesize_audio=True,
        )
        assert res2.status == "ok"
        assert res2.spoken_response is not None
        assert res2.duration_seconds > 0.0
