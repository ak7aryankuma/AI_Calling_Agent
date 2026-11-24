"""
test_contact_name_phone_capture.py — Regression Test Suite for Name & Phone Number Capture

Validates:
1. Deterministic phone normalization:
   - Numeric transcription ("9876543210", "+971501234567")
   - Spoken digits ("nine eight seven six five four three two one zero")
   - Spoken digits with pauses and commas ("nine eight seven, six five four, three two one zero")
   - Spaces between digits ("9 8 7 6 5 4 3 2 1 0")
   - "double" and "triple" digit multipliers ("double five", "triple seven")
   - Spoken "zero" and "oh"
   - Rejection of property search numbers as false positive phones
2. Phone validation and confirmation:
   - Digit count validation (7-15 digits)
   - Rejection of incomplete numbers (< 7 digits) with repetition prompt:
     "I want to make sure I got that right. Could you repeat your phone number one digit at a time?"
   - Phone confirmation prompt: "I heard 9876543210. Is that correct?"
   - Phone number correction ("Actually my number is 0501234567")
3. Conversational name extraction:
   - Full names ("Aryan Kumar")
   - First name only ("Aryan")
   - "My name is Aryan Kumar"
   - "You can call me Aryan"
   - "This is Aryan Kumar"
   - "I am Aryan Kumar"
   - Compound sentence: name followed by phone number
   - Name correction ("Actually my name is Aryan Sharma")
   - Non-name and filler suppression ("yes", "hello", "viewing", etc.)
4. Multi-turn conversational context:
   - Turn 1: "My name is Aryan Kumar."
   - Turn 2: "My phone number is nine eight seven six five four three two one zero."
   - Structured result preserves both: {"name": "Aryan Kumar", "phone": "9876543210"}
5. End-to-end agent turn integration with LangGraph.
"""

import pytest
from app.services.contact_extractor import (
    normalize_spoken_digits,
    validate_phone_number,
    extract_phone_number,
    extract_name,
    extract_customer_entities,
)


# ===========================================================================
# 1. Phone Normalization & Extraction Tests
# ===========================================================================

class TestPhoneNormalizationAndExtraction:
    """Tests for deterministic phone number extraction and normalization."""

    def test_numeric_phone_transcription(self):
        """Standard 10-digit numeric transcription."""
        text = "9876543210"
        extracted = extract_phone_number(text)
        assert extracted == "9876543210"

    def test_numeric_phone_with_country_code(self):
        """International format with country code."""
        text = "My phone number is +971501234567"
        extracted = extract_phone_number(text)
        assert extracted == "+971501234567"

    def test_spoken_digits(self):
        """Spoken digit words: 'nine eight seven six five four three two one zero'."""
        text = "nine eight seven six five four three two one zero"
        extracted = extract_phone_number(text)
        assert extracted == "9876543210"

    def test_spoken_digits_with_pauses_and_commas(self):
        """Spoken digit words separated by pauses and commas."""
        text = "nine eight seven, six five four, three two one zero"
        extracted = extract_phone_number(text)
        assert extracted == "9876543210"

    def test_digits_with_spaces_between_digits(self):
        """Whisper transcription with space between each digit."""
        text = "My number is 9 8 7 6 5 4 3 2 1 0"
        extracted = extract_phone_number(text)
        assert extracted == "9876543210"

    def test_double_digit_multiplier(self):
        """Spoken multiplier: 'double five' -> '55'."""
        text = "My number is nine eight seven double five four three two one zero"
        extracted = extract_phone_number(text)
        assert extracted == "9875543210"

    def test_triple_digit_multiplier(self):
        """Spoken multiplier: 'triple seven' -> '777'."""
        text = "nine eight triple seven four three two one zero"
        extracted = extract_phone_number(text)
        assert extracted == "9877743210"

    def test_spoken_zero_and_oh(self):
        """Spoken 'oh' or 'zero' for leading digits: 0501234567."""
        text = "oh five zero one two three four five six seven"
        extracted = extract_phone_number(text)
        assert extracted == "0501234567"

    def test_property_search_exclusion(self):
        """Search query numbers like '2 bedroom under 120,000 AED' must NOT extract as phone."""
        search_query = "Looking for a 2 bedroom apartment in Dubai Marina under 120,000 AED"
        extracted = extract_phone_number(search_query)
        assert extracted is None

    def test_normalize_spoken_digits_standalone(self):
        """Direct normalization function test."""
        norm = normalize_spoken_digits("plus nine seven one five zero one two three four five six seven")
        assert norm == "+971501234567"


# ===========================================================================
# 2. Phone Validation & Confirmation Tests
# ===========================================================================

class TestPhoneValidation:
    """Tests for phone validation, rejection of incomplete numbers, and confirmation prompts."""

    def test_valid_phone_number_confirmation(self):
        """Valid 10-digit number generates confirmation prompt."""
        is_valid, code, msg = validate_phone_number("9876543210")
        assert is_valid is True
        assert code == "valid"
        assert "9876543210" in msg
        assert "Is that correct?" in msg

    def test_incomplete_phone_number_rejected(self):
        """Incomplete phone number (< 7 digits) triggers repeat-digit prompt."""
        is_valid, code, msg = validate_phone_number("1234")
        assert is_valid is False
        assert code == "incomplete"
        assert "repeat your phone number one digit at a time" in msg

    def test_no_digits_rejected(self):
        """Empty or non-numeric input rejected."""
        is_valid, code, msg = validate_phone_number("")
        assert is_valid is False
        assert code == "no_digits"

    def test_too_many_digits_rejected(self):
        """More than 15 digits rejected."""
        is_valid, code, msg = validate_phone_number("123456789012345678")
        assert is_valid is False
        assert code == "too_long"

    def test_corrected_phone_number(self):
        """User corrects previously stated phone number."""
        text = "Actually my number is 0501234567"
        extracted = extract_phone_number(text)
        assert extracted == "0501234567"


# ===========================================================================
# 3. Name Extraction Tests
# ===========================================================================

class TestNameExtraction:
    """Tests for conversational name extraction."""

    def test_normal_full_name(self):
        """Full name in name collection step."""
        extracted = extract_name("Aryan Kumar", is_name_step=True)
        assert extracted == "Aryan Kumar"

    def test_first_name_only(self):
        """First name only in name collection step."""
        extracted = extract_name("Aryan", is_name_step=True)
        assert extracted == "Aryan"

    def test_my_name_is_pattern(self):
        """'My name is Aryan Kumar'."""
        extracted = extract_name("My name is Aryan Kumar")
        assert extracted == "Aryan Kumar"

    def test_you_can_call_me_pattern(self):
        """'You can call me Aryan'."""
        extracted = extract_name("You can call me Aryan")
        assert extracted == "Aryan"

    def test_this_is_pattern(self):
        """'This is Aryan Kumar'."""
        extracted = extract_name("This is Aryan Kumar")
        assert extracted == "Aryan Kumar"

    def test_i_am_pattern(self):
        """'I am Aryan Kumar'."""
        extracted = extract_name("I am Aryan Kumar")
        assert extracted == "Aryan Kumar"

    def test_name_followed_by_phone(self):
        """Sentence containing both name and phone number."""
        text = "My name is Aryan Kumar and my phone number is 9876543210"
        name = extract_name(text)
        phone = extract_phone_number(text)
        assert name == "Aryan Kumar"
        assert phone == "9876543210"

    def test_name_followed_by_spoken_phone(self):
        """Sentence containing both name and spoken phone number."""
        text = "My name is Aryan Kumar and my number is nine eight seven six five four three two one zero"
        entities = extract_customer_entities(text)
        assert entities.get("full_name") == "Aryan Kumar"
        assert entities.get("phone") == "9876543210"

    def test_correction_of_name(self):
        """User corrects their name."""
        text = "Actually my name is Aryan Sharma"
        extracted = extract_name(text)
        assert extracted == "Aryan Sharma"

    def test_filler_words_not_extracted_as_name(self):
        """Generic conversational words must not be extracted as names."""
        for word in ["Yes", "Hello", "Sure", "Dubai Marina", "Viewing", "Okay"]:
            extracted = extract_name(word, is_name_step=False)
            assert extracted is None, f"'{word}' was unexpectedly extracted as a name"


# ===========================================================================
# 4. Multi-Turn Conversational Context & Entity Merging Tests
# ===========================================================================

class TestMultiTurnContextPreservation:
    """Tests multi-turn entity capture and preservation."""

    def test_multi_turn_name_then_spoken_phone(self):
        """
        Turn 1: 'My name is Aryan Kumar.'
        Turn 2: 'My phone number is nine eight seven six five four three two one zero.'
        Expected structured result: {"name": "Aryan Kumar", "phone": "9876543210"}.
        """
        profile = {}

        # Turn 1
        turn1_text = "My name is Aryan Kumar."
        entities_t1 = extract_customer_entities(turn1_text)
        assert entities_t1.get("full_name") == "Aryan Kumar"
        profile.update({k: v for k, v in entities_t1.items() if v is not None})
        if entities_t1.get("full_name"):
            profile["name"] = entities_t1["full_name"]

        # Turn 2
        turn2_text = "My phone number is nine eight seven six five four three two one zero."
        entities_t2 = extract_customer_entities(turn2_text)
        assert entities_t2.get("phone") == "9876543210"
        profile.update({k: v for k, v in entities_t2.items() if v is not None})

        # Verify combined profile
        assert profile.get("name") == "Aryan Kumar"
        assert profile.get("phone") == "9876543210"

    def test_multi_turn_name_preservation_with_correction(self):
        """Verifies name is updated upon correction without wiping phone."""
        profile = {"name": "Aryan", "full_name": "Aryan", "phone": "9876543210"}

        correction_text = "Actually my name is Aryan Sharma"
        entities = extract_customer_entities(correction_text)
        assert entities.get("full_name") == "Aryan Sharma"

        profile.update({k: v for k, v in entities.items() if v is not None})
        profile["name"] = entities["full_name"]

        assert profile["name"] == "Aryan Sharma"
        assert profile["full_name"] == "Aryan Sharma"
        assert profile["phone"] == "9876543210"


# ===========================================================================
# 5. End-to-End Agent Turn Integration Tests
# ===========================================================================

class TestAgentTurnContactCapture:
    """Tests that run_agent_turn extracts contact details and exports customer profile."""

    def test_agent_turn_captures_name_and_phone(self):
        """End-to-end multi-turn session with run_agent_turn."""
        import uuid
        from app.agents.graph import run_agent_turn

        conv_id = f"test_contact_{uuid.uuid4().hex[:8]}"

        # Turn 1: User introduces themselves
        res1 = run_agent_turn(
            conversation_id=conv_id,
            message="Hello, my name is Aryan Kumar",
        )
        assert res1["status"] == "ok"
        prof1 = res1.get("customer_profile") or {}
        assert prof1.get("name") == "Aryan Kumar" or prof1.get("full_name") == "Aryan Kumar"

        # Turn 2: User provides spoken phone number
        res2 = run_agent_turn(
            conversation_id=conv_id,
            message="My phone number is nine eight seven six five four three two one zero",
        )
        assert res2["status"] == "ok"
        prof2 = res2.get("customer_profile") or {}
        assert prof2.get("phone") == "9876543210"
        # Name should be preserved from Turn 1!
        assert prof2.get("name") == "Aryan Kumar" or prof2.get("full_name") == "Aryan Kumar"
