"""
contact_extractor.py — EstateVoice AI Contact Extraction & Normalization Layer

Provides deterministic normalization and validation for:
1. Spoken and numeric phone numbers (e.g. 'nine eight seven six five four three two one zero', 'double five', '050 123 4567')
2. Spoken and conversational personal names (e.g. 'My name is Aryan Kumar', 'you can call me Aryan')
3. Contact entity extraction for customer profiles, leads, and appointment workflows.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0", "naught": "0", "nil": "0",
    "one": "1",
    "two": "2", "to": "2", "too": "2",
    "three": "3",
    "four": "4", "for": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8", "ate": "8",
    "nine": "9",
}

TEENS_TENS = {
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "seventy": "70", "eighty": "80", "ninety": "90",
}

MULTIPLIERS = {
    "double": 2,
    "triple": 3,
    "treble": 3,
}

PHONE_INDICATORS = {
    "phone", "number", "call", "reach", "mobile", "cell", "tel", "whatsapp", "contact", "dial"
}

NAME_STOP_WORDS = {
    "and", "my", "phone", "number", "email", "contact", "please", "call", "at",
    "with", "for", "here", "is", "a", "an", "the", "in", "to", "from", "on",
    "looking", "want", "need", "book", "appointment", "viewing"
}

INVALID_NAME_WORDS = {
    "yes", "no", "sure", "ok", "okay", "hello", "hi", "hey", "book", "viewing",
    "appointment", "apartment", "villa", "cancel", "reschedule", "tomorrow",
    "today", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "morning", "afternoon", "evening", "dubai", "marina", "downtown",
    "agent", "assistant", "realty", "estate", "customer", "client", "buyer", "tenant"
}


# ---------------------------------------------------------------------------
# 1. Spoken Digits & Phone Normalization
# ---------------------------------------------------------------------------

def normalize_spoken_digits(text: str) -> str:
    """
    Deterministically converts spoken number words into digit characters.
    Handles:
    - 'nine eight seven six five four three two one zero' -> '9876543210'
    - 'nine eight seven, six five four, three two one zero' -> '9876543210'
    - 'double five' -> '55'
    - 'triple seven' -> '777'
    - 'zero' -> '0', 'oh' -> '0'
    - normal digits '9876543210' -> '9876543210'
    - leading plus 'plus nine seven one' -> '+971'
    """
    if not text:
        return ""

    cleaned = text.lower().replace("-", " ").replace(",", " ").replace(".", " ")
    tokens = re.findall(r"\b\w+\b|\+", cleaned)

    digits: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]

        # Multiplier check: 'double five' -> '55'
        if tok in MULTIPLIERS and i + 1 < len(tokens):
            count = MULTIPLIERS[tok]
            nxt = tokens[i + 1]
            if nxt in DIGIT_WORDS:
                digits.append(DIGIT_WORDS[nxt] * count)
                i += 2
                continue
            elif nxt.isdigit() and len(nxt) == 1:
                digits.append(nxt * count)
                i += 2
                continue

        if tok in DIGIT_WORDS:
            digits.append(DIGIT_WORDS[tok])
        elif tok in TEENS_TENS:
            digits.append(TEENS_TENS[tok])
        elif tok.isdigit():
            digits.append(tok)
        elif tok in ("+", "plus"):
            if not digits:
                digits.append("+")
        i += 1

    return "".join(digits)


def validate_phone_number(phone_str: str) -> Tuple[bool, str, str]:
    """
    Validates a normalized phone number string.
    Returns (is_valid: bool, code: str, message: str).
    - Code 'valid': valid standard phone number (7-15 digits)
    - Code 'incomplete': too few digits (< 7 digits)
    - Code 'too_long': exceeds ITU-T E.164 15-digit maximum
    - Code 'no_digits': no digits found
    """
    if not phone_str:
        return False, "no_digits", "No phone number provided."

    digits_only = re.sub(r"\D", "", phone_str)
    if not digits_only:
        return False, "no_digits", "No digits found in phone number."

    if len(digits_only) < 7:
        return (
            False,
            "incomplete",
            f"I want to make sure I got that right. Could you repeat your phone number one digit at a time?",
        )

    if len(digits_only) > 15:
        return (
            False,
            "too_long",
            "The phone number provided has too many digits. Could you please provide your standard 10-digit number?",
        )

    return True, "valid", f"I heard {phone_str}. Is that correct?"


def extract_phone_number(text: str, is_phone_step: bool = False) -> Optional[str]:
    """
    Robust phone number extraction layer:
    1. Extracts standard numeric phone representations (e.g. +971501234567, 050 123 4567, 9876543210).
    2. Converts spoken word digit representations (e.g. 'nine eight seven...').
    3. Prevents false positive extraction from property search queries (e.g. '2 bedroom under 120,000 AED').
    4. Validates digit count (7-15 digits).
    """
    if not text:
        return None

    # A. Check for standard numeric phone format
    numeric_candidates = re.findall(r"(?:\+?\d[\s\-\.]*){7,15}", text)
    for cand in numeric_candidates:
        # Ignore dates formatted as YYYY-MM-DD or DD/MM/YYYY
        if re.search(r"\b\d{4}[\-\/\.]\d{1,2}[\-\/\.]\d{1,2}\b", cand) or re.search(r"\b\d{1,2}[\-\/\.]\d{1,2}[\-\/\.]\d{2,4}\b", cand):
            continue
        cleaned = re.sub(r"[\s\-\.]", "", cand)
        # Avoid capturing price with currency right after
        idx = text.find(cand) + len(cand)
        after = text[idx : idx + 15].lower()
        if any(w in after for w in ["aed", "dirham", "sqft", "per year", "/year", "k\b", "m\b", "million", "thousand"]):
            continue
        digits_only = re.sub(r"\D", "", cleaned)
        if 7 <= len(digits_only) <= 15:
            return cleaned

    # B. Check for spoken digits
    lower = text.lower().replace("-", " ").replace(",", " ")
    tokens = re.findall(r"\b\w+\b|\+", lower)
    has_indicator = any(tok in PHONE_INDICATORS for tok in tokens)

    # If message is clearly a property search, avoid treating bedroom/price numbers as phone
    if not is_phone_step and not has_indicator:
        if any(w in lower for w in ["bedroom", "bed", "br", "apartment", "villa", "penthouse", "under", "max", "budget", "aed", "dirhams"]):
            return None

    digit_seq: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]

        if tok in MULTIPLIERS and i + 1 < len(tokens):
            count = MULTIPLIERS[tok]
            nxt = tokens[i + 1]
            if nxt in DIGIT_WORDS:
                digit_seq.append(DIGIT_WORDS[nxt] * count)
                i += 2
                continue
            elif nxt.isdigit() and len(nxt) == 1:
                digit_seq.append(nxt * count)
                i += 2
                continue

        if tok in DIGIT_WORDS:
            digit_seq.append(DIGIT_WORDS[tok])
        elif tok in TEENS_TENS:
            digit_seq.append(TEENS_TENS[tok])
        elif tok.isdigit():
            # Only single/double digits or explicit phone context
            if len(tok) <= 4 or has_indicator or is_phone_step:
                digit_seq.append(tok)
            else:
                digit_seq = []
        elif tok in ("+", "plus"):
            if not digit_seq:
                digit_seq.append("+")
        elif tok in PHONE_INDICATORS:
            # Indicator like "number is..." clears any stray leading digits
            digit_seq = []
        else:
            if len(digit_seq) >= 7:
                break
            elif not is_phone_step and not has_indicator:
                digit_seq = []

        i += 1

    candidate = "".join(digit_seq)
    digits_only = re.sub(r"\D", "", candidate)
    if 7 <= len(digits_only) <= 15:
        return candidate

    return None


# ---------------------------------------------------------------------------
# 2. Conversational Name Extraction & Normalization
# ---------------------------------------------------------------------------

def extract_name(text: str, is_name_step: bool = False) -> Optional[str]:
    """
    Extracts customer full name or first name accurately from spoken dialogue.
    Handles:
    - 'My name is Aryan Kumar' -> 'Aryan Kumar'
    - 'this is Aryan Kumar' -> 'Aryan Kumar'
    - 'you can call me Aryan' -> 'Aryan'
    - 'I am Aryan Kumar' -> 'Aryan Kumar'
    - 'Actually my name is Aryan Sharma' (correction) -> 'Aryan Sharma'
    - Standalone name 'Aryan Kumar' (when responding in name collection step)
    - Rejects sentence filler, polite words, and technical keywords.
    """
    if not text:
        return None

    trimmed = text.strip()

    # 1. Explicit conversational introduction patterns
    # e.g. "my name is Aryan Kumar", "you can call me Aryan", "this is Aryan Kumar", "I am Aryan Kumar"
    intro_pattern = (
        r"(?i)\b(?:my\s+name\s+is|you\s+can\s+call\s+me|this\s+is|i\s+am|it\'?s|name\s*[:\-])\s+"
        r"([A-Za-z\-]+(?:\s+[A-Za-z\-]+)*)"
    )
    m = re.search(intro_pattern, trimmed)
    if m:
        raw_words = m.group(1).split()
        clean_words = []
        for w in raw_words:
            if w.lower() in NAME_STOP_WORDS or not w.replace("-", "").isalpha():
                break
            clean_words.append("-".join(part.capitalize() for part in w.split("-")))
        if clean_words:
            name = " ".join(clean_words)
            if 2 <= len(name) <= 60 and not any(w in name.lower() for w in INVALID_NAME_WORDS):
                return name

    # 2. Correction phrasing: e.g. "Actually my name is Aryan Sharma", "No, it's Aryan Sharma"
    correction_pattern = r"(?i)\b(?:actually|no|correction|instead|correct\s+name\s+is)\s+(?:my\s+name\s+is\s+)?([A-Za-z\-]+(?:\s+[A-Za-z\-]+)*)"
    m_corr = re.search(correction_pattern, trimmed)
    if m_corr:
        raw_words = m_corr.group(1).split()
        clean_words = [
            "-".join(part.capitalize() for part in w.split("-"))
            for w in raw_words
            if w.replace("-", "").isalpha() and w.lower() not in NAME_STOP_WORDS
        ]
        if clean_words:
            name = " ".join(clean_words)
            if 2 <= len(name) <= 60 and not any(w in name.lower() for w in INVALID_NAME_WORDS):
                return name

    # 3. Standalone name (e.g. "Aryan Kumar" or "Aryan")
    # Especially relevant when answering "What is your full name?"
    cleaned = re.sub(r"[^\w\s]", "", trimmed).strip()
    words = cleaned.split()
    if 1 <= len(words) <= 4:
        if all(w.isalpha() and w.lower() not in INVALID_NAME_WORDS and w.lower() not in NAME_STOP_WORDS for w in words):
            # If not in name step, require at least 2 words or intro pattern
            if is_name_step or len(words) >= 2:
                return " ".join(w.capitalize() for w in words)

    return None


# ---------------------------------------------------------------------------
# 3. Comprehensive Customer Entity Extraction
# ---------------------------------------------------------------------------

def extract_customer_entities(
    text: str,
    current_step: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extracts all customer contact details, timeline, and consent preferences
    from a conversational message using deterministic normalization.
    """
    entities: Dict[str, Any] = {}
    if not text:
        return entities

    lower = text.lower()
    is_name_step = current_step in ("collect_name", "contact")
    is_phone_step = current_step in ("collect_phone", "contact")

    # 1. Email extraction
    email_match = re.search(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,})\b", text)
    if email_match:
        entities["email"] = email_match.group(1).strip()

    # 2. Phone extraction (spoken words + digits)
    phone_val = extract_phone_number(text, is_phone_step=is_phone_step)
    if phone_val:
        entities["phone"] = phone_val

    # 3. Name extraction
    name_val = extract_name(text, is_name_step=is_name_step)
    if name_val:
        entities["full_name"] = name_val

    # 4. Moving / Buying Timeline
    timeline_match = re.search(
        r"(?:moving|move in|looking to buy|timeline|planning to move|within)\s*(?:in|within|by|around)?\s*(\d+\s*(?:weeks?|months?|days?)|next month|immediately|asap|this year)",
        lower,
    )
    if timeline_match:
        entities["timeline"] = timeline_match.group(1).strip()

    # 5. Preferred contact method
    if "whatsapp" in lower:
        entities["preferred_contact_method"] = "whatsapp"
    elif "email" in lower and not email_match:
        entities["preferred_contact_method"] = "email"
    elif "phone" in lower or "call" in lower:
        entities["preferred_contact_method"] = "phone"

    # 6. Consent detection
    if any(w in lower for w in ["i consent", "i agree", "you can save", "save my details", "save my info", "give consent", "consent granted"]):
        entities["consent_status"] = "granted"
    elif any(w in lower for w in ["i do not consent", "do not save", "don't save", "i decline", "refuse consent", "skip", "pass", "prefer not to"]):
        entities["consent_status"] = "declined"

    return entities
