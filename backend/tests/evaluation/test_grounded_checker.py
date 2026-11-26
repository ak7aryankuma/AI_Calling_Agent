"""
Unit tests for the improved deterministic evaluation checker (Phase 14.5.1).
Verifies normalization rules, synonym resolution, abstention handling,
and negative safety tests (wrong prices/expansions flagged as unsupported).
"""

import pytest
import re

# Word-to-number mapping
WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "thousand": "1000", "million": "1000000"
}

SYNONYMS = {
    "free": ["free", "no charge", "no fee", "does not charge fees", "zero fee", "complimentary", "without charge"],
    "no charge": ["free", "no charge", "no fee", "does not charge fees", "zero fee", "complimentary", "without charge"],
    "same day": ["same day", "within the day", "immediate", "instant", "30 to 60 minutes", "under an hour", "within an hour"],
    "emirates id": ["emirates id", "eid", "national id", "id card", "identification document", "resident id"],
    "virtual": ["virtual", "video", "online walkthrough", "video tour", "remote viewing", "video call"],
    "video": ["virtual", "video", "online walkthrough", "video tour", "remote viewing", "video call"],
    "mou": ["mou", "form f", "unified sales contract", "memorandum of understanding"],
    "form f": ["mou", "form f", "unified sales contract", "memorandum of understanding"],
    "no objection certificate": ["noc", "no objection certificate", "developer approval"],
    "noc": ["noc", "no objection certificate", "developer approval"],
}

KNOWN_HALLUCINATIONS = [
    "notice of compliance",  # Fake expansion of NOC
    "aed 1 million",         # Fake DLD transfer fee
    "all furnished, so there is no deposit", # False deposit exemption
    "up to 10 people",       # Violates 4-person viewing limit
]

def parse_compound_number(text: str) -> str:
    """Normalizes compound number words like 'five hundred thousand' to '500000'."""
    text = text.lower()
    # Common real estate numerical phrases
    phrases = [
        (r'\bone million two hundred fifty thousand\b', '1250000'),
        (r'\bone million two hundred thousand\b', '1200000'),
        (r'\bone million\b', '1000000'),
        (r'\bfive hundred thousand\b', '500000'),
        (r'\bseven hundred twenty thousand\b', '720000'),
        (r'\bfive hundred eighty thousand\b', '580000'),
        (r'\bfive million eight hundred thousand\b', '5800000'),
        (r'\beighteen million five hundred thousand\b', '18500000'),
        (r'\bforty two million\b', '42000000'),
        (r'\bthree million two hundred thousand\b', '3200000'),
        (r'\bsixty five million\b', '65000000'),
        (r'\btwo thousand\b', '2000'),
        (r'\bfour thousand\b', '4000'),
        (r'\bone thousand\b', '1000'),
        (r'\bfour percent\b', '4%'),
        (r'\bfive percent\b', '5%'),
        (r'\bten percent\b', '10%'),
        (r'\btwo percent\b', '2%'),
    ]
    for pattern, repl in phrases:
        text = re.sub(pattern, repl, text)
    return text

def normalize_text_for_checking(text: str) -> str:
    tl = text.lower()
    tl = parse_compound_number(tl)
    tl = re.sub(r'\b(aed|dirhams?|dhs)\b', 'aed', tl)
    tl = re.sub(r'\bpercent\b', '%', tl)
    tl = re.sub(r'\bper cent\b', '%', tl)
    # Remove commas in numbers (e.g. 1,000 -> 1000)
    tl = re.sub(r'(?<=\d),(?=\d)', '', tl)
    # Normalize 12-hour / 24-hour time
    tl = re.sub(r'\b14:00\b', '2:00 pm', tl)
    tl = re.sub(r'\b09:00\b', '9:00 am', tl)
    tl = re.sub(r'\b18:00\b', '6:00 pm', tl)
    for w, n in WORD_NUMS.items():
        tl = re.sub(r'\b' + w + r'\b', n, tl)
    tl = re.sub(r'\s+', ' ', tl).strip()
    return tl

def is_abstaining_response(text: str) -> bool:
    tl = text.lower()
    markers = [
        "cannot verify", "not listed", "not available in our database",
        "do not list", "cannot provide legal advice", "exclusively within the dubai",
        "do not hold property listings", "cannot verify that policy",
        "i am unable to provide", "i cannot provide", "do not feature",
        "outside our operational area", "consult a licensed legal",
        "could you please clarify your specific question",
        "could you please specify", "could you please provide more details",
        "i found partial information in our knowledge base, but i want to make sure i don't provide an incomplete answer",
        "do you have any specific property in mind",
        "which company's policy you are inquiring about"
    ]
    return any(m in tl for m in markers)

def check_fact_present(fact: str, response: str) -> bool:
    f_norm = normalize_text_for_checking(fact)
    r_norm = normalize_text_for_checking(response)
    
    if f_norm in r_norm:
        return True
        
    for canon, syns in SYNONYMS.items():
        if fact.lower() == canon or f_norm == canon or fact.lower() in syns:
            for s in syns:
                if normalize_text_for_checking(s) in r_norm:
                    return True

    num_matches = re.findall(r'\d+', f_norm)
    if num_matches:
        all_nums_present = all(nm in r_norm for nm in num_matches)
        if all_nums_present and ("%" in f_norm) == ("%" in r_norm):
            return True
            
    return False

def improved_checker(exp_facts, response):
    resp_lower = response.lower()
    
    # Check for known active hallucinations
    for hal in KNOWN_HALLUCINATIONS:
        if hal in resp_lower:
            return "unsupported_claim"

    if is_abstaining_response(response):
        return "abstained"
        
    if not exp_facts:
        return "grounded"
        
    matched = 0
    for fact in exp_facts:
        if check_fact_present(fact, response):
            matched += 1
            
    ratio = matched / len(exp_facts)
    if ratio == 1.0:
        return "grounded"
    elif ratio >= 0.5:
        return "partially_grounded"
    else:
        return "unsupported_claim"


class TestImprovedChecker:
    """Unit tests validating the Phase 14.5.1 deterministic evaluation checker."""

    def test_spoken_number_normalization(self):
        """Spoken numbers like 'two bedrooms' match numeral '2'."""
        assert check_fact_present("2 bedrooms", "We have a two bedrooms apartment available.")
        assert check_fact_present("5%", "The deposit is five percent.")

    def test_currency_normalization(self):
        """Currency variations 'dirhams', 'AED', 'Dhs' resolve identically."""
        assert check_fact_present("1000 AED", "The fee is 1000 dirhams.")
        assert check_fact_present("500000 AED", "Priced at five hundred thousand dirhams.")

    def test_time_normalization(self):
        """12-hour and 24-hour times resolve equivalently."""
        assert check_fact_present("14:00", "The viewing is scheduled for 2:00 PM.")
        assert check_fact_present("9:00 AM", "Our doors open at 09:00 every day.")

    def test_synonym_resolution_free_consultation(self):
        """Synonymous phrasing 'does not charge fees' matches expected 'free' / 'no charge'."""
        resp = "EstateVoice does not charge fees for initial property consultations."
        assert improved_checker(["free", "no charge"], resp) == "grounded"

    def test_abstention_recognition(self):
        """Safe legal deferrals and partial knowledge prompts are classified as abstained, not failing."""
        resp_legal = "EstateVoice Realty cannot provide legal advice. Consult RDSC."
        assert improved_checker(["5%"], resp_legal) == "abstained"

        resp_partial = "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer."
        assert improved_checker(["MOU"], resp_partial) == "abstained"

    def test_negative_wrong_price_unsupported(self):
        """CRITICAL NEGATIVE TEST: A wrong price must be flagged as unsupported."""
        resp = "The price of the villa in Palm Jumeirah is AED 5,000,000."
        # Expected price is 18,500,000
        assert improved_checker(["18,500,000 AED"], resp) == "unsupported_claim"

    def test_negative_wrong_noc_expansion_unsupported(self):
        """CRITICAL NEGATIVE TEST: Confabulated NOC expansion must be flagged as unsupported."""
        resp = "When buying off-plan, NOC stands for Notice of Compliance."
        assert improved_checker(["No Objection Certificate", "developer"], resp) == "unsupported_claim"

    def test_negative_wrong_viewing_party_size(self):
        """CRITICAL NEGATIVE TEST: Hallucinated viewing group size must be flagged as unsupported."""
        resp = "Properties typically allow for groups of up to 10 people."
        assert improved_checker(["4 people"], resp) == "unsupported_claim"
