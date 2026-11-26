"""
routing.py — EstateVoice AI Phase 5

Intent classification, coreference resolution, search parameter extraction,
and conditional graph routing. Combines fast deterministic rules with
LLM-based classification to avoid unnecessary inference latency.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.agents.prompts import INTENT_SYSTEM_PROMPT
from app.rag.evidence_gate import (
    classify_regulatory_query,
    is_legal_or_tenancy_query,
)
from app.services.llm_service import LLMService, get_llm_service

logger = logging.getLogger(__name__)

# Known Dubai communities in our knowledge base (matched longest-first via word boundaries)
KNOWN_LOCATIONS = [
    "jumeirah beach residence", "jumeirah village circle", "jumeirah lake towers",
    "dubai silicon oasis", "dubai hills estate", "arabian ranches 3", "arabian ranches",
    "international city", "al reem community", "al reem island", "barsha heights",
    "downtown dubai", "emirates hills", "sobha hartland", "dubai marina",
    "palm jumeirah", "jumeirah park", "damac hills 2", "business bay",
    "damac hills", "town square", "jumeirah 2", "city walk", "villanova",
    "remraam", "al reem", "al wasl", "jumeirah", "mirdif", "deira", "mudon",
    "difc", "jbr", "jlt", "jvc", "dso",
]

_LOCATION_DISPLAY_OVERRIDES = {
    "jbr": "Jumeirah Beach Residence",
    "jlt": "Jumeirah Lake Towers",
    "jvc": "Jumeirah Village Circle",
    "dso": "Dubai Silicon Oasis",
    "difc": "DIFC",
}

PROPERTY_ID_PATTERN = re.compile(r"\b(EV-\d{3})\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Preprocessing for Messy Speech & STT Artifacts (Phase 14.4)
# ---------------------------------------------------------------------------

def preprocess_messy_speech(text: str) -> str:
    """
    Normalizes common speech disfluencies, spoken numbers, and property codes
    prior to intent and entity extraction without aggressive semantic alteration.
    """
    if not text:
        return text

    cleaned = text.strip()

    # 1. Spacing around property codes: 'e v 0 0 1' -> 'EV-001', 'e v 002' -> 'EV-002', 'EV 001' -> 'EV-001'
    cleaned = re.sub(r"\b[eE]\s*[vV]\s*(\d)\s*(\d)\s*(\d)\b", r"EV-\1\2\3", cleaned)
    cleaned = re.sub(r"\b[eE]\s*[vV]\s*(\d)\s*(\d)\b", r"EV-0\1\2", cleaned)
    cleaned = re.sub(r"\b[eE]\s*[vV]\s*(\d)\b", r"EV-00\1", cleaned)
    cleaned = re.sub(r"\b[eE][vV][\s\-]*0*(\d{1,3})\b", lambda m: f"EV-{int(m.group(1)):03d}", cleaned)

    # 2. Filler words and hesitations: 'um', 'uh', 'you know', 'ah', 'er', 'hmm'
    cleaned = re.sub(r"\b(?:um+|uh+|ah+|er+|hmm+|you know)\b", " ", cleaned, flags=re.IGNORECASE)

    # 3. Repeated word stutter: 'i want i want' -> 'i want', 'show me show me' -> 'show me'
    cleaned = re.sub(r"\b([a-zA-Z]+(?:\s+[a-zA-Z]+)?)\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)

    # 4. Spoken numbers in common real estate patterns
    cleaned = re.sub(r"\bone\s+fifty\s+thousand\b", "150000", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bone\s+hundred\s+(?:and\s+)?twenty\s+thousand\b", "120000", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bone\s+hundred\s+thousand\b", "100000", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\btwo\s+hundred\s+thousand\b", "200000", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\btwo\s+point\s+five\s+million\b", "2500000", cleaned, flags=re.IGNORECASE)

    spoken_beds = {
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7"
    }
    for word, digit in spoken_beds.items():
        cleaned = re.sub(rf"\b{word}[-\s]+(?:bed|bedroom|bedrooms|br|beds)\b", f"{digit} bedroom", cleaned, flags=re.IGNORECASE)

    # 5. Clean excessive spaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Policy & Legal Query Detection
# ---------------------------------------------------------------------------

POLICY_LEGAL_PATTERNS = [
    r"\b(security\s*deposit|deposit\s*percentage|deposit\s*refund)\b",
    r"\b(ejari|dewa|chiller|district\s*cooling|empower|tabreed)\b",
    r"\b(post-dated\s*cheque|cheques?|cheque\s*bounce|installments?)\b",
    r"\b(dld\s*fee|transfer\s*fee|title\s*deed|noc|developer\s*noc|form\s*[fab]|mou)\b",
    r"\b(rera|rdsc|rental\s*dispute|dispute\s*centre|tribunal|tenancy\s*law|law\s*26|law\s*33|decree\s*43)\b",
    r"\b(evict|eviction|eviction\s*notice|12\s*months?\s*notice|90\s*days?\s*notice|notary\s*public)\b",
    r"\b(rent\s*increase|rental\s*increase|rent\s*index|rental\s*calculator)\b",
    r"\b(sublease|sublet|sub-letting|subletting|assignment)\b",
    r"\b(maintenance\s*responsibility|major\s*maintenance|minor\s*maintenance|wear\s*and\s*tear|painting)\b",
    r"\b(break\s*lease|early\s*termination|lease\s*termination|penalty\s*clause)\b",
    r"\b(viewing\s*policy|cancel\s*a?\s*viewing|cancellation\s*policy|viewing\s*hours|rebooking\s*fee)\b",
    r"\b(broker\s*fee|agent\s*commission|commission\s*rate|agency\s*fee|vat|tax)\b",
    r"\b(required\s*documents|documents?\s*do\s*i\s*need|passport\s*copy|emirates\s*id|residence\s*visa|salary\s*certificate)\b",
    r"\b(company\s*profile|about\s*estatevoice|who\s*owns\s*estatevoice|office\s*location|rera\s*registration)\b",
    r"\b(mortgage\s*pre-?approval|mortgage\s*eligibility|loan\s*to\s*value|ltv)\b",
    r"\b(power\s*of\s*attorney|poa)\b",
    r"\b(crypto|cryptocurrency|bitcoin|usdt|guaranteed\s*return|guaranteed\s*yield)\b",
]

def is_policy_or_legal_query(text: str) -> bool:
    """Detects whether user query pertains to policies, regulations, legal rules, or procedures."""
    if classify_regulatory_query(text)["is_policy_or_legal"]:
        return True
    lower = text.lower()
    return any(re.search(pat, lower) for pat in POLICY_LEGAL_PATTERNS)


# ---------------------------------------------------------------------------
# Fast deterministic extraction
# ---------------------------------------------------------------------------

def extract_deterministic_intent(
    message: str,
    active_property_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Fast rule-based intent and entity extractor. Returns structured data if
    a clear pattern matches, saving ~18s of LLM inference latency.
    """
    text = message.strip()
    lower = text.lower()
    reg_info = classify_regulatory_query(text)

    # 0. Human Escalation Triggers (Phase 7) — protect legal questions mentioning 'manager' or 'advisor'
    explicit_escalation_phrases = [
        "talk to a human", "speak to a human", "speak to an agent", "talk to an agent",
        "speak with an agent", "real person", "human agent", "human representative",
        "talk to someone", "speak to a representative", "transfer me to a human",
        "customer service agent", "human please", "connect me with an agent",
        "connect me with a specialist",
    ]
    general_escalation_phrases = explicit_escalation_phrases + [
        "representative", "call me", "speak to a manager", "manager",
        "file a complaint", "make a complaint", "i have a complaint", "complaint",
        "i want a human", "connect me with an advisor", "advisor",
    ]
    esc_list = explicit_escalation_phrases if reg_info["is_regulatory"] else general_escalation_phrases
    if any(p in lower for p in esc_list):
        return {
            "intent": "human_escalation",
            "confidence": 0.99,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }

    # 0.1 Consent Withdrawal / GDPR Deletion (Phase 7)
    withdrawal_phrases = [
        "delete my data", "delete my profile", "remove my information", "remove my details",
        "withdraw consent", "revoke consent", "forget my data", "forget me", "erase my details",
    ]
    if any(p in lower for p in withdrawal_phrases):
        return {
            "intent": "consent_withdrawal",
            "confidence": 0.99,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }

    # 0.2 Customer Contact Info Submission / Consent (Phase 7)
    from app.services.contact_extractor import extract_customer_entities
    extracted_entities = extract_customer_entities(text)
    has_contact_details = bool(extracted_entities.get("phone") or extracted_entities.get("email"))
    has_consent_terms = any(w in lower for w in ["i consent", "i agree", "save my info", "save my details", "you can save", "i do not consent", "don't save my details"])
    starts_with_search = any(lower.startswith(w) for w in ["find ", "show me ", "search ", "list "])
    is_booking_intent = any(w in lower for w in ["book", "appointment", "appoinment", "apointment", "viewing", "reschedule", "cancel appointment", "cancel the viewing", "cancel my booking"])

    if (has_contact_details or has_consent_terms) and not starts_with_search and not is_booking_intent:
        return {
            "intent": "customer_collection",
            "confidence": 0.95,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }

    # 0.3 Appointment Booking / Reschedule / Cancel (Phase 8)
    booking_phrases = [
        "book a viewing", "schedule a visit", "schedule a viewing", "arrange a viewing",
        "i want to view", "can i view", "book an appointment", "set up a viewing",
        "viewing appointment", "schedule an appointment", "book a visit",
        "i'd like to view", "i would like to view", "make an appointment",
        "book me an appointment", "book me an appoinment", "book an appoinment",
        "book me a viewing", "book me a visit", "book me in", "book appointment",
        "book viewing", "book visit", "schedule appointment", "schedule viewing",
        "i want to book", "i want an appointment", "can i book", "can you book",
        "make a booking", "appointment please", "viewing please", "book me",
        "book an apointment", "book me an apointment",
    ]
    reschedule_phrases = [
        "reschedule", "change the time", "move my appointment", "change my appointment",
        "new time", "different time", "different date",
    ]
    cancel_booking_phrases = [
        "cancel my appointment", "cancel the viewing", "cancel my booking",
        "cancel appointment", "i want to cancel",
    ]
    check_booking_phrases = [
        "my appointments", "check my booking", "my booking", "my viewings",
        "appointment status", "viewing status",
    ]

    if any(p in lower for p in cancel_booking_phrases):
        return {
            "intent": "appointment_cancel",
            "confidence": 0.95,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }
    if any(p in lower for p in reschedule_phrases):
        return {
            "intent": "appointment_reschedule",
            "confidence": 0.95,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }
    if any(p in lower for p in check_booking_phrases):
        return {
            "intent": "appointment_check",
            "confidence": 0.95,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }

    is_booking_intent = (
        any(p in lower for p in booking_phrases)
        or bool(re.search(r"\b(book|schedule|arrange|set\s*up|make)\b.*?\b(appoint\w*|appoin\w*|viewing\w*|visit\w*|tour\w*|slot\w*)", lower))
        or bool(re.search(r"\b(appoint\w*|appoin\w*|viewing\w*)\b.*?\b(book\w*|schedule\w*)", lower))
        or bool(re.search(r"\bbook\s+(?:me|us|a|an|the|this)\b", lower))
    )
    if is_booking_intent:
        prop_match = PROPERTY_ID_PATTERN.search(text)
        return {
            "intent": "appointment_booking",
            "confidence": 0.95,
            "property_id": prop_match.group(1).upper() if prop_match else active_property_id,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }

    # 1. General conversation / greetings (NEVER override substantive legal/policy/search requests)
    greetings = {"hello", "hi", "hey", "good morning", "good afternoon", "good evening", "how are you", "who are you"}
    cleaned_greeting = re.sub(r"[^\w\s]", "", lower).strip()
    is_pure_greeting = cleaned_greeting in greetings or cleaned_greeting in ("thanks", "thank you", "bye", "goodbye")
    if is_pure_greeting and not reg_info["is_policy_or_legal"]:
        return {
            "intent": "general_conversation",
            "confidence": 0.99,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }

    # 2. Explicit property ID references (e.g. "Tell me about EV-001", "Is EV-002 available?")
    match = PROPERTY_ID_PATTERN.search(text)
    prop_id = match.group(1).upper() if match else None

    # Check for pronoun reference ("is it furnished?", "tell me more about it")
    if not prop_id and active_property_id:
        if re.search(r"\b(it|this property|this villa|this apartment|that one)\b", lower):
            prop_id = active_property_id

    if prop_id:
        if any(w in lower for w in ["available", "availability", "vacant", "booked"]):
            return {
                "intent": "property_availability",
                "confidence": 0.95,
                "property_id": prop_id,
                "search_params": {},
                "knowledge_query": None,
                "missing_information": [],
            }
        if any(w in lower for w in ["price", "cost", "how much", "rate"]):
            return {
                "intent": "property_pricing",
                "confidence": 0.95,
                "property_id": prop_id,
                "search_params": {},
                "knowledge_query": None,
                "missing_information": [],
            }
        return {
            "intent": "property_details",
            "confidence": 0.95,
            "property_id": prop_id,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": [],
        }

    # 3. Policy & Procedure & Legal questions
    policy_keywords = {
        "legal_tenancy_question": [
            "evict", "eviction", "12 months notice", "90 days notice", "notary public",
            "rent increase", "rental increase", "rent index", "rera calculator", "rera rent",
            "rental dispute", "dispute centre", "rdsc", "law 26", "law 33", "decree 43",
            "tenancy law", "sublease", "sublet", "maintenance responsibility", "major maintenance",
            "minor maintenance", "wear and tear", "break lease", "early termination",
            "security deposit", "deposit refund", "deposit percentage",
        ],
        "policy_question": [
            "viewing policy", "cancel a viewing", "cancellation policy", "viewing hours",
            "rebooking fee", "broker fee", "agent commission", "agency fee", "vat", "admin fee",
            "required documents", "what documents do i need", "documentation requirements",
            "company profile", "about estatevoice", "who owns estatevoice", "office location",
            "rera registration",
        ],
        "rental_procedure": [
            "rental process", "how to rent", "steps to rent", "ejari", "dewa deposit", "dewa",
            "chiller", "district cooling", "rental contract", "post-dated cheque", "cheques",
        ],
        "buying_process": [
            "buying process", "how to buy", "purchase property", "steps to buy",
            "mortgage pre-approval", "title deed", "dld fee", "transfer fee", "4% fee",
            "memorandum of understanding", "form f", "form a", "noc", "developer noc",
        ],
        "unsupported_request": [
            "cryptocurrency", "bitcoin", "usdt", "crypto", "guaranteed return", "guaranteed yield",
            "guaranteed 100%", "court lawsuit", "lawsuit against", "sue my landlord", "sue the developer",
        ],
    }

    # Check for combined request: user asks for property AND rental/buying requirements
    is_combined = (
        ("apartment" in lower or "villa" in lower or "townhouse" in lower or "property" in lower) and
        any(w in lower for w in ["and explain", "and what documents", "and how do i rent", "and how do i buy", "and tell me about ejari", "and what is the deposit"])
    )

    if is_combined:
        return None  # Pass to full analyzer / combined handler

    for doc_type, keywords in policy_keywords.items():
        if any(kw in lower for kw in keywords):
            intent_map = {
                "legal_tenancy_question": "legal_tenancy_question",
                "policy_question": "policy_question",
                "rental_procedure": "rental_procedure",
                "buying_process": "buying_procedure",
                "unsupported_request": "unsupported_request",
            }
            return {
                "intent": intent_map.get(doc_type, "company_policy"),
                "confidence": 0.95,
                "property_id": None,
                "search_params": {},
                "knowledge_query": text,
                "missing_information": [],
            }

    if reg_info["is_policy_or_legal"]:
        return {
            "intent": reg_info["intent_hint"],
            "confidence": 0.95,
            "property_id": None,
            "search_params": {},
            "knowledge_query": text,
            "missing_information": [],
        }

    # 4. Too vague / clarification needed
    vague_phrases = ["i want to buy a property", "i want to rent a property", "i want something affordable", "looking for property", "show me properties"]
    if cleaned_greeting in vague_phrases:
        return {
            "intent": "clarification_required",
            "confidence": 0.95,
            "property_id": None,
            "search_params": {},
            "knowledge_query": None,
            "missing_information": ["location", "property_type", "budget"],
        }

    return None


# ---------------------------------------------------------------------------
# Parameter extraction helpers
# ---------------------------------------------------------------------------

def resolve_property_from_selection(
    text: str,
    properties: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Resolves a property from conversational selection by:
      1. Direct property ID ("EV-001", "EV001")
      2. Ordinal numbers ("first", "1st", "number 1", "option 1", "the first one")
      3. Community / Location ("Dubai Marina", "Marina", "Deira", "DIFC")
      4. Comparative descriptors ("cheaper", "cheapest", "budget", "executive", "luxury")
      5. Distinct property type ("villa", "townhouse", "penthouse", "apartment")
    """
    if not properties or not text:
        return None

    lower = text.lower().strip()

    # 1. Direct Property ID check
    id_match = PROPERTY_ID_PATTERN.search(text)
    if id_match:
        target_id = id_match.group(1).upper()
        for p in properties:
            if (p.get("property_id") or "").upper() == target_id:
                return p

    # 2. Ordinal number resolution
    ordinal_patterns = [
        (0, [r"\bfirst\b", r"\b1st\b", r"\boption\s*1\b", r"\bnumber\s*1\b", r"\b#1\b", r"\bthe\s*first\b", r"\bfirst\s*one\b"]),
        (1, [r"\bsecond\b", r"\b2nd\b", r"\boption\s*2\b", r"\bnumber\s*2\b", r"\b#2\b", r"\bthe\s*second\b", r"\bsecond\s*one\b"]),
        (2, [r"\bthird\b", r"\b3rd\b", r"\boption\s*3\b", r"\bnumber\s*3\b", r"\b#3\b", r"\bthe\s*third\b", r"\bthird\s*one\b"]),
        (3, [r"\bfourth\b", r"\b4th\b", r"\boption\s*4\b", r"\bnumber\s*4\b", r"\b#4\b", r"\bthe\s*fourth\b", r"\bfourth\s*one\b"]),
        (4, [r"\bfifth\b", r"\b5th\b", r"\boption\s*5\b", r"\bnumber\s*5\b", r"\b#5\b", r"\bthe\s*fifth\b", r"\bfifth\s*one\b"]),
    ]
    for idx, patterns in ordinal_patterns:
        if idx < len(properties):
            for pat in patterns:
                if re.search(pat, lower):
                    return properties[idx]

    # Check standalone "option 1", "number 1", "1"
    num_match = re.search(r"\b(?:option|choice|number|#)\s*(\d+)\b", lower)
    if num_match:
        num = int(num_match.group(1))
        if 1 <= num <= len(properties):
            return properties[num - 1]

    # 3. Location match against properties in list
    for p in properties:
        loc = (p.get("location") or "").lower()
        if loc and loc in lower:
            return p
        for subword in loc.split():
            if len(subword) > 3 and subword in lower:
                return p

    # 4. Descriptors: cheapest / budget / executive
    if any(w in lower for w in ["cheapest", "cheaper", "most affordable", "budget", "lowest price"]):
        sorted_by_price = sorted(properties, key=lambda x: x.get("price", float("inf")))
        if sorted_by_price:
            return sorted_by_price[0]

    if any(w in lower for w in ["most expensive", "executive", "luxury", "highest price"]):
        sorted_by_price = sorted(properties, key=lambda x: x.get("price", 0), reverse=True)
        if sorted_by_price:
            return sorted_by_price[0]

    # 5. Property type if unique among the options
    for p in properties:
        ptype = str(p.get("property_type") or "").lower()
        if ptype in lower and sum(1 for x in properties if str(x.get("property_type") or "").lower() == ptype) == 1:
            return p

    return None


_CONSTRAINT_HINT_PATTERN = re.compile(
    r"\b("
    r"apartments?|flats?|apts?|villas?|townhouses?|penthouses?|studios?|"
    r"\d+\s*[-\s]?\s*(?:bed|bedroom|bedrooms|br|beds|bhk)|"
    r"(?:one|two|three|four|five|six|seven)[-\s]+(?:bed|bedroom|bedrooms|br|beds)|"
    r"under|below|above|budget|furnished|unfurnished|aed|dirhams"
    r")\b",
    re.IGNORECASE,
)


def has_explicit_search_constraint_tokens(text: str) -> bool:
    """Returns True when text expresses specific property search constraints or terms."""
    if not text:
        return False
    lower = text.lower()
    if _CONSTRAINT_HINT_PATTERN.search(lower):
        return True
    return any(re.search(rf"\b{re.escape(loc)}\b", lower) for loc in KNOWN_LOCATIONS)


def extract_search_parameters(text: str) -> Dict[str, Any]:
    """Extract property filtering parameters deterministically using word-bounded regexes."""
    params: Dict[str, Any] = {}
    if not text or not text.strip():
        return params

    # Normalize common STT bedroom phrasing while preserving location words like Villanova
    lower = preprocess_messy_speech(text).lower()

    # Guard against extracting property search filters from pure policy/legal queries
    is_search_intent = any(re.search(pat, lower) for pat in [
        r"\b(find|search|show\s+me|list|looking\s+for|browse|what\s+do\s+you\s+have|any\s+(apartments|villas|properties|flats|studios|townhouses|penthouses))\b",
    ])
    if is_policy_or_legal_query(text) and not is_search_intent:
        return {}

    # Location — match longest canonical community name first with word boundaries
    for loc in sorted(KNOWN_LOCATIONS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(loc)}\b", lower):
            params["location"] = _LOCATION_DISPLAY_OVERRIDES.get(
                loc, " ".join(w.capitalize() for w in loc.split())
            )
            break

    # Transaction Type
    if re.search(r"\b(rent|rental|renting|lease|leasing)\b", lower):
        params["transaction_type"] = "rent"
    elif re.search(r"\b(buy|buying|sale|purchase|purchasing|invest)\b", lower):
        params["transaction_type"] = "buy"

    # Property Type — check studio BEFORE apartment ("studio apartment" -> studio, bedrooms=0)
    # Use word boundaries so "Villanova" never matches "villa".
    if re.search(r"\bstudios?\b", lower):
        params["property_type"] = "studio"
        params["bedrooms"] = 0
    elif re.search(r"\bpenthouses?\b", lower):
        params["property_type"] = "penthouse"
    elif re.search(r"\btownhouses?\b", lower):
        params["property_type"] = "townhouse"
    elif re.search(r"\bvillas?\b", lower):
        params["property_type"] = "villa"
    elif re.search(r"\b(?:apartments?|flats?|apts?)\b", lower):
        params["property_type"] = "apartment"

    # Bedrooms — numeric ("2 bedroom", "2-bedroom", "2br", "2-br", "3 bed") and spoken words ("two-bedroom", "three bed")
    bed_match = re.search(r"\b(\d+)\s*[-\s]?\s*(?:bed|bedroom|bedrooms|br|beds|bhk)\b", lower)
    if bed_match:
        if params.get("property_type") != "studio":
            params["bedrooms"] = int(bed_match.group(1))
    else:
        spoken_bed_map = {
            "one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7,
        }
        spoken_match = re.search(
            r"\b(one|two|three|four|five|six|seven)\s*[-\s]+(?:bed|bedroom|bedrooms|br|beds)\b",
            lower,
        )
        if spoken_match and params.get("property_type") != "studio":
            params["bedrooms"] = spoken_bed_map[spoken_match.group(1)]

    # Budget / Price (e.g. "under 120000", "below 120,000", "aed 100k", "max 150000", "budget 2.5m aed")
    price_match = re.search(
        r"(?:under|below|max|maximum|budget|up to|less than)(?:\s*(?:budget|price|is|of|limit|at|around|under))*?\s*(?:aed\s*)?(\d+(?:,\d+)*(?:\.\d+)?)\s*(k|m|million|thousand)?",
        lower,
    )
    if price_match:
        num = float(price_match.group(1).replace(",", ""))
        unit = (price_match.group(2) or "").lower()
        if unit in ("k", "thousand"):
            num *= 1000
        elif unit in ("m", "million"):
            num *= 1000000
        params["max_price"] = num
    else:
        # Check standalone "<num>k aed", "<num>m aed", or explicit "<num> aed" >= 10,000
        standalone_budget = re.search(r"\b(\d+(?:,\d+)*(?:\.\d+)?)\s*(k|m|million|thousand)\s*(?:aed|dirhams)?\b", lower)
        if standalone_budget:
            num = float(standalone_budget.group(1).replace(",", ""))
            unit = standalone_budget.group(2).lower()
            if unit in ("k", "thousand"):
                num *= 1000
            elif unit in ("m", "million"):
                num *= 1000000
            params["max_price"] = num
        else:
            explicit_aed = re.search(r"(?:\baed\s*(\d[\d,]*(?:\.\d+)?)\b|\b(\d[\d,]*(?:\.\d+)?)\s*(?:aed|dirhams)\b)", lower)
            if explicit_aed and not re.search(r"\b(?:above|min|minimum|more than|at least)\b", lower):
                raw_num = explicit_aed.group(1) or explicit_aed.group(2)
                num = float(raw_num.replace(",", ""))
                if num >= 10000:
                    params["max_price"] = num

    min_match = re.search(
        r"(?:above|min|minimum|more than|at least)(?:\s*(?:price|budget|is|of))*?\s*(?:aed\s*)?(\d+(?:,\d+)*(?:\.\d+)?)\s*(k|m|million|thousand)?",
        lower,
    )
    if min_match:
        num = float(min_match.group(1).replace(",", ""))
        unit = (min_match.group(2) or "").lower()
        if unit in ("k", "thousand"):
            num *= 1000
        elif unit in ("m", "million"):
            num *= 1000000
        params["min_price"] = num

    # Furnished
    if re.search(r"\b(?:unfurnished|not furnished)\b", lower):
        params["furnished"] = False
    elif re.search(r"\bfurnished\b", lower):
        params["furnished"] = True

    return params


def extract_customer_entities(text: str, current_step: Optional[str] = None) -> Dict[str, Any]:
    """
    Extracts customer personal contact details, timeline, and consent preferences
    from a conversational message using deterministic spoken and numeric normalization.
    """
    from app.services.contact_extractor import extract_customer_entities as _extract_entities
    return _extract_entities(text, current_step=current_step)


# ---------------------------------------------------------------------------
# LLM fallback intent classification
# ---------------------------------------------------------------------------

def classify_intent_with_llm(
    message: str,
    recent_messages: List[Dict[str, str]],
    llm_service: Optional[LLMService] = None,
) -> Dict[str, Any]:
    """
    Structured classifier using local LLM with Pydantic schema validation.
    Falls back gracefully to deterministic rule extraction if LLM is unavailable or malformed.
    """
    llm = llm_service or get_llm_service()

    conversation_context = ""
    if recent_messages:
        turns = [f"{m['role'].capitalize()}: {m['content']}" for m in recent_messages[-4:]]
        conversation_context = "Recent conversation history:\n" + "\n".join(turns) + "\n\n"

    user_prompt = f"{conversation_context}User message to classify: {message}"

    try:
        raw_res = llm.generate_chat_completion(
            messages=[
                {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=300,
        )
        content = raw_res["choices"][0]["message"]["content"].strip()

        # Strip possible markdown code blocks ```json ... ```
        if "```" in content:
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)

        data = json.loads(content)

        # Phase 14.4: Pydantic Structured Validation
        from app.models.agent import StructuredIntentResult
        slots_data = data.get("slots") or data.get("search_params") or {}
        if "max_price" in slots_data and "max_budget" not in slots_data:
            slots_data["max_budget"] = slots_data["max_price"]
        if "min_price" in slots_data and "min_budget" not in slots_data:
            slots_data["min_budget"] = slots_data["min_price"]

        validated = StructuredIntentResult.model_validate({
            "intent": data.get("intent", "property_search"),
            "slots": slots_data,
            "confidence": float(data.get("confidence", 0.85)),
            "knowledge_query": data.get("knowledge_query"),
            "missing_information": data.get("missing_information", []),
        })

        search_params: Dict[str, Any] = {}
        if validated.slots.location:
            search_params["location"] = validated.slots.location
        if validated.slots.property_type:
            search_params["property_type"] = validated.slots.property_type
        if validated.slots.transaction_type:
            search_params["transaction_type"] = validated.slots.transaction_type
        if validated.slots.bedrooms is not None:
            search_params["bedrooms"] = validated.slots.bedrooms
        if validated.slots.max_budget is not None:
            search_params["max_price"] = validated.slots.max_budget
        if validated.slots.min_budget is not None:
            search_params["min_price"] = validated.slots.min_budget
        if validated.slots.furnished is not None:
            search_params["furnished"] = validated.slots.furnished

        prop_id = validated.slots.property_id or data.get("property_id")
        if prop_id:
            prop_id = prop_id.upper()

        return {
            "intent": validated.intent,
            "confidence": validated.confidence,
            "property_id": prop_id,
            "search_params": search_params,
            "knowledge_query": validated.knowledge_query or message,
            "missing_information": validated.missing_information,
        }
    except Exception as exc:
        logger.warning(f"LLM intent classification fallback failed ({exc}); using deterministic fallback")
        extracted = extract_search_parameters(message)
        return {
            "intent": "property_search" if extracted else "general_conversation",
            "confidence": 0.70,
            "property_id": None,
            "search_params": extracted,
            "knowledge_query": message,
            "missing_information": [],
        }


# ---------------------------------------------------------------------------
# Unified Intent Analysis & Filter Merging
# ---------------------------------------------------------------------------

def analyze_intent_and_update_state(
    user_message: str,
    existing_search_params: Dict[str, Any],
    active_property_id: Optional[str] = None,
    recent_messages: Optional[List[Dict[str, str]]] = None,
    llm_service: Optional[LLMService] = None,
) -> Dict[str, Any]:
    """
    Master analyzer that pre-processes messy speech, extracts parameters,
    merges multi-turn filters, resolves coreferences, and flags missing information.
    """
    # 0. Preprocess messy speech / STT disfluencies
    cleaned_message = preprocess_messy_speech(user_message)

    # 1. Try deterministic fast-path on both raw and cleaned messages
    det = extract_deterministic_intent(cleaned_message, active_property_id=active_property_id)
    if not det and user_message != cleaned_message:
        det = extract_deterministic_intent(user_message, active_property_id=active_property_id)

    if det:
        analysis = det
    else:
        # Check if user message is a policy or legal query first
        if is_policy_or_legal_query(cleaned_message):
            analysis = {
                "intent": "legal_tenancy_question" if any(w in cleaned_message.lower() for w in ["evict", "rent increase", "law", "rdsc", "dispute", "decree", "maintenance", "sublease", "notary", "cheque bounce", "deposit"]) else "policy_question",
                "confidence": 0.95,
                "property_id": None,
                "search_params": {},
                "knowledge_query": cleaned_message,
                "missing_information": [],
            }
        else:
            # Check if user message adds filters to an ongoing property search
            new_params = extract_search_parameters(cleaned_message)
            if new_params and (existing_search_params or any(k in new_params for k in ["location", "property_type", "bedrooms", "max_price", "min_price", "furnished", "availability_status", "bathrooms"])):
                analysis = {
                    "intent": "property_search",
                    "confidence": 0.90,
                    "property_id": None,
                    "search_params": new_params,
                    "knowledge_query": None,
                    "missing_information": [],
                }
            else:
                # Fall back to local LLM structured classification
                analysis = classify_intent_with_llm(
                    cleaned_message,
                    recent_messages=recent_messages or [],
                    llm_service=llm_service,
                )

    # 2. Extract and merge search parameters across multi-turn
    new_extracted = extract_search_parameters(cleaned_message)
    llm_params = analysis.get("search_params") or {}

    merged_params = dict(existing_search_params or {})

    # Update with new values
    for k, v in llm_params.items():
        if v is not None:
            merged_params[k] = v
    for k, v in new_extracted.items():
        if v is not None:
            merged_params[k] = v

    # 3. Update active property ID
    target_property_id = analysis.get("property_id") or active_property_id
    id_match = PROPERTY_ID_PATTERN.search(cleaned_message)
    if id_match:
        target_property_id = id_match.group(1).upper()

    return {
        "intent": analysis.get("intent", "general_conversation"),
        "confidence": analysis.get("confidence", 0.9),
        "property_id": target_property_id,
        "search_params": merged_params,
        "knowledge_query": analysis.get("knowledge_query") or cleaned_message,
        "missing_information": analysis.get("missing_information", []),
    }


# ---------------------------------------------------------------------------
# LangGraph Conditional Routing Function
# ---------------------------------------------------------------------------

def route_after_intent_analysis(state: Dict[str, Any]) -> str:
    """
    Evaluates state and returns the name of the next node to execute.
    """
    # Phase 14.4: Unsupported evidence routes directly to abstention
    if state.get("unsupported_evidence"):
        return "direct_response"

    intent = state.get("detected_intent", "general_conversation")

    # Phase 7: Human Escalation & Customer Profile / Consent
    if intent == "human_escalation":
        return "human_escalation"

    if intent in ("customer_collection", "consent_withdrawal", "contact_capture"):
        return "customer_collection"

    # Phase 8: Appointment Booking / Reschedule / Cancel / Check
    if intent in ("appointment_booking", "appointment_reschedule", "appointment_cancel", "appointment_check", "appointment_book"):
        return "appointment_booking"

    if state.get("out_of_market") or intent in ("out_of_market", "unsupported_request"):
        return "direct_response"

    intent = state.get("detected_intent", "general_conversation")
    missing = state.get("missing_information", [])

    if state.get("requires_clarification") or intent == "clarification_required" or (missing and not state.get("property_search_params")):
        return "ask_clarification"

    if intent == "combined_request":
        return "combined_tool"

    if intent in ("property_search", "property_comparison"):
        return "property_search"

    if intent in ("property_details", "property_availability", "property_pricing"):
        if state.get("active_property_id"):
            return "property_details"
        return "property_search"

    if intent in ("buying_procedure", "rental_procedure", "company_policy", "policy_question", "legal_tenancy_question", "location_recommendation"):
        return "rag_retrieval"

    if intent == "general_conversation" or not state.get("requires_tools", True):
        return "direct_response"

    # Default fallback: if any search parameters exist, search properties, else RAG
    if state.get("property_search_params"):
        return "property_search"

    return "rag_retrieval"
