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
from app.services.llm_service import LLMService, get_llm_service

logger = logging.getLogger(__name__)

# Known Dubai communities in our knowledge base
KNOWN_LOCATIONS = [
    "dubai marina", "palm jumeirah", "downtown dubai", "business bay",
    "jumeirah beach residence", "jbr", "jumeirah lake towers", "jlt",
    "jumeirah village circle", "jvc", "emirates hills", "dubai hills estate",
    "arabian ranches", "damac hills", "town square", "villanova",
    "mirdif", "deira", "difc", "barsha heights", "remraam", "mudon",
    "sobha hartland", "al reem", "al wasl", "international city", "jumeirah",
]

PROPERTY_ID_PATTERN = re.compile(r"\b(EV-\d{3})\b", re.IGNORECASE)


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

    # 0. Human Escalation Triggers (Phase 7)
    escalation_phrases = [
        "talk to a human", "speak to a human", "speak to an agent", "talk to an agent",
        "speak with an agent", "real person", "human agent", "human representative",
        "talk to someone", "representative", "speak to a representative", "call me",
        "speak to a manager", "manager", "file a complaint", "make a complaint",
        "i have a complaint", "complaint", "i want a human", "transfer me to a human",
        "customer service agent", "human please", "connect me with an agent",
        "connect me with an advisor", "advisor", "connect me with a specialist",
    ]
    if any(p in lower for p in escalation_phrases):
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

    # 1. General conversation / greetings
    greetings = {"hello", "hi", "hey", "good morning", "good afternoon", "good evening", "how are you", "who are you"}
    cleaned_greeting = re.sub(r"[^\w\s]", "", lower).strip()
    if cleaned_greeting in greetings or lower in ("thanks", "thank you", "bye", "goodbye"):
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

    # 3. Policy & Procedure questions
    policy_keywords = {
        "viewing_policy": ["viewing policy", "cancel a viewing", "cancellation policy", "viewing hours", "rebooking fee"],
        "rental_process": ["rental process", "how to rent", "ejari", "dewa deposit", "rental contract", "post-dated cheque"],
        "buying_process": ["buying process", "how to buy", "purchase property", "mortgage pre-approval", "title deed", "dld fee", "memorandum of understanding", "form f"],
        "documentation_requirements": ["required documents", "what documents do i need", "documentation requirements"],
        "company_profile": ["company profile", "about estatevoice", "who owns estatevoice", "office location", "rera registration"],
    }

    # Check for combined request: user asks for property AND rental/buying requirements
    is_combined = (
        ("apartment" in lower or "villa" in lower or "townhouse" in lower or "property" in lower) and
        any(w in lower for w in ["and explain", "and what documents", "and how do i rent", "and how do i buy", "and tell me about ejari"])
    )

    if is_combined:
        return None  # Pass to full analyzer / combined handler

    for doc_type, keywords in policy_keywords.items():
        if any(kw in lower for kw in keywords):
            intent_map = {
                "viewing_policy": "company_policy",
                "documentation_requirements": "company_policy",
                "company_profile": "company_policy",
                "rental_process": "rental_procedure",
                "buying_process": "buying_procedure",
            }
            return {
                "intent": intent_map.get(doc_type, "company_policy"),
                "confidence": 0.90,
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


def extract_search_parameters(text: str) -> Dict[str, Any]:
    """Extract property filtering parameters using regex & keyword maps."""
    params: Dict[str, Any] = {}
    lower = text.lower()

    # Location
    for loc in KNOWN_LOCATIONS:
        if loc in lower:
            # Normalize display name
            display_loc = " ".join(w.capitalize() for w in loc.split())
            if loc == "jbr":
                display_loc = "Jumeirah Beach Residence"
            elif loc == "jlt":
                display_loc = "Jumeirah Lake Towers"
            elif loc == "jvc":
                display_loc = "Jumeirah Village Circle"
            params["location"] = display_loc
            break

    # Transaction Type
    if re.search(r"\b(rent|rental|lease|leasing)\b", lower):
        params["transaction_type"] = "rent"
    elif re.search(r"\b(buy|sale|purchase|invest)\b", lower):
        params["transaction_type"] = "buy"

    # Property Type
    if "apartment" in lower or "flat" in lower:
        params["property_type"] = "apartment"
    elif "villa" in lower:
        params["property_type"] = "villa"
    elif "townhouse" in lower:
        params["property_type"] = "townhouse"
    elif "penthouse" in lower:
        params["property_type"] = "penthouse"
    elif "studio" in lower:
        params["property_type"] = "studio"
        params["bedrooms"] = 0

    # Bedrooms (e.g. "2 bedroom", "2br", "3 bed", "two bedroom", "3-bedroom")
    bed_match = re.search(r"\b(\d+)\s*[-\s]?\s*(?:bed|bedroom|bedrooms|br|beds)\b", lower)
    if bed_match:
        params["bedrooms"] = int(bed_match.group(1))
    elif "one bedroom" in lower or "1 bedroom" in lower:
        params["bedrooms"] = 1
    elif "two bedroom" in lower or "2 bedroom" in lower:
        params["bedrooms"] = 2
    elif "three bedroom" in lower or "3 bedroom" in lower:
        params["bedrooms"] = 3
    elif "four bedroom" in lower or "4 bedroom" in lower:
        params["bedrooms"] = 4
    elif "five bedroom" in lower or "5 bedroom" in lower:
        params["bedrooms"] = 5

    # Budget / Price (e.g. "under 120000", "below 120,000", "aed 100k", "max 150000", "budget 2.5m aed", "maximum budget is 100,000")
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
        # Check standalone "<num>k aed" or "<num>m aed"
        standalone_budget = re.search(r"\b(\d+(?:,\d+)*(?:\.\d+)?)\s*(k|m|million|thousand)\s*(?:aed|dirhams)?\b", lower)
        if standalone_budget:
            num = float(standalone_budget.group(1).replace(",", ""))
            unit = standalone_budget.group(2).lower()
            if unit in ("k", "thousand"):
                num *= 1000
            elif unit in ("m", "million"):
                num *= 1000000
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
    if "unfurnished" in lower or "not furnished" in lower:
        params["furnished"] = False
    elif "furnished" in lower:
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
    Fallback classifier using local LLM when rule-based pattern matching is inconclusive.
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
        return {
            "intent": data.get("intent", "property_search"),
            "confidence": float(data.get("confidence", 0.85)),
            "property_id": data.get("property_id"),
            "search_params": data.get("search_params", {}),
            "knowledge_query": data.get("knowledge_query") or message,
            "missing_information": data.get("missing_information", []),
        }
    except Exception as exc:
        logger.warning(f"LLM intent classification fallback failed ({exc}); using heuristic search intent")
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
    Master analyzer that determines intent, merges filters across multi-turn conversation,
    resolves coreferences, and flags missing information.
    """
    # 1. Try deterministic fast-path
    det = extract_deterministic_intent(user_message, active_property_id=active_property_id)

    if det:
        analysis = det
    else:
        # Check if user message adds filters to an ongoing property search
        new_params = extract_search_parameters(user_message)
        if new_params and (existing_search_params or any(k in new_params for k in ["location", "property_type", "bedrooms", "max_price", "min_price"])):
            analysis = {
                "intent": "property_search",
                "confidence": 0.90,
                "property_id": None,
                "search_params": new_params,
                "knowledge_query": None,
                "missing_information": [],
            }
        else:
            # Fall back to local LLM classification
            analysis = classify_intent_with_llm(
                user_message,
                recent_messages=recent_messages or [],
                llm_service=llm_service,
            )

    # 2. Extract and merge search parameters across multi-turn
    new_extracted = extract_search_parameters(user_message)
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
    id_match = PROPERTY_ID_PATTERN.search(user_message)
    if id_match:
        target_property_id = id_match.group(1).upper()

    return {
        "intent": analysis.get("intent", "general_conversation"),
        "confidence": analysis.get("confidence", 0.9),
        "property_id": target_property_id,
        "search_params": merged_params,
        "knowledge_query": analysis.get("knowledge_query") or user_message,
        "missing_information": analysis.get("missing_information", []),
    }


# ---------------------------------------------------------------------------
# LangGraph Conditional Routing Function
# ---------------------------------------------------------------------------

def route_after_intent_analysis(state: Dict[str, Any]) -> str:
    """
    Evaluates state and returns the name of the next node to execute.
    """
    intent = state.get("detected_intent", "general_conversation")

    # Phase 7: Human Escalation & Customer Profile / Consent
    if intent == "human_escalation":
        return "human_escalation"

    if intent in ("customer_collection", "consent_withdrawal"):
        return "customer_collection"

    # Phase 8: Appointment Booking / Reschedule / Cancel / Check
    if intent in ("appointment_booking", "appointment_reschedule", "appointment_cancel", "appointment_check"):
        return "appointment_booking"

    if state.get("out_of_market") or intent == "out_of_market":
        return "direct_response"

    intent = state.get("detected_intent", "general_conversation")
    missing = state.get("missing_information", [])

    if state.get("requires_clarification") or intent == "clarification_required" or (missing and not state.get("property_search_params")):
        return "ask_clarification"

    if intent == "combined_request":
        return "combined_tool"

    if intent == "property_search":
        return "property_search"

    if intent in ("property_details", "property_availability", "property_pricing"):
        if state.get("active_property_id"):
            return "property_details"
        return "property_search"

    if intent in ("buying_procedure", "rental_procedure", "company_policy", "location_recommendation"):
        return "rag_retrieval"

    if intent == "general_conversation" or not state.get("requires_tools", True):
        return "direct_response"

    # Default fallback: if any search parameters exist, search properties, else RAG
    if state.get("property_search_params"):
        return "property_search"

    return "rag_retrieval"
