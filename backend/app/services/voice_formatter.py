"""
voice_formatter.py — EstateVoice AI Phase 10.2

Conversational Voice Presentation Layer & Hard Safety Check.
Transforms raw agent and tool responses into natural, human-like spoken dialogue
for Piper TTS. Guarantees that internal property IDs (e.g. EV-001, EV 001, EV001)
and technical metadata NEVER reach Piper TTS unless caller explicitly asks for the ID.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

BEDROOM_MAP = {
    0: "studio",
    1: "one-bedroom",
    2: "two-bedroom",
    3: "three-bedroom",
    4: "four-bedroom",
    5: "five-bedroom",
    6: "six-bedroom",
}

NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
}


def _format_date(m: Optional[re.Match]) -> str:
    """Converts YYYY-MM-DD into natural spoken date like 'November 27th'."""
    if not m:
        return ""
    d_str = m.group(0)
    try:
        dt = datetime.strptime(d_str, "%Y-%m-%d")
        day = dt.day
        suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        return dt.strftime(f"%B {day}{suffix}")
    except Exception:
        return d_str


def _format_time(t_str: str) -> str:
    """Converts 24-hr HH:MM time into 12-hr spoken time like '10:00 AM' or '2:00 PM'."""
    try:
        dt = datetime.strptime(t_str.strip(), "%H:%M")
        return dt.strftime("%I:%M %p").lstrip("0")
    except Exception:
        return t_str


def format_currency_to_speech(text: str) -> str:
    """
    Converts currency representations like 'AED 110,000' or 'AED 2.5M'
    into natural spoken dirham expressions for Piper TTS.
    """
    if not text:
        return text

    # AED 110,000/year or AED 110,000 / year
    text = re.sub(
        r"\bAED\s*([0-9,]+(?:\.\d+)?)\s*(?:/\s*(?:year|yr|annum)|per\s*year)\b",
        r"\1 dirhams per year",
        text,
        flags=re.I,
    )
    # AED 110,000/month
    text = re.sub(
        r"\bAED\s*([0-9,]+(?:\.\d+)?)\s*(?:/\s*(?:month|mo)|per\s*month)\b",
        r"\1 dirhams per month",
        text,
        flags=re.I,
    )
    # AED 2.5M or 2.5 million AED
    text = re.sub(
        r"\bAED\s*(\d+(?:\.\d+)?)\s*(?:M|million)\b",
        r"\1 million dirhams",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*(?:M|million)\s*AED\b",
        r"\1 million dirhams",
        text,
        flags=re.I,
    )
    # AED 150k or 150k AED
    text = re.sub(
        r"\bAED\s*(\d+(?:\.\d+)?)\s*(?:k|thousand)\b",
        r"\1 thousand dirhams",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*(?:k|thousand)\s*AED\b",
        r"\1 thousand dirhams",
        text,
        flags=re.I,
    )
    # AED 110,000
    text = re.sub(
        r"\bAED\s*([0-9,]+(?:\.\d+)?)\b",
        r"\1 dirhams",
        text,
        flags=re.I,
    )
    # 110,000 AED
    text = re.sub(
        r"\b([0-9,]+(?:\.\d+)?)\s*AED\b",
        r"\1 dirhams",
        text,
        flags=re.I,
    )
    return text


def format_time_to_natural_speech(text: str) -> str:
    """
    Converts 24-hr time strings like '09:30' or '14:00' into natural 12-hr
    spoken times like '9:30 AM' or '2:00 PM' when not already followed by AM/PM.
    """
    if not text:
        return text

    def _replace_time(m: re.Match) -> str:
        t_str = m.group(1)
        try:
            dt = datetime.strptime(t_str.strip(), "%H:%M")
            return dt.strftime("%I:%M %p").lstrip("0")
        except Exception:
            return t_str

    pattern = r"\b((?:[01]?[0-9]|2[0-3]):[0-5][0-9])\b(?!\s*(?:AM|PM|am|pm))"
    return re.sub(pattern, _replace_time, text)


def clean_robotic_phrasing(text: str) -> str:
    """
    Strips robotic, repetitive consultant openers and database references
    to make voice delivery sound like a warm, natural property advisor.
    """
    if not text:
        return text

    fillers = [
        r"(?:certainly|sure|of course|absolutely|i understand|definitely)[!.,]\s*",
        r"(?:according to (?:our|the) database|based on (?:our|the) database|from our database|in our database)[,:]?\s*",
        r"(?:according to (?:our|the) records|based on (?:our|the) records)[,:]?\s*",
        r"(?:as per (?:our|the) database|as per (?:our|the) records)[,:]?\s*",
        r"as an ai (?:property )?(?:consultant|assistant)[,:]?\s*",
    ]
    for pattern in fillers:
        text = re.sub(r"^(?:" + pattern + r")", "", text, flags=re.I)
        text = re.sub(r"(?<=[.!?\n])\s*(?:" + pattern + r")", " ", text, flags=re.I)

    # Ensure space after punctuation
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)
    # Capitalize first letter of each sentence
    text = re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )
    return text.strip()


def is_asking_for_id(user_message: str) -> bool:
    """Checks whether caller explicitly asked for property ID or reference code."""
    if not user_message:
        return False
    lower = user_message.lower()
    triggers = [
        "property id",
        "property code",
        "what is the id",
        "what's the id",
        "what is the code",
        "what's the code",
        "code for that property",
        "id for that property",
        "give me the id",
        "give me the code",
        "tell me the id",
        "tell me the code",
        "reference number",
        "listing id",
        "listing code",
    ]
    return any(t in lower for t in triggers)


def strip_and_rephrase_property_ids(text: str, user_asked_id: bool = False) -> str:
    """
    Hard Safety Guard: Strips and rephrases any internal property IDs
    (e.g., EV-001, EV 001, EV001, Property EV-001, Property EV-013)
    preserving natural grammar and flow.
    """
    if not text or user_asked_id:
        return text

    # 1. 'Property EV-001:' or 'EV-001:' at line/sentence start
    # e.g. "Property EV-001: Located in Dubai Marina..." -> "Located in Dubai Marina..."
    text = re.sub(
        r"(?:^|(?<=[.!?\n]))\s*(?:Property\s+)?EV[\s\-]*\d{1,4}\s*[:\-–—]\s*",
        "",
        text,
        flags=re.I,
    )

    # 2. 'Property EV-001:' mid-sentence
    # e.g. "We offer Property EV-001: Located in..." -> "We offer Located in..."
    text = re.sub(
        r"\bProperty\s+EV[\s\-]*\d{1,4}\s*[:\-–—]\s*",
        "",
        text,
        flags=re.I,
    )

    # 3. Parenthetical IDs: (Property EV-001), (EV-001), (EV 001), (EV001), (ID: EV-001)
    text = re.sub(
        r"\(\s*(?:Property\s+)?(?:ID\s*:\s*)?EV[\s\-]*\d{1,4}\s*\)",
        "",
        text,
        flags=re.I,
    )

    # 4. Noun phrase references: 'property EV-006' -> 'the property', 'EV-001' -> 'the property'
    text = re.sub(
        r"\b(?:property\s+)?EV[\s\-]*\d{1,4}\b",
        "the property",
        text,
        flags=re.I,
    )

    # 5. Standalone 'EV###' or 'EV ###' or 'EV-###'
    text = re.sub(r"\bEV[\s\-]*\d{1,4}\b", "the property", text, flags=re.I)

    # 6. Clean duplicates & grammatical artifacts
    text = re.sub(r"\bthe property\s+the property\b", "the property", text, flags=re.I)
    text = re.sub(r"\bthe property\s*,\s*this\b", "This", text, flags=re.I)
    text = re.sub(r"\bthe property\s*:\s*", "", text, flags=re.I)

    # 7. Sentence capitalization after prefix removal
    text = re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )

    # 8. Spacing and punctuation cleanup
    text = re.sub(r"\s+([.,?!])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def format_property_summary(
    properties: List[Dict[str, Any]],
    user_message: str = "",
    total_matches: Optional[int] = None,
) -> str:
    """
    Creates a natural conversational summary from structured property records.
    Follows voice formatting rules:
    - Never speaks internal property IDs unless caller asked.
    - Converts 2BR/3BR to two-bedroom/three-bedroom.
    - Accurately reports the total count of matches.
    - Mentions property type, bedrooms, location, price, furnished status for all displayed options.
    - Proactively asks which property the customer prefers or if they want to schedule a viewing.
    """
    if not properties:
        return (
            "I could not find matching properties in our listings for those criteria. "
            "Would you like to adjust your budget, location, or bedroom preferences?"
        )

    n = total_matches if total_matches is not None else len(properties)
    props = properties[:4]
    ask_id = is_asking_for_id(user_message)

    if n == 1:
        p = props[0]
        beds = p.get("bedrooms", 0)
        bed_str = BEDROOM_MAP.get(beds, f"{beds}-bedroom" if beds else "studio")
        ptype = str(p.get("property_type", "property")).lower()
        loc = p.get("location", "Dubai")
        price = p.get("price", 0)
        ttype = str(p.get("transaction_type", "rent")).lower()
        term = "per year" if ttype == "rent" else ""
        furn = "furnished" if p.get("furnished") else "unfurnished"
        features = p.get("property_features", [])
        feat_str = f", featuring {features[0].lower()}" if features else ""
        id_phrase = f" with reference code {p.get('property_id')}" if ask_id else ""

        res = (
            f"I found a {bed_str} {ptype} in {loc}{id_phrase} available for {ttype} at AED {price:,.0f} {term}. "
            f"It is {furn}{feat_str}. "
            f"Would you like to schedule a viewing to see it in person?"
        ).replace("  ", " ").strip()
        return strip_and_rephrase_property_ids(res, user_asked_id=ask_id)

    elif n == 2:
        p1, p2 = props[0], props[1]
        b1 = BEDROOM_MAP.get(p1.get("bedrooms", 0), "apartment")
        b2 = BEDROOM_MAP.get(p2.get("bedrooms", 0), "apartment")
        t1 = str(p1.get("property_type", "apartment")).lower()
        t2 = str(p2.get("property_type", "apartment")).lower()
        l1 = p1.get("location", "Dubai")
        l2 = p2.get("location", "Dubai")
        pr1 = p1.get("price", 0)
        pr2 = p2.get("price", 0)
        f1 = "furnished" if p1.get("furnished") else "unfurnished"
        f2 = "furnished" if p2.get("furnished") else "unfurnished"

        same_type = (b1 == b2 and t1 == t2)
        intro = f"I found two {b1} {t1}s for you." if same_type else "I found two options for you."

        id1 = f" (code {p1.get('property_id')})" if ask_id else ""
        id2 = f" (code {p2.get('property_id')})" if ask_id else ""

        desc1 = (
            f"The first is in {l1}{id1} for AED {pr1:,.0f} and is {f1}"
            if same_type
            else f"The first is a {b1} {t1} in {l1}{id1} for AED {pr1:,.0f} and is {f1}"
        )
        desc2 = (
            f"and the second is in {l2}{id2} for AED {pr2:,.0f} and is {f2}"
            if same_type
            else f"and the second is a {b2} {t2} in {l2}{id2} for AED {pr2:,.0f} and is {f2}"
        )

        res = (
            f"{intro} {desc1}, {desc2}. "
            f"Which property do you prefer, or would you like to schedule a viewing?"
        ).replace("  ", " ").strip()
        return strip_and_rephrase_property_ids(res, user_asked_id=ask_id)

    elif n == 3:
        p1, p2, p3 = props[0], props[1], props[2]
        b1 = BEDROOM_MAP.get(p1.get("bedrooms", 0), "apartment")
        b2 = BEDROOM_MAP.get(p2.get("bedrooms", 0), "apartment")
        b3 = BEDROOM_MAP.get(p3.get("bedrooms", 0), "apartment")
        l1, l2, l3 = p1.get("location", "Dubai"), p2.get("location", "Dubai"), p3.get("location", "Dubai")
        pr1, pr2, pr3 = p1.get("price", 0), p2.get("price", 0), p3.get("price", 0)
        f1 = "furnished" if p1.get("furnished") else "unfurnished"
        f2 = "furnished" if p2.get("furnished") else "unfurnished"
        f3 = "furnished" if p3.get("furnished") else "unfurnished"

        res = (
            f"I found 3 matching options for you: "
            f"the first is in {l1} for AED {pr1:,.0f} ({f1}), "
            f"the second is in {l2} for AED {pr2:,.0f} ({f2}), "
            f"and the third is in {l3} for AED {pr3:,.0f} ({f3}). "
            f"Which property do you prefer, or would you like to schedule a viewing?"
        ).replace("  ", " ").strip()
        return strip_and_rephrase_property_ids(res, user_asked_id=ask_id)

    else:
        # 4 or more properties
        displayed_parts = []
        for idx, p in enumerate(props[:3]):
            ord_name = ["first", "second", "third"][idx]
            b = BEDROOM_MAP.get(p.get("bedrooms", 0), "apartment")
            loc = p.get("location", "Dubai")
            price = p.get("price", 0)
            displayed_parts.append(f"the {ord_name} is a {b} in {loc} for AED {price:,.0f}")

        details_str = ", ".join(displayed_parts)
        res = (
            f"I found {n} matching options in total. Here are 3 of the best: "
            f"{details_str}. "
            f"Which property do you prefer, or would you like to schedule a viewing?"
        ).replace("  ", " ").strip()
        return strip_and_rephrase_property_ids(res, user_asked_id=ask_id)


def format_spoken_response(
    agent_reply: str,
    retrieved_properties: Optional[List[Dict[str, Any]]] = None,
    intent: Optional[str] = None,
    user_message: Optional[str] = None,
) -> str:
    """
    Transforms any agent response into natural conversational spoken dialogue for TTS.
    Guarantees:
    - Internal property IDs (EV-001, EV 001, EV001, Property EV-###) are stripped & rephrased
    - 2BR/3BR abbreviations converted to words
    - Multiple properties summarized conversationally
    - Technical IDs (APPT, EMAIL, ESC, CUST) and demo brackets removed
    """
    if not agent_reply:
        return agent_reply

    user_msg = user_message or ""
    ask_id = is_asking_for_id(user_msg)
    text = agent_reply

    # 1. Appointment Confirmation Request (key-value block)
    if "would you like me to confirm this booking" in text.lower():
        m_date = re.search(r"Date\s*:\s*(\d{4}-\d{2}-\d{2})", text)
        m_time = re.search(r"Time\s*:\s*(\d{1,2}:\d{2})", text)
        if m_date and m_time:
            d = _format_date(re.search(r"\d{4}-\d{2}-\d{2}", m_date.group(1)))
            t = _format_time(m_time.group(1))
            return (
                f"I would like to confirm your viewing appointment on {d} at {t} for 30 minutes. "
                f"Would you like me to go ahead and confirm this booking?"
            )

    # 2. Appointment Confirmed (key-value block with IDs and email notes)
    if "appointment has been confirmed" in text.lower():
        m_date = re.search(r"Date\s*:\s*(\d{4}-\d{2}-\d{2})", text)
        m_time = re.search(r"Time\s*:\s*(\d{1,2}:\d{2})", text)
        if m_date and m_time:
            d = _format_date(re.search(r"\d{4}-\d{2}-\d{2}", m_date.group(1)))
            t = _format_time(m_time.group(1))
            return (
                f"Thank you for calling EstateVoice Realty! Your viewing appointment has been confirmed for {d} at {t}. "
                f"A confirmation email has been sent to your inbox. "
                f"Please arrive 5 minutes early with a valid Emirates ID or passport. "
                f"Thank you for calling, and goodbye!"
            )

    # 3. Available Alternatives Block
    if "available alternatives" in text.lower() or "slot is not available" in text.lower():
        times = re.findall(r"(\d{4}-\d{2}-\d{2})\s+at\s+(\d{1,2}:\d{2})", text)
        if times:
            d_spoken = _format_date(re.search(r"\d{4}-\d{2}-\d{2}", times[0][0]))
            t_spokens = [_format_time(t[1]) for t in times]
            if len(t_spokens) > 1:
                t_str = ", ".join(t_spokens[:-1]) + f", or {t_spokens[-1]}"
            else:
                t_str = t_spokens[0]
            return (
                f"Sorry, that slot is not available due to a scheduling conflict. "
                f"We do have openings on {d_spoken} at {t_str}. "
                f"Would one of those times work for you?"
            )

    # 4. Property Search Results: Convert raw database lists or multi-property results
    if intent == "property_search" and not any(w in text.lower() for w in ["appointment", "confirm", "viewing", "visit"]):
        has_ev_in_text = bool(re.search(r"\b(?:Property\s+)?EV[\s\-]*\d{1,4}\b", text, re.I))
        is_raw_list = "\n-" in text or "\n•" in text or "### AVAILABLE" in text or "Title:" in text
        if retrieved_properties and (has_ev_in_text or is_raw_list or ("i found" not in text.lower() and len(retrieved_properties) >= 2)):
            if not ask_id:
                return format_property_summary(retrieved_properties, user_msg)

    # 5. Customer Profile Consent Confirmation Block
    if "your consent has been recorded. please confirm your details" in text.lower():
        m_name = re.search(r"Full Name\s*:\s*([^\n]+)", text)
        m_loc = re.search(r"in\s+([^\n]+)", text)
        m_budget = re.search(r"Budget\s*:\s*([^\n]+)", text)
        name_str = m_name.group(1).strip() if m_name else "Valued Client"
        loc_str = m_loc.group(1).strip() if m_loc else "Dubai"
        bud_str = m_budget.group(1).strip() if m_budget else "your target budget"
        return (
            f"Thank you, {name_str}! Your consent has been recorded. "
            f"Just to confirm: you are looking for properties in {loc_str} with a budget of {bud_str}. "
            f"Is this information correct?"
        )

    # 6. Human Escalation Block
    if "human support team" in text.lower() or "senior property specialist" in text.lower():
        prio_m = re.search(r"Priority\s*:\s*(\w+)", text, re.I)
        prio_str = f"with {prio_m.group(1).lower()} priority" if prio_m else "promptly"
        return (
            f"I have connected your request with our human support team, and a senior property specialist "
            f"has been assigned {prio_str}. An advisor will review your notes and reach out shortly. "
            f"In the meantime, feel free to let me know if you would like to explore properties or ask any questions!"
        )

    # 7. Customer Profile Registration Completed
    if "profile and property preferences have been successfully registered" in text.lower():
        return (
            "Thank you! Your profile and property preferences have been successfully registered with EstateVoice Realty. "
            "Our Dubai advisory team will contact you with curated options matching your criteria. "
            "Is there any particular area you would like to explore next?"
        )

    # 8. Appointment Reschedule Notice
    if "rescheduled to" in text.lower():
        m_date = re.search(r"\d{4}-\d{2}-\d{2}", text)
        m_time = re.search(r"\b(\d{1,2}:\d{2})\b", text)
        d = _format_date(m_date) if m_date else "the new date"
        t = _format_time(m_time.group(1)) if m_time else "the requested time"
        return (
            f"Your viewing appointment has been rescheduled to {d} at {t}. "
            f"Would you like me to send you an email confirmation?"
        )

    # 9. Appointment Cancellation Notice
    if "has been cancelled" in text.lower() and "appointment" in text.lower():
        m_date = re.search(r"\d{4}-\d{2}-\d{2}", text)
        d = f" on {_format_date(m_date)}" if m_date else ""
        return (
            f"Your viewing appointment{d} has been cancelled. "
            f"Would you like to schedule a viewing for another date or property?"
        )

    # 10. General Text Sanitization & Conversion for Spoken Voice
    # Strip markdown headers, bold, italics
    text = re.sub(r"#{1,6}\s*", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)

    # Strip citations, sources, and internal demo labels
    text = re.sub(r"\[local demo\s*—\s*[^\]]+\]", "", text, flags=re.I)
    text = re.sub(r"\(Source:\s*[^)]+\)", "", text, flags=re.I)
    text = re.sub(r"\[\d+\]\s*Source:\s*[^\n]+", "", text, flags=re.I)
    text = re.sub(r"\(Doc Type:[^)]+\)", "", text, flags=re.I)

    # Strip technical ticket, appointment, email, and customer IDs
    text = re.sub(r"\(Ticket ID:\s*[A-Za-z0-9\-]+(?:,\s*Priority:\s*\w+)?\)", "", text, flags=re.I)
    text = re.sub(r"\(Customer ID:\s*[A-Za-z0-9\-]+\)", "", text, flags=re.I)
    text = re.sub(r"\(Email ID:\s*[A-Za-z0-9\-]+\)", "", text, flags=re.I)
    text = re.sub(r"\(Workflow ID:\s*[A-Za-z0-9\-]+\)", "", text, flags=re.I)
    text = re.sub(r"\bTicket ID\s*:\s*[A-Za-z0-9\-]+", "", text, flags=re.I)
    text = re.sub(r"\bAppointment ID\s*:\s*[A-Za-z0-9\-]+", "", text, flags=re.I)
    text = re.sub(r"\bEmail ID\s*:\s*[A-Za-z0-9\-]+", "", text, flags=re.I)
    text = re.sub(r"\bCustomer ID\s*:\s*[A-Za-z0-9\-]+", "", text, flags=re.I)
    text = re.sub(r"\bWorkflow ID\s*:\s*[A-Za-z0-9\-]+", "", text, flags=re.I)
    text = re.sub(r"\b(?:APPT|EMAIL|ESC|CUST|WF)-[A-Za-z0-9\-]+\b", "", text, flags=re.I)

    # Convert bedroom and property abbreviations
    text = re.sub(r"\b1\s*BR\b|\b1\s*bed(?:room)?s?\b", "one-bedroom", text, flags=re.I)
    text = re.sub(r"\b2\s*BR\b|\b2\s*bed(?:room)?s?\b", "two-bedroom", text, flags=re.I)
    text = re.sub(r"\b3\s*BR\b|\b3\s*bed(?:room)?s?\b", "three-bedroom", text, flags=re.I)
    text = re.sub(r"\b4\s*BR\b|\b4\s*bed(?:room)?s?\b", "four-bedroom", text, flags=re.I)
    text = re.sub(r"\b5\s*BR\b|\b5\s*bed(?:room)?s?\b", "five-bedroom", text, flags=re.I)
    text = re.sub(r"\bsqft\b|\bsq\.\s*ft\.?\b", "square feet", text, flags=re.I)

    # Convert status fields
    text = re.sub(r"\(\s*(Furnished|Unfurnished)\s*,\s*available\s*\)", r"(\1)", text, flags=re.I)
    text = re.sub(r"\bstatus\s*:\s*\w+\b", "", text, flags=re.I)
    text = re.sub(r"\bavailability_status\s*:\s*\w+\b", "", text, flags=re.I)

    # Convert dates and times
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", _format_date, text)
    text = re.sub(r"\bat\s+(\d{1,2}:\d{2})\b", lambda m: "at " + _format_time(m.group(1)), text)
    text = re.sub(r"\bon\s+(\d{1,2}:\d{2})\b", lambda m: "at " + _format_time(m.group(1)), text)

    # Clean bullet points and formatting
    text = re.sub(r"^[•\-\*]\s*", "", text, flags=re.M)
    text = re.sub(r"\n[•\-\*]\s*", " ", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\|", ",", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+([.,?!])", r"\1", text)
    text = re.sub(r"([.,?!]){2,}", r"\1", text)

    # Proactive follow-up question if presenting properties
    if retrieved_properties and not any(q in text.lower() for q in ["?", "would you like", "should we", "schedule"]):
        text += " Would you like to hear more details about one of these, or arrange a viewing?"

    # ABSOLUTE HARD SAFETY CHECK: Strip and rephrase any remaining EV property IDs
    text = strip_and_rephrase_property_ids(text, user_asked_id=ask_id)

    # Clean any robotic consultant openers or database references
    text = clean_robotic_phrasing(text)

    return text.strip()


def format_speech_for_tts(text: str, user_asked_id: bool = False) -> str:
    """
    Master speech presentation filter applied immediately before Piper TTS synthesis.
    Transforms raw or formatted agent replies into fluent, human-like spoken dialogue:
    - Strips robotic filler phrases ('Certainly!', 'According to the database')
    - Converts prices to natural dirham expressions ('AED 110,000' -> '110,000 dirhams')
    - Converts raw times to 12-hr spoken format ('09:30' -> '9:30 AM')
    - Converts raw dates to natural spoken calendar dates ('2026-11-27' -> 'November 27th')
    - Strips internal property IDs unless explicitly requested
    - Strips technical IDs, demo tags, markdown, and JSON artifacts
    - Converts lists to conversational flow with rhythmic breath pauses
    - Limits to one clear follow-up question
    """
    if not text:
        return text

    # 1. Clean robotic fillers & database references
    text = clean_robotic_phrasing(text)

    # 2. Strip internal property IDs (safety guard)
    text = strip_and_rephrase_property_ids(text, user_asked_id=user_asked_id)

    # 3. Strip JSON objects or technical dictionaries
    text = re.sub(r"\{[^{}]*\}", "", text)

    # 4. Strip citations, demo tags, and technical metadata
    text = re.sub(r"\[local demo\s*—\s*[^\]]+\]", "", text, flags=re.I)
    text = re.sub(r"\(Source:\s*[^)]+\)", "", text, flags=re.I)
    text = re.sub(r"\[\d+\]\s*Source:\s*[\w\.\-/\\]+", "", text, flags=re.I)
    text = re.sub(r"\(Doc Type:[^)]+\)", "", text, flags=re.I)
    text = re.sub(r"\(\s*Ticket ID:\s*[A-Za-z0-9\-]+(?:,\s*Priority:\s*\w+)?\s*\)", "", text, flags=re.I)
    text = re.sub(r"\(\s*(?:Customer|Email|Workflow|Appointment)\s*ID\s*:\s*[A-Za-z0-9\-]+\s*\)", "", text, flags=re.I)
    text = re.sub(r"\b(?:Ticket|Appointment|Email|Customer|Workflow)\s*ID\s*:\s*[A-Za-z0-9\-]+", "", text, flags=re.I)
    text = re.sub(r"\b(?:APPT|EMAIL|ESC|CUST|WF)-[A-Za-z0-9\-]+\b", "", text, flags=re.I)

    # 5. Convert bedroom abbreviations and units
    text = re.sub(r"\b1\s*BR\b|\b1\s*bed(?:room)?s?\b", "one-bedroom", text, flags=re.I)
    text = re.sub(r"\b2\s*BR\b|\b2\s*bed(?:room)?s?\b", "two-bedroom", text, flags=re.I)
    text = re.sub(r"\b3\s*BR\b|\b3\s*bed(?:room)?s?\b", "three-bedroom", text, flags=re.I)
    text = re.sub(r"\b4\s*BR\b|\b4\s*bed(?:room)?s?\b", "four-bedroom", text, flags=re.I)
    text = re.sub(r"\b5\s*BR\b|\b5\s*bed(?:room)?s?\b", "five-bedroom", text, flags=re.I)
    text = re.sub(r"\bsqft\b|\bsq\.\s*ft\.?\b", "square feet", text, flags=re.I)

    # 6. Convert prices to natural spoken currency
    text = format_currency_to_speech(text)

    # 7. Convert dates and times
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", _format_date, text)
    text = format_time_to_natural_speech(text)

    # 8. Clean markdown formatting
    text = re.sub(r"#{1,6}\s*", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)

    # 9. Convert bullet lists to conversational transitions
    text = re.sub(r"^[•\-\*]\s*", "", text, flags=re.M)
    text = re.sub(r"\n[•\-\*]\s*", ", ", text)

    # 10. Natural punctuation, breath pauses, and whitespace normalization
    text = re.sub(r"\|", ", ", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+([.,?!])", r"\1", text)
    text = re.sub(r"([.,?!]){2,}", r"\1", text)

    # 11. Final property ID safety re-check
    text = strip_and_rephrase_property_ids(text, user_asked_id=user_asked_id)

    return text.strip()
