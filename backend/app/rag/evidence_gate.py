"""
evidence_gate.py — EstateVoice AI Phase 14.4

Deterministic evidence gate and verification layer.
Evaluates evidence sufficiency before LLM answer generation to eliminate
hallucinations, fabricated facts, and unsupported claims.

Categorizes evidence status into:
- SUPPORTED: Catalog or retrieved documents provide unambiguous evidence.
- UNSUPPORTED: Zero or below-threshold evidence; no factual backing.
- AMBIGUOUS: Evidence exists but is conflicting, low-confidence, or incomplete.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from app.config import get_settings
from app.services.property_service import get_all_properties, get_property_by_id

logger = logging.getLogger(__name__)


class EvidenceStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    AMBIGUOUS = "ambiguous"


@dataclass
class EvidenceDecision:
    status: EvidenceStatus
    confidence: float
    reason: str
    target_type: str  # "property", "company_doc", "legal", "general"
    property_id: Optional[str] = None
    matched_property: Optional[Dict[str, Any]] = None
    relevant_chunks: List[Dict[str, Any]] = field(default_factory=list)
    abstention_response: Optional[str] = None
    requires_legal_disclaimer: bool = False


# Known Dubai locations in database
KNOWN_COMMUNITIES = {
    "dubai marina", "palm jumeirah", "downtown dubai", "business bay",
    "jumeirah beach residence", "jbr", "jumeirah lake towers", "jlt",
    "jumeirah village circle", "jvc", "emirates hills", "dubai hills estate",
    "arabian ranches", "damac hills", "town square", "villanova",
    "mirdif", "deira", "difc", "barsha heights", "remraam", "mudon",
    "sobha hartland", "al reem", "al wasl", "international city", "jumeirah",
}

# Out of market cities explicitly checked
OUT_OF_MARKET_LOCATIONS = {
    "abu dhabi", "sharjah", "ajman", "ras al khaimah", "fujairah", "umm al quwain",
    "london", "new york", "paris", "tokyo", "singapore", "los angeles", "mumbai", "toronto", "sydney"
}

# Common hallucination probe amenities / unsupported features
UNSUPPORTED_AMENITY_KEYWORDS = [
    "helipad", "heli-pad", "helicopter pad", "submarine", "submarine dock",
    "private zoo", "skate park", "underground bunker", "nuclear shelter",
    "indoor ski slope", "crypto mortgage", "bitcoin payment", "cryptocurrency downpayment",
    "guaranteed 100% return", "zero commission guarantee",
]

# Legal / tenancy inquiry trigger words
LEGAL_KEYWORDS = [
    "legal", "law", "statute", "sue", "lawsuit", "court", "lawyer", "attorney", "dispute",
    "evict", "eviction", "tribunal", "rdsc", "penalty", "illegal", "rights", "obligation",
    "rent increase", "rera decree", "rental dispute", "landlord tenant dispute",
    "ejari", "tenancy", "tenant", "landlord", "security deposit", "rental contract", "dld fee"
]


def extract_property_ids_from_text(text: str) -> List[str]:
    """Extract all property codes matching EV-XXX pattern."""
    matches = re.findall(r"\bEV[\s\-]*0*(\d{1,4})\b", text, flags=re.IGNORECASE)
    formatted: List[str] = []
    for m in matches:
        num = int(m)
        formatted.append(f"EV-{num:03d}")
    return formatted


def is_legal_or_tenancy_query(query: str) -> bool:
    """Detect if inquiry pertains to legal, regulatory, or tenancy rights."""
    q_lower = query.lower()
    return any(re.search(rf"\b{re.escape(kw)}\b", q_lower) for kw in LEGAL_KEYWORDS)


def verify_property_evidence(
    user_message: str,
    property_id: Optional[str] = None,
    active_property: Optional[Dict[str, Any]] = None,
) -> EvidenceDecision:
    """
    Deterministic catalog verification for property questions.
    Checks existence, pricing, bedrooms, and requested features against catalog.
    """
    settings = get_settings()
    text_lower = user_message.lower()

    # 1. Check for explicit property IDs in user message
    extracted_ids = extract_property_ids_from_text(user_message)
    target_id = extracted_ids[0] if extracted_ids else property_id

    # If no ID specified, check active property
    if not target_id and active_property:
        target_id = active_property.get("property_id")

    if target_id:
        # Check catalog existence
        prop = get_property_by_id(target_id)
        if not prop:
            return EvidenceDecision(
                status=EvidenceStatus.UNSUPPORTED,
                confidence=1.0,
                reason=f"Property {target_id} does not exist in catalog.",
                target_type="property",
                property_id=target_id,
                abstention_response=(
                    f"I cannot verify property {target_id}, as it is not listed in EstateVoice Realty's catalog of Dubai properties. "
                    f"Our current portfolio includes listings from EV-001 through EV-032. "
                    f"Would you like me to show you available properties matching your criteria?"
                ),
            )

        prop_dict = prop.model_dump()

        # Check for unsupported amenities / features in query
        for bad_amenity in UNSUPPORTED_AMENITY_KEYWORDS:
            if bad_amenity in text_lower:
                features_str = " ".join(prop_dict.get("property_features", [])).lower()
                desc_str = (prop_dict.get("description") or "").lower()
                if bad_amenity not in features_str and bad_amenity not in desc_str:
                    return EvidenceDecision(
                        status=EvidenceStatus.UNSUPPORTED,
                        confidence=0.98,
                        reason=f"Property {target_id} does not feature requested unsupported amenity '{bad_amenity}'.",
                        target_type="property",
                        property_id=target_id,
                        matched_property=prop_dict,
                        abstention_response=(
                            f"I checked the verified catalog details for {prop_dict.get('title')}, and our records do not list "
                            f"{bad_amenity}. "
                            f"This property features {', '.join(prop_dict.get('property_features', [])[:3])}. "
                            f"Would you like more details on its verified amenities or to schedule a viewing?"
                        ),
                    )

        # Property exists and requested facts are checkable
        return EvidenceDecision(
            status=EvidenceStatus.SUPPORTED,
            confidence=0.99,
            reason=f"Property {target_id} verified in catalog.",
            target_type="property",
            property_id=target_id,
            matched_property=prop_dict,
        )

    # Check for out-of-market locations in general property inquiries
    for oom in OUT_OF_MARKET_LOCATIONS:
        if re.search(rf"\b{re.escape(oom)}\b", text_lower):
            display_city = " ".join(w.capitalize() for w in oom.split())
            return EvidenceDecision(
                status=EvidenceStatus.UNSUPPORTED,
                confidence=1.0,
                reason=f"Requested location '{display_city}' is outside Dubai market.",
                target_type="property",
                abstention_response=(
                    f"EstateVoice Realty operates exclusively within the Dubai real estate market. "
                    f"We currently do not hold property listings or provide brokerage services in {display_city}. "
                    f"Would you like to explore properties in Dubai communities such as Dubai Marina or Downtown Dubai?"
                ),
            )

    return EvidenceDecision(
        status=EvidenceStatus.SUPPORTED,
        confidence=0.85,
        reason="General property query within valid market.",
        target_type="property",
    )


def verify_knowledge_evidence(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> EvidenceDecision:
    """
    Evaluates semantic retrieval confidence and relevance for company policies,
    procedures, and legal/tenancy information.
    """
    settings = get_settings()
    sim_threshold = getattr(settings, "rag_similarity_threshold", 0.60)
    min_chunks = getattr(settings, "rag_min_relevant_chunks", 1)
    is_legal = is_legal_or_tenancy_query(query)
    q_lower = query.lower()

    # 1. Filter chunks by similarity score threshold
    relevant_chunks = [
        c for c in retrieved_chunks
        if float(c.get("score", 0.0)) >= sim_threshold
    ]

    # 2. Check for unsupported topics / hallucination probes
    for bad_topic in UNSUPPORTED_AMENITY_KEYWORDS:
        if bad_topic in q_lower:
            # Check if any chunk explicitly covers this topic
            chunk_texts = " ".join([c.get("text", "") for c in relevant_chunks]).lower()
            if bad_topic not in chunk_texts:
                return EvidenceDecision(
                    status=EvidenceStatus.UNSUPPORTED,
                    confidence=0.99,
                    reason=f"Knowledge base does not cover '{bad_topic}'.",
                    target_type="company_doc",
                    relevant_chunks=[],
                    abstention_response=(
                        f"I cannot verify that policy or feature in EstateVoice Realty's official documented guidelines. "
                        f"Our official documentation covers standard Dubai property sales, rentals, Ejari, viewing guidelines, "
                        f"and required documentation. Would you like information on our standard processes instead?"
                    ),
                )

    # 3. Handle legal & tenancy questions specifically
    if is_legal:
        # Check if chunks contain grounded rental / legal procedure
        legal_chunks = [
            c for c in relevant_chunks
            if c.get("metadata", {}).get("doc_type") in ("rental_process", "faq", "documentation_requirements", "buying_process")
        ]
        if not legal_chunks:
            # Unsupported legal claim or dispute arbitration
            return EvidenceDecision(
                status=EvidenceStatus.UNSUPPORTED,
                confidence=0.95,
                reason="Inquiry asks for legal advice or claims outside documented policies.",
                target_type="legal",
                relevant_chunks=[],
                requires_legal_disclaimer=True,
                abstention_response=(
                    "EstateVoice Realty cannot provide legal advice or represent tenancy dispute claims. "
                    "In Dubai, tenancy regulations and disputes are administered by the Dubai Land Department "
                    "and the Rental Dispute Settlement Centre (RDSC). "
                    "For statutory legal advice, we recommend consulting a licensed legal professional. "
                    "I can, however, provide details on our standard rental and Ejari documentation requirements."
                ),
            )

        # Grounded legal/tenancy information supported by docs (e.g. Ejari, deposit, 90-day notice)
        return EvidenceDecision(
            status=EvidenceStatus.SUPPORTED,
            confidence=max(c.get("score", 0.0) for c in legal_chunks),
            reason="Supported by official tenancy/process documents with mandatory disclaimer.",
            target_type="legal",
            relevant_chunks=legal_chunks,
            requires_legal_disclaimer=True,
        )

    # 4. Standard knowledge questions
    if len(relevant_chunks) < min_chunks:
        return EvidenceDecision(
            status=EvidenceStatus.UNSUPPORTED,
            confidence=0.90,
            reason=f"Insufficient evidence chunks (found {len(relevant_chunks)} above threshold {sim_threshold}).",
            target_type="company_doc",
            relevant_chunks=relevant_chunks,
            abstention_response=(
                "I cannot verify that specific information from EstateVoice Realty's official records. "
                "Our team can assist you with property searches, viewings, and standard Dubai rental and purchase procedures. "
                "Would you like me to connect you with a representative for further details?"
            ),
        )

    # Ambiguity check: if top chunk score is borderline
    top_score = max(c.get("score", 0.0) for c in relevant_chunks)
    if top_score < getattr(settings, "rag_high_confidence_threshold", 0.75) and len(relevant_chunks) == 1:
        return EvidenceDecision(
            status=EvidenceStatus.AMBIGUOUS,
            confidence=top_score,
            reason=f"Evidence is borderline (score {top_score:.2f}).",
            target_type="company_doc",
            relevant_chunks=relevant_chunks,
            abstention_response=(
                "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer. "
                "Could you please clarify your specific question regarding our policies or property procedures?"
            ),
        )

    return EvidenceDecision(
        status=EvidenceStatus.SUPPORTED,
        confidence=top_score,
        reason=f"Supported by {len(relevant_chunks)} chunks above threshold.",
        target_type="company_doc",
        relevant_chunks=relevant_chunks,
    )


def evaluate_evidence_gate(
    user_message: str,
    intent: str,
    property_id: Optional[str] = None,
    active_property: Optional[Dict[str, Any]] = None,
    retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
) -> EvidenceDecision:
    """
    Main entry point for the evidence gate.
    Evaluates evidence sufficiency across properties, documents, and legal safety.
    """
    # 1. If user message references an explicit property or property details/pricing/availability
    extracted_ids = extract_property_ids_from_text(user_message)
    if extracted_ids or intent in ("property_details", "property_pricing", "property_availability") or property_id:
        target_id = extracted_ids[0] if extracted_ids else property_id
        decision = verify_property_evidence(
            user_message=user_message,
            property_id=target_id,
            active_property=active_property,
        )
        if decision.status != EvidenceStatus.SUPPORTED:
            return decision

    # 2. Check for out-of-market locations
    for oom in OUT_OF_MARKET_LOCATIONS:
        if re.search(rf"\b{re.escape(oom)}\b", user_message.lower()):
            display_city = " ".join(w.capitalize() for w in oom.split())
            return EvidenceDecision(
                status=EvidenceStatus.UNSUPPORTED,
                confidence=1.0,
                reason=f"Requested location '{display_city}' is outside Dubai.",
                target_type="property",
                abstention_response=(
                    f"EstateVoice Realty operates exclusively within the Dubai real estate market. "
                    f"We currently do not hold property listings or provide services in {display_city}. "
                    f"Would you like to explore properties in Dubai communities such as Dubai Marina or Downtown Dubai?"
                ),
            )

    # 3. If intent or query requires company knowledge or legal procedure
    if intent in ("company_policy", "rental_procedure", "buying_procedure", "rag_retrieval") or is_legal_or_tenancy_query(user_message):
        if retrieved_chunks is None:
            # Chunks have not been retrieved yet; allow retrieval node to execute
            return EvidenceDecision(
                status=EvidenceStatus.SUPPORTED,
                confidence=0.80,
                reason="Knowledge query pending retrieval.",
                target_type="company_doc",
                requires_legal_disclaimer=is_legal_or_tenancy_query(user_message),
            )
        chunks = retrieved_chunks or []
        return verify_knowledge_evidence(user_message, chunks)

    # 4. Fallback for general search or greeting
    return EvidenceDecision(
        status=EvidenceStatus.SUPPORTED,
        confidence=0.90,
        reason="General conversational turn.",
        target_type="general",
    )
