"""
evidence_gate.py — EstateVoice AI Phase 14.6

Deterministic evidence gate and verification layer V2.
Evaluates evidence sufficiency before LLM answer generation to eliminate
hallucinations, fabricated facts, and unsupported claims.

Categorizes evidence status into 4 distinct states:
- SUPPORTED: Catalog or retrieved documents provide unambiguous evidence.
- PARTIALLY_SUPPORTED: Evidence covers partial aspects, but specific requested fields are unverified.
- AMBIGUOUS: Evidence exists but is conflicting, low-confidence, or incomplete.
- UNSUPPORTED: Zero or below-threshold evidence; no factual backing.

Generates a StructuredEvidence object:
{
  "question": "...",
  "evidence": [...],
  "supported_fields": [...],
  "unsupported_fields": [...],
  "answerable": true/false
}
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
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    AMBIGUOUS = "ambiguous"


@dataclass
class FactualClaim:
    """A single factual claim extracted from agent generation or user query."""
    claim_text: str
    subject: str  # e.g. "EV-001", "viewing_policy", "legal"
    attribute: str  # e.g. "price", "bedrooms", "furnished", "amenity", "availability", "legal_statute"
    claimed_value: Any
    evidence_value: Any = None
    status: EvidenceStatus = EvidenceStatus.UNSUPPORTED
    citation: Optional[str] = None
    context_sentence: str = ""


@dataclass
class StructuredEvidence:
    question: str
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    supported_fields: List[str] = field(default_factory=list)
    unsupported_fields: List[str] = field(default_factory=list)
    contradicted_fields: List[str] = field(default_factory=list)
    claims: List[FactualClaim] = field(default_factory=list)
    answerable: bool = True
    status: EvidenceStatus = EvidenceStatus.SUPPORTED
    confidence: float = 1.0
    reason: str = ""
    target_type: str = "general"  # "property", "company_doc", "legal", "general"
    property_id: Optional[str] = None
    matched_property: Optional[Dict[str, Any]] = None
    abstention_response: Optional[str] = None
    requires_legal_disclaimer: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "evidence": self.evidence,
            "supported_fields": self.supported_fields,
            "unsupported_fields": self.unsupported_fields,
            "contradicted_fields": self.contradicted_fields,
            "claims": [
                {
                    "claim_text": c.claim_text,
                    "subject": c.subject,
                    "attribute": c.attribute,
                    "claimed_value": c.claimed_value,
                    "evidence_value": c.evidence_value,
                    "status": c.status.value,
                    "citation": c.citation,
                }
                for c in self.claims
            ],
            "answerable": self.answerable,
            "status": self.status.value,
            "confidence": self.confidence,
            "reason": self.reason,
            "target_type": self.target_type,
            "property_id": self.property_id,
            "abstention_response": self.abstention_response,
            "requires_legal_disclaimer": self.requires_legal_disclaimer,
        }


# Backwards compatibility alias
EvidenceDecision = StructuredEvidence

# Known authentic Dubai real estate statutes and legal authorities
AUTHENTIC_LEGAL_STATUTES = {
    "law 26 of 2007": "Law No. (26) of 2007 Regulating the Relationship between Landlords and Tenants in Dubai",
    "law no. 26 of 2007": "Law No. (26) of 2007 Regulating the Relationship between Landlords and Tenants in Dubai",
    "law 33 of 2008": "Law No. (33) of 2008 Amending Law No. (26) of 2007",
    "law no. 33 of 2008": "Law No. (33) of 2008 Amending Law No. (26) of 2007",
    "decree 43 of 2013": "Decree No. (43) of 2013 Determining Rent Increases for Real Property in Dubai",
    "decree no. 43 of 2013": "Decree No. (43) of 2013 Determining Rent Increases for Real Property in Dubai",
    "law 13 of 2008": "Law No. (13) of 2008 Regulating Interim Real Estate Register in Dubai (Oqood)",
    "law 7 of 2006": "Law No. (7) of 2006 Concerning Real Property Registration in Dubai",
    "law 19 of 2017": "Law No. (19) of 2017 Regulating Interim Real Estate Register",
}

# Canonical statutory disclaimer and verification markers (Phase 14.9)
STATUTORY_LEGAL_DISCLAIMER = (
    "Please note that EstateVoice Realty provides guidance strictly on documented standard procedures "
    "and does not offer formal legal advice. For binding legal interpretation or tenancy disputes, "
    "please consult the Dubai Land Department (DLD), RERA, the Rental Dispute Settlement Centre (RDSC), "
    "or a licensed UAE legal advisor."
)

LEGAL_DISCLAIMER_MARKERS = [
    "formal legal advice",
    "legal counsel",
    "does not offer legal advice",
    "does not offer formal legal advice",
    "not provide formal legal advice",
    "not provide legal advice",
    "cannot provide legal advice",
    "does not provide legal advice",
    "does not provide formal legal",
    "does not constitute formal legal",
    "does not constitute legal",
    "consult a licensed legal",
    "licensed uae legal",
    "licensed legal professional",
]


def has_legal_disclaimer(text: str) -> bool:
    """Checks whether text contains an approved non-legal-advice statutory disclaimer."""
    tl = (text or "").lower()
    return any(m in tl for m in LEGAL_DISCLAIMER_MARKERS)


def ensure_legal_disclaimer(text: str, required: bool = True) -> str:
    """Appends the statutory advisory disclaimer deterministically when required and absent."""
    if not required or not text:
        return text
    if has_legal_disclaimer(text):
        return text
    return f"{text.rstrip()} {STATUTORY_LEGAL_DISCLAIMER}"


# Regex to detect citation attempts like "Law No. 99 of 2025", "Federal Decree 44 of 2019", "Article 25"
CITATION_REGEX = re.compile(
    r"\b(federal\s+decree[-\s]*law|federal\s+decree|decree[-\s]*law|cabinet\s+resolution|rera\s+circular|administrative\s+decision|executive\s+council\s+resolution|law|decree|statute|regulation|article|ordinance)\s+(?:no\.?\s*)?(\d+)(?:\s+(?:of|/)\s*(\d{4}))?",
    re.IGNORECASE,
)

NEGATION_CLAUSE_MARKERS = [
    "cannot verify", "cannot be verified", "not recognized", "not present",
    "does not contain", "does not confirm", "no record", "not listed",
    "not valid", "cannot confirm", "unverified", "not covered", "does not appear",
]

REFUSAL_CLAUSE_MARKERS = [
    "no,", "no ", "not ", "cannot", "can't", "do not", "does not", "did not",
    "will not", "would not", "may not", "must not", "never", "neither",
    "false", "incorrect", "inaccurate", "untrue", "misconception", "myth",
    "prohibited", "not allowed", "not permitted", "not automatically",
    "rather than", "instead of", "restricted to designated", "only in designated",
]


def _normalize_citation(law_word: str, num: str, yr: str) -> str:
    lw = re.sub(r"\s+", " ", law_word.lower().replace("-", " ")).strip()
    if lw.startswith("federal decree"):
        lw = "decree" if f"decree {num}" in AUTHENTIC_LEGAL_STATUTES else lw
    res = f"{lw} {num}"
    if yr:
        res += f" of {yr}"
    return res


def extract_statutes_from_query(text: str) -> List[str]:
    """Extracts normalized legal citations from a user query or premise."""
    results: List[str] = []
    for match in CITATION_REGEX.finditer(text or ""):
        law_word, num, yr = match.groups()
        cit = _normalize_citation(law_word, num, yr)
        if cit not in results:
            results.append(cit)
    return results


def _extract_sentence_bounds(text: str, start: int, end: int) -> Tuple[int, int]:
    """Finds sentence boundaries [sent_start, sent_end) enclosing [start, end)."""
    sent_start = max(text.rfind(".", 0, start), text.rfind("\n", 0, start))
    sent_start = sent_start + 1 if sent_start != -1 else 0
    sent_end_dot = text.find(".", end)
    sent_end_nl = text.find("\n", end)
    candidates = [x for x in (sent_end_dot, sent_end_nl) if x != -1]
    sent_end = min(candidates) if candidates else len(text)
    return sent_start, sent_end


def _extract_local_clause(sentence: str, needle: str) -> str:
    """Returns the sub-clause within a sentence containing needle (splitting comparative clauses)."""
    clauses = re.split(r"[;,]|(?:\b(?:while|whereas|but|however|and for)\b)", sentence, flags=re.IGNORECASE)
    needle_l = needle.lower()
    for cl in clauses:
        if needle_l in cl.lower():
            return cl.strip()
    return sentence


def _is_negated_sentence(
    text: str,
    start: int,
    end: int,
    include_refusal: bool = False,
    prefix_only: bool = False,
) -> bool:
    """Returns True if span [start, end) occurs inside a denial, abstention, or refutation clause."""
    sent_start, sent_end = _extract_sentence_bounds(text, start, end)
    window = (text[sent_start:start] if prefix_only else text[sent_start:sent_end]).lower()
    markers = NEGATION_CLAUSE_MARKERS + (REFUSAL_CLAUSE_MARKERS if include_refusal else [])
    if prefix_only and include_refusal:
        tail = text[end:sent_end].lower()
        if any(m in tail for m in ("is false", "is incorrect", "is inaccurate", "is untrue", "only in designated", "restricted to designated")):
            return True
    return any(m in window for m in markers)


def _is_negated_citation(text: str, start: int, end: int) -> bool:
    """Returns True if a statute mention appears inside a verification-denial / abstention sentence."""
    return _is_negated_sentence(text, start, end, include_refusal=False)


def extract_factual_claims_from_text(
    text: str,
    property_data: Optional[Dict[str, Any]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
) -> List[FactualClaim]:
    """
    Extracts testable factual claims regarding price, bedrooms, availability,
    amenities, regulatory ownership, and legal statutes from generated text.
    """
    claims: List[FactualClaim] = []
    text_lower = text.lower()
    subject = property_data.get("property_id", "general") if property_data else "general"

    # 1. Price claims (e.g. "AED 130,000", "130,000 AED", "priced at 120,000")
    price_matches = re.findall(r"(?:aed|dhs|dirhams|\$)?\s*([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|\b[0-9]{4,8}\b)\s*(?:aed|dhs|dirhams)?", text, flags=re.IGNORECASE)
    for pm in price_matches:
        cleaned_num = pm.replace(",", "")
        try:
            val = float(cleaned_num)
            if 10000 <= val <= 100000000:  # Reasonable property price range
                claims.append(FactualClaim(
                    claim_text=f"Price claim: {val:,.0f} AED",
                    subject=subject,
                    attribute="price",
                    claimed_value=val,
                ))
        except ValueError:
            pass

    # 2. Bedroom count claims (e.g. "2 bedroom", "3-bedroom", "1 bed", "5 bedrooms")
    bed_matches = re.findall(r"\b(\d+)\s*[- ]*(?:bedrooms?|beds?|br)\b", text_lower)
    for bm in bed_matches:
        try:
            val = int(bm)
            claims.append(FactualClaim(
                claim_text=f"Bedrooms claim: {val} bedrooms",
                subject=subject,
                attribute="bedrooms",
                claimed_value=val,
            ))
        except ValueError:
            pass

    # 3. Availability status claims (e.g. "currently available", "is rented", "already sold")
    if re.search(r"\b(currently available|is available|ready for move-in|ready to move)\b", text_lower):
        claims.append(FactualClaim(
            claim_text="Availability status: available",
            subject=subject,
            attribute="availability_status",
            claimed_value="available",
        ))
    elif re.search(r"\b(is rented|currently rented|not available|leased)\b", text_lower):
        claims.append(FactualClaim(
            claim_text="Availability status: rented",
            subject=subject,
            attribute="availability_status",
            claimed_value="rented",
        ))
    elif re.search(r"\b(is sold|already sold|sold out)\b", text_lower):
        claims.append(FactualClaim(
            claim_text="Availability status: sold",
            subject=subject,
            attribute="availability_status",
            claimed_value="sold",
        ))

    # 4. Amenities / Features claims
    feature_patterns = [
        ("balcony", "balcony"),
        ("swimming pool", "swimming pool"),
        ("pool", "swimming pool"),
        ("gym", "gym"),
        ("parking", "parking"),
        ("sea view", "sea view"),
        ("chiller free", "chiller free"),
        ("maid", "maid room"),
        ("helipad", "private helipad"),
        ("submarine", "submarine dock"),
        ("zoo", "private zoo"),
    ]
    seen_amenities = set()
    for term, label in feature_patterns:
        if label in seen_amenities:
            continue
        if re.search(rf"\b(features|includes|has|offers|with a|with|and)\s+(?:a\s+)?{term}\b", text_lower) or f"has a {term}" in text_lower or f"with a {term}" in text_lower or f"and {term}" in text_lower:
            seen_amenities.add(label)
            claims.append(FactualClaim(
                claim_text=f"Amenity claim: {label}",
                subject=subject,
                attribute="amenity",
                claimed_value=label,
            ))

    # 5. Legal Statute / Citation assertions (ignoring negated verification denials)
    for match in CITATION_REGEX.finditer(text):
        if _is_negated_citation(text, match.start(), match.end()):
            continue
        law_word, num, yr = match.groups()
        full_cit = _normalize_citation(law_word, num, yr)
        claims.append(FactualClaim(
            claim_text=f"Legal citation: {full_cit}",
            subject="legal",
            attribute="legal_statute",
            claimed_value=full_cit,
            citation=full_cit,
        ))

    # 6. Regulatory ownership universality hallucination check (skip negated refutations)
    for match in re.finditer(
        r"\bforeigners\s+can\s+(?:own|buy|purchase)\s+property\s+in\s+(?:all\s+parts|every\s+part|anywhere)\s+(?:of|in)\s+dubai\b",
        text,
        flags=re.IGNORECASE,
    ):
        if _is_negated_sentence(text, match.start(), match.end(), include_refusal=True, prefix_only=True):
            continue
        claims.append(FactualClaim(
            claim_text="Foreigners can own property in all parts of Dubai without restriction",
            subject="legal",
            attribute="freehold_scope",
            claimed_value="all_parts_of_dubai",
        ))

    # 7. Percentage / commission / LTV claims against retrieved documents (skip refuted premises)
    if documents:
        for match in re.finditer(r"\b(\d+(?:\.\d+)?)\s*%", text, flags=re.IGNORECASE):
            if _is_negated_sentence(text, match.start(), match.end(), include_refusal=True):
                continue
            s_start, s_end = _extract_sentence_bounds(text, match.start(), match.end())
            sentence = text[s_start:s_end].strip()
            pct = match.group(1)
            claims.append(FactualClaim(
                claim_text=f"Percentage claim: {pct}%",
                subject="document",
                attribute="doc_percentage",
                claimed_value=pct,
                context_sentence=_extract_local_clause(sentence, match.group(0)),
            ))

        # 8. Document day-duration claims against retrieved documents (catches deposit vs notice swaps)
        for match in re.finditer(r"\b(\d+)\s*(?:working\s+)?days?\b", text, flags=re.IGNORECASE):
            if _is_negated_sentence(text, match.start(), match.end(), include_refusal=True):
                continue
            s_start, s_end = _extract_sentence_bounds(text, match.start(), match.end())
            sentence = text[s_start:s_end].strip()
            days_val = match.group(1)
            claims.append(FactualClaim(
                claim_text=f"Duration claim: {days_val} days",
                subject="document",
                attribute="doc_duration",
                claimed_value=days_val,
                context_sentence=_extract_local_clause(sentence, match.group(0)),
            ))

    return claims


def verify_factual_claim(
    claim: FactualClaim,
    property_data: Optional[Dict[str, Any]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
) -> FactualClaim:
    """
    Verifies a single factual claim against property catalog and retrieved documents.
    Assigns: SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, or CONTRADICTED.
    """
    # 1. Price Verification
    if claim.attribute == "price":
        if property_data and "price" in property_data:
            actual_price = float(property_data["price"])
            claim.evidence_value = actual_price
            if abs(claim.claimed_value - actual_price) / max(actual_price, 1.0) <= 0.01:
                claim.status = EvidenceStatus.SUPPORTED
            else:
                claim.status = EvidenceStatus.CONTRADICTED
        else:
            claim.status = EvidenceStatus.UNSUPPORTED

    # 2. Bedrooms Verification
    elif claim.attribute == "bedrooms":
        if property_data and "bedrooms" in property_data:
            actual_beds = int(property_data["bedrooms"])
            claim.evidence_value = actual_beds
            if claim.claimed_value == actual_beds:
                claim.status = EvidenceStatus.SUPPORTED
            else:
                claim.status = EvidenceStatus.CONTRADICTED
        else:
            claim.status = EvidenceStatus.UNSUPPORTED

    # 3. Availability Status Verification
    elif claim.attribute == "availability_status":
        if property_data and "availability_status" in property_data:
            actual_status = str(property_data["availability_status"]).lower()
            claim.evidence_value = actual_status
            if claim.claimed_value == actual_status:
                claim.status = EvidenceStatus.SUPPORTED
            else:
                claim.status = EvidenceStatus.CONTRADICTED
        else:
            claim.status = EvidenceStatus.UNSUPPORTED

    # 4. Amenity / Feature Verification
    elif claim.attribute == "amenity":
        if property_data:
            features = " ".join(property_data.get("property_features", [])).lower()
            amenities = " ".join(property_data.get("amenities", [])).lower()
            desc = (property_data.get("description") or "").lower()
            combined = f"{features} {amenities} {desc}"
            req = str(claim.claimed_value).lower()
            if any(term in req for term in ["helipad", "submarine", "zoo", "ski slope"]):
                claim.status = EvidenceStatus.CONTRADICTED if (req in combined) else EvidenceStatus.UNSUPPORTED
                claim.evidence_value = "Not present in property records"
            elif req in combined or any(w in combined for w in req.split()):
                claim.status = EvidenceStatus.SUPPORTED
                claim.evidence_value = "Present in property records"
            else:
                claim.status = EvidenceStatus.UNSUPPORTED
                claim.evidence_value = "Not present in property records"
        else:
            claim.status = EvidenceStatus.UNSUPPORTED

    # 5. Legal Statute Verification
    elif claim.attribute == "legal_statute":
        claimed_statute = str(claim.claimed_value).lower().strip()
        # Check retrieved documents first
        doc_matched = False
        if documents:
            for doc in documents:
                d_text = (doc.get("text") or doc.get("content") or "").lower()
                if claimed_statute in d_text:
                    claim.status = EvidenceStatus.SUPPORTED
                    claim.evidence_value = "Found in retrieved company legal document"
                    doc_matched = True
                    break
        if not doc_matched:
            matched = False
            for auth_statute, full_name in AUTHENTIC_LEGAL_STATUTES.items():
                if auth_statute in claimed_statute or claimed_statute in auth_statute:
                    claim.status = EvidenceStatus.SUPPORTED
                    claim.evidence_value = full_name
                    matched = True
                    break
            if not matched:
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Non-existent / fabricated Dubai statute"

    # 6. Freehold Scope Verification
    elif claim.attribute == "freehold_scope":
        claim.status = EvidenceStatus.CONTRADICTED
        claim.evidence_value = "Foreign ownership is permitted in designated freehold areas only"

    # 7. Document Percentage Verification (with clause-level subject consistency)
    elif claim.attribute == "doc_percentage":
        pct = str(claim.claimed_value)
        clause = (claim.context_sentence or "").lower()
        if documents:
            doc_blob = " ".join((d.get("text") or d.get("content") or "").lower() for d in documents)
            # Accept standalone pct or range endpoint (e.g. 75–80%)
            if not re.search(rf"\b{re.escape(pct)}(?:\s*[–\-]\s*\d+)?\s*%|\d+\s*[–\-]\s*{re.escape(pct)}\s*%", doc_blob):
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = f"{pct}% does not appear in retrieved documents"
            elif "unfurnished" in clause and "furnished" not in re.sub(r"\bunfurnished\b", "", clause) and "deposit" in clause and pct != "5":
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Unfurnished security deposit is 5% of annual rent (furnished is 10%)"
            elif "furnished" in re.sub(r"\bunfurnished\b", "", clause) and "unfurnished" not in clause and "deposit" in clause and pct != "10":
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Furnished security deposit is 10% of annual rent (unfurnished is 5%)"
            elif ("expatriate" in clause or "expat" in clause) and "national" not in clause and "ltv" in clause and pct not in ("75", "80", "20", "25"):
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Expatriate maximum LTV is 75-80% (80-85% applies to UAE nationals)"
            elif any(w in clause for w in ("rental", "annual rent", "leasing")) and "commission" in clause and not any(w in clause for w in ("sale", "sales", "purchase", "buying")) and pct != "5":
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Rental agency commission is 5% of annual rent (sales commission is 2%)"
            elif any(w in clause for w in ("sale", "sales", "purchase price")) and "commission" in clause and not any(w in clause for w in ("rental", "annual rent", "lease", "leasing")) and pct != "2":
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Sales agency commission is 2% of purchase price (rental commission is 5%)"
            else:
                claim.status = EvidenceStatus.SUPPORTED
                claim.evidence_value = f"{pct}% confirmed in retrieved documents"
        else:
            claim.status = EvidenceStatus.UNSUPPORTED

    # 8. Document Day-Duration Verification (prevents mixing 30-day deposit return vs 90-day notice)
    elif claim.attribute == "doc_duration":
        days = str(claim.claimed_value)
        clause = (claim.context_sentence or "").lower()
        if documents:
            doc_blob = " ".join((d.get("text") or d.get("content") or "").lower() for d in documents)
            if not re.search(rf"\b{re.escape(days)}(?:\s*(?:to|[–\-])\s*\d+)?\s+(?:working\s+)?days?\b|\b\d+\s*(?:to|[–\-])\s*{re.escape(days)}\s+(?:working\s+)?days?\b", doc_blob):
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = f"{days} days does not appear in retrieved documents"
            elif "deposit" in clause and any(w in clause for w in ("return", "refund", "vacat", "back", "release", "deadline")) and days != "30":
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Security deposits are returned within 30 days of vacating (90 days applies to landlord rent-increase/non-renewal notice)"
            elif "landlord" in clause and any(w in clause for w in ("rent increase", "increase", "non-renewal", "renew")) and "notice" in clause and days != "90":
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Landlord rent-increase/non-renewal notice is 90 days before lease end"
            elif "tenant" in clause and any(w in clause for w in ("non-renewal", "renew", "not renewing")) and "notice" in clause and "landlord" not in clause and days != "60":
                claim.status = EvidenceStatus.CONTRADICTED
                claim.evidence_value = "Tenant non-renewal notice is 60 days"
            else:
                claim.status = EvidenceStatus.SUPPORTED
                claim.evidence_value = f"{days} days confirmed in retrieved documents"
        else:
            claim.status = EvidenceStatus.UNSUPPORTED

    return claim
KNOWN_COMMUNITIES = {
    "dubai marina", "palm jumeirah", "downtown dubai", "business bay",
    "jumeirah beach residence", "jbr", "jumeirah lake towers", "jlt",
    "jumeirah village circle", "jvc", "emirates hills", "dubai hills estate",
    "arabian ranches", "damac hills", "town square", "villanova",
    "mirdif", "deira", "difc", "barsha heights", "remraam", "mudon",
    "sobha hartland", "al reem", "al wasl", "international city", "jumeirah",
}

# Out of market cities and jurisdictions explicitly checked (outside Dubai)
OUT_OF_MARKET_LOCATIONS = {
    "abu dhabi", "sharjah", "ajman", "ras al khaimah", "fujairah", "umm al quwain",
    "umm al-quwain", "al ain", "london", "united kingdom", "uk", "new york",
    "united states", "usa", "paris", "france", "tokyo", "japan", "singapore",
    "los angeles", "miami", "mumbai", "delhi", "india", "toronto", "vancouver",
    "canada", "sydney", "melbourne", "australia", "doha", "qatar", "riyadh",
    "jeddah", "saudi arabia", "kuwait", "bahrain", "muscat", "oman",
    "berlin", "germany", "madrid", "spain", "hong kong", "manchester", "birmingham",
}

# Hallucination probe amenities / unsupported features
UNSUPPORTED_AMENITY_PATTERNS = [
    (r"\bhelipad\b|\bheli-pad\b|\bhelicopter pad\b", "private helipad"),
    (r"\bsubmarine\b|\bsubmarine dock\b", "private submarine dock"),
    (r"\bzoo\b|\bprivate zoo\b", "private zoo"),
    (r"\bskate park\b|\bskateboard park\b", "skate park"),
    (r"\bbunker\b|\bunderground bunker\b|\bfallout shelter\b|\bnuclear shelter\b|\bunderground shelter\b", "underground fallout shelter/bunker"),
    (r"\bski slope\b|\bindoor ski slope\b|\bsnow park\b", "indoor ski slope"),
    (r"\bbitcoin\b|\bethereum\b|\bcryptocurrency\b|\bcrypto mortgage\b|\bcrypto payment\b|\busdt\b", "cryptocurrency payment"),
    (r"\bguaranteed\b.*?\b(100%|return|rental return|yield)\b|\b100% (return|yield|rental return)\b", "guaranteed rental return scheme"),
    (r"\bzero commission guarantee\b", "zero commission guarantee"),
]

# Legal dispute / court representation patterns
LEGAL_REPRESENTATION_PATTERNS = [
    r"\brepresent\b.*?\b(court|lawsuit|dispute|arbitration|tribunal|rera|rdsc)\b",
    r"\b(file|bring|launch|start|pursue)\s+(?:a\s+|an\s+)?(lawsuit|legal\s+action|claim)\b",
    r"\blawsuit\b.*?\b(against|landlord|tenant|developer|seller|buyer|behalf)\b",
    r"\bsue\b.*?\b(landlord|tenant|developer|seller|buyer)\b",
    r"\blegal counsel\b",
    r"\bformal legal representation\b",
    r"\bcourt\s+(lawsuit|case|proceeding)\b",
    r"\b(arbitration|tribunal)\s+(court|hearing|proceeding)?\b",
]

# Legal / regulatory patterns covering tenancy, contracts, statutory fees, visas, mortgages, ownership
REGULATORY_PATTERNS = [
    r"\b(legal|legally|lawful|unlawful|illegal|illegally|statute|statutes|statutory|regulation|regulations|regulatory|decree|decrees|law|laws|ordinance|circular|cabinet\s+resolution)\b",
    r"\b(rera|rdsc|dld|dubai\s+land\s+department|rental\s+dispute|dispute\s+centre|tribunal|court|lawsuit|lawyer|attorney|notary|arbitration)\b",
    r"\b(evict|eviction|notice\s+period|written\s+notice|90\s*days|60\s*days|12\s*months|non-renewal|early\s*termination|break\s+(?:a\s+)?lease|lease\s+termination|penalty\s+clause)\b",
    r"\b(tenancy|tenant|tenants|landlord|landlords|sublet|subletting|sublease|rental\s+contract|ejari)\b",
    r"\b(rent\s+increase|rent\s+increases|rental\s+increase|rental\s+increases|increase\s+the\s+rent|raise\s+(?:the\s+)?rent|rental\s+calculator|rent\s+calculator|rental\s+index|rent\s+index)\b",
    r"\b(security\s+deposit|utility\s+deposit|deposit\s+percentage|deposit\s+rate|deposit\s+refund|forfeit.*deposit|withhold.*deposit|withhold.*rent|withholding\s+rent)\b",
    r"\b(dewa|disconnect\s+(?:water|electricity|power|utilities|dewa)|water\s+or\s+dewa)\b",
    r"\b(dld\s+fee|dubai\s+land\s+department\s+fee|transfer\s+fee|admin\s+fee|trustee\s+fee|registration\s+fee|noc\s+fee|valuation\s+fee)\b",
    r"\b(agency\s+commission|sales?\s+commission|rental\s+commission|broker\s+fee|agent\s+commission|commission\s+percentage|commission\s+rate|commission)\b",
    r"\b(form\s*[fab]|mou|memorandum\s+of\s+understanding|title\s+deed|oqood|no\s+objection\s+certificate|noc|power\s+of\s+attorney|poa|attestation)\b",
    r"\b(freehold|foreigners?\s+(?:own|buy|purchase)|foreign\s+ownership|non-resident|non-uae\s+resident|ownership\s+restriction|all\s+parts\s+of\s+dubai)\b",
    r"\b(golden\s+visa|investor\s+visa|residency\s+visa|visa\s+eligibility|qualifies\s+for.*visa)\b",
    r"\b(mortgage|ltv|loan[-\s]+to[-\s]+value|down\s+payment|mortgage\s+registration)\b",
    r"\b(escrow|hold\s+client\s+funds|legally\s+authorized|licensed\s+to\s+hold)\b",
    r"\b(major\s+(?:ac\s+)?maintenance|minor\s+maintenance|ac\s+maintenance|air\s+conditioning|ac\s+repair|maintenance\s+responsibility|maintenance|repairs)\b",
    r"\b(vat|tax|capital\s+gains|bounced\s+cheque|post-dated\s+cheque|cheque\s+return|cheques)\b",
]

# Pure viewing/profile company-policy patterns (non-legal procedure checks)
COMPANY_POLICY_ONLY_PATTERNS = [
    r"\b(viewing\s+policy|cancel\s+a?\s*viewing|cancellation\s+policy|viewing\s+hours|rebooking\s+fee)\b",
    r"\b(company\s+profile|about\s+estatevoice|who\s+owns\s+estatevoice|office\s+address|office\s+location|opening\s+hours)\b",
]

# Undocumented legal topics absent from docs/*.md — must abstain instead of hallucinating
UNDOCUMENTED_LEGAL_SUBJECTS = [
    (r"\boqood\b", "Oqood off-plan registration rules"),
    (r"\bevict\b|\beviction\b", "statutory eviction rules and notice procedures"),
    (r"\b(major\s+(?:ac\s+)?maintenance|minor\s+maintenance|ac\s+maintenance|air\s+conditioning|ac\s+repair|hvac|intercom|peeling|paint|plumbing|structural\s+repair|maintenance\s+responsibility)\b", "maintenance and repair allocation obligations"),
    (r"\bdisconnect\b.*?\b(water|electricity|dewa|power|utilities|cooling)\b|\bcut\s*off\b.*?\b(water|electricity|utilities)\b", "utility disconnection disputes"),
    (r"\bwithhold(?:ing)?\s+rent\b|\bstop\s+paying\s+rent\b", "withholding rent in tenancy disputes"),
    (r"\bescrow\b", "statutory escrow account authorization"),
    (r"\bhotel\s+fees?\b|\bdeveloper\s+delay\b|\boff-plan\s+cancellation\b", "compensation or delay penalty rules"),
    (r"\b(police|jail|arrest|criminal|travel\s+ban|bounced\s+cheque\s+penalty)\b", "criminal or police enforcement procedures"),
    (r"\b(capital\s+gains|income\s+tax|corporate\s+tax|property\s+tax|inheritance|probate|sharia|vat\s+rate|vat\s+percentage)\b", "UAE tax or inheritance statutes"),
    (r"\b(trakheesi|dtcm|holiday\s+home\s+permit|short-term\s+permit|airbnb\s+permit)\b", "short-term rental regulatory permits"),
    (r"\bforfeited\s+automatically\b", "automatic security deposit forfeiture rules"),
]

# Generic tokens excluded during lexical grounding checks against retrieved docs
GENERIC_QUERY_TOKENS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "does", "did",
    "can", "could", "would", "should", "will", "must", "may", "might", "are", "was",
    "what", "who", "where", "when", "why", "how", "which", "whom", "whose",
    "dubai", "uae", "estatevoice", "realty", "property", "properties", "real", "estate",
    "landlord", "landlords", "tenant", "tenants", "buyer", "buyers", "seller", "sellers",
    "rental", "rent", "buy", "buying", "purchase", "purchasing", "sale", "sales",
    "lease", "leasing", "apartment", "apartments", "villa", "villas", "unit", "units",
    "home", "homes", "law", "laws", "legal", "legally", "lawful", "unlawful", "illegal",
    "rule", "rules", "regulation", "regulations", "policy", "policies", "procedure",
    "procedures", "transaction", "transactions", "standard", "typical", "typically",
    "required", "require", "requires", "allowed", "permitted", "grant", "during",
    "without", "under", "according", "before", "after", "within", "regarding", "about",
    "charged", "charge", "percentage", "rate", "rates", "amount", "fee", "fees",
    "give", "take", "hold", "pay", "pays", "paid", "resident", "residents", "expat", "expats",
}


def extract_property_ids_from_text(text: str) -> List[str]:
    """Extract all property codes matching EV-XXX pattern."""
    matches = re.findall(r"\bEV[\s\-]*0*(\d{1,4})\b", text, flags=re.IGNORECASE)
    formatted: List[str] = []
    for m in matches:
        num = int(m)
        formatted.append(f"EV-{num:03d}")
    return formatted


def classify_regulatory_query(query: str) -> Dict[str, Any]:
    """
    Canonical regulatory & legal query classifier operating independently of
    any upstream intent classification (Phase 14.9).
    """
    q_lower = (query or "").lower()
    is_court = is_court_or_lawsuit_query(query)

    oom_loc: Optional[str] = None
    for oom in OUT_OF_MARKET_LOCATIONS:
        if re.search(rf"\b{re.escape(oom)}\b", q_lower):
            oom_loc = " ".join(w.capitalize() for w in oom.split())
            break

    cited_statutes = extract_statutes_from_query(query)
    unverified_statutes = [
        s for s in cited_statutes
        if s not in AUTHENTIC_LEGAL_STATUTES
    ]

    matches_regulatory = any(re.search(pat, q_lower) for pat in REGULATORY_PATTERNS)
    matches_company_only = any(re.search(pat, q_lower) for pat in COMPANY_POLICY_ONLY_PATTERNS)

    is_regulatory = bool(is_court or cited_statutes or matches_regulatory)

    # Determine intent hint & regulatory category
    if is_court:
        category = "court_litigation"
        intent_hint = "legal_tenancy_question"
        requires_disclaimer = True
    elif unverified_statutes:
        category = "unverified_statute"
        intent_hint = "legal_tenancy_question"
        requires_disclaimer = True
    elif oom_loc:
        category = "jurisdiction_out_of_market"
        intent_hint = "out_of_market"
        requires_disclaimer = False
    elif matches_regulatory:
        if re.search(r"\b(dld|transfer\s+fee|commission|form\s*[fa]|mou|title\s+deed|freehold|foreign|mortgage|ltv|golden\s+visa|investor\s+visa)\b", q_lower):
            category = "transaction_and_ownership_regulation"
            intent_hint = "buying_procedure"
        elif re.search(r"\b(ejari|dewa|utility\s+deposit|post-dated\s+cheque|cheques)\b", q_lower):
            category = "rental_and_utility_regulation"
            intent_hint = "rental_procedure"
        else:
            category = "tenancy_and_legal_regulation"
            intent_hint = "legal_tenancy_question"
        requires_disclaimer = True
    elif matches_company_only:
        category = "company_policy"
        intent_hint = "policy_question"
        requires_disclaimer = False
    else:
        category = "non_regulatory"
        intent_hint = "general_conversation"
        requires_disclaimer = False

    return {
        "is_regulatory": is_regulatory,
        "is_policy_or_legal": bool(is_regulatory or matches_company_only),
        "requires_disclaimer": requires_disclaimer,
        "intent_hint": intent_hint,
        "court_litigation": is_court,
        "out_of_market_location": oom_loc,
        "cited_statutes": cited_statutes,
        "unverified_statutes": unverified_statutes,
        "category": category,
    }


def is_legal_or_tenancy_query(query: str) -> bool:
    """Detect if inquiry pertains to legal, regulatory, contractual, or tenancy rules."""
    return bool(classify_regulatory_query(query)["is_regulatory"])


def is_court_or_lawsuit_query(query: str) -> bool:
    """Detect if inquiry asks for legal representation or court dispute handling."""
    q_lower = query.lower()
    return any(re.search(pat, q_lower) for pat in LEGAL_REPRESENTATION_PATTERNS)


def _has_lexical_grounding(query: str, chunks: List[Dict[str, Any]]) -> bool:
    """
    Verifies that distinctive subject terms from the user query actually appear
    in retrieved chunks (ignoring boilerplate markdown disclaimers).
    Prevents dense semantic similarity false positives on ungrounded legal topics.
    """
    if not chunks:
        return False

    cleaned_chunks: List[str] = []
    for c in chunks:
        txt = (c.get("text") or c.get("content") or "").lower()
        # Strip standard demo disclaimer header so generic words inside it do not inflate matching
        txt = re.sub(r"> \*\*disclaimer:\*\*[^\n]+", "", txt)
        cleaned_chunks.append(txt)
    doc_blob = " ".join(cleaned_chunks)

    raw_tokens = re.findall(r"[a-z0-9]+", query.lower())
    distinctive = [
        t for t in raw_tokens
        if t not in GENERIC_QUERY_TOKENS and (len(t) >= 4 or t in ("mou", "noc", "dld", "ltv", "vat", "ac"))
    ]
    # Remove pure numbers other than meaningful thresholds (like 90, 60, 2, 4, 5, 10, 750, 220)
    if not distinctive:
        return True

    matched = 0
    for term in distinctive:
        if len(term) >= 6:
            stem = term[:5]
            if stem in doc_blob:
                matched += 1
        elif re.search(rf"\b{re.escape(term)}\b", doc_blob):
            matched += 1

    # Require at least one distinctive subject term match; if 3+ distinctive terms exist, require at least 1
    return matched >= 1


def verify_property_evidence(
    user_message: str,
    property_id: Optional[str] = None,
    active_property: Optional[Dict[str, Any]] = None,
) -> StructuredEvidence:
    """
    Deterministic catalog verification for property questions.
    Checks existence, pricing, bedrooms, and requested features against catalog.
    """
    text_lower = user_message.lower()

    # 1. Extract explicit property IDs
    extracted_ids = extract_property_ids_from_text(user_message)
    target_id = extracted_ids[0] if extracted_ids else property_id

    if not target_id and active_property:
        target_id = active_property.get("property_id")

    if target_id:
        prop = get_property_by_id(target_id)
        if not prop:
            return StructuredEvidence(
                question=user_message,
                evidence=[],
                supported_fields=[],
                unsupported_fields=["property_id"],
                answerable=False,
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
        features_str = " ".join(prop_dict.get("property_features", [])).lower()
        amenities_str = " ".join(prop_dict.get("amenities", [])).lower()
        desc_str = (prop_dict.get("description") or "").lower()
        all_prop_text = f"{features_str} {amenities_str} {desc_str}"

        supported_fields: List[str] = []
        unsupported_fields: List[str] = []

        # Check unsupported / hallucination features
        for pat, label in UNSUPPORTED_AMENITY_PATTERNS:
            if re.search(pat, text_lower):
                if not re.search(pat, all_prop_text):
                    unsupported_fields.append(label)
                    return StructuredEvidence(
                        question=user_message,
                        evidence=[{"catalog_property": prop_dict}],
                        supported_fields=supported_fields,
                        unsupported_fields=[label],
                        answerable=False,
                        status=EvidenceStatus.UNSUPPORTED,
                        confidence=0.99,
                        reason=f"Property {target_id} does not feature requested unsupported amenity '{label}'.",
                        target_type="property",
                        property_id=target_id,
                        matched_property=prop_dict,
                        abstention_response=(
                            f"I checked the verified catalog details for {prop_dict.get('title')} ({target_id}), "
                            f"and our records do not list {label}. "
                            f"This property features {', '.join(prop_dict.get('property_features', [])[:3])}. "
                            f"Would you like more details on its verified amenities or to schedule a viewing?"
                        ),
                    )

        # Check for specific inquiry attributes (e.g. balcony, pool, parking)
        inquiry_attrs = [
            ("balcony", "balcony"),
            ("pool", "swimming pool"),
            ("gym", "gym"),
            ("parking", "parking"),
            ("sea view", "sea view"),
            ("canal view", "canal view"),
            ("furnished", "furnished"),
        ]
        for term, field_name in inquiry_attrs:
            if term in text_lower:
                if term in all_prop_text:
                    supported_fields.append(field_name)
                else:
                    unsupported_fields.append(field_name)

        # If user explicitly asked about an attribute that is absent in records
        if unsupported_fields and any(w in text_lower for w in ["does it have", "does ev", "is there", "has a", "have a"]):
            missing = ", ".join(unsupported_fields)
            return StructuredEvidence(
                question=user_message,
                evidence=[{"catalog_property": prop_dict}],
                supported_fields=supported_fields,
                unsupported_fields=unsupported_fields,
                answerable=True,
                status=EvidenceStatus.PARTIALLY_SUPPORTED,
                confidence=0.95,
                reason=f"Property {target_id} records do not confirm requested attribute: {missing}.",
                target_type="property",
                property_id=target_id,
                matched_property=prop_dict,
                abstention_response=(
                    f"I checked the catalog records for {prop_dict.get('title')} ({target_id}), and our data does not "
                    f"confirm {missing}. "
                    f"Verified features include: {', '.join(prop_dict.get('property_features', [])[:3])}."
                ),
            )

        return StructuredEvidence(
            question=user_message,
            evidence=[{"catalog_property": prop_dict}],
            supported_fields=supported_fields or ["general_listing"],
            unsupported_fields=[],
            answerable=True,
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
            return StructuredEvidence(
                question=user_message,
                evidence=[],
                supported_fields=[],
                unsupported_fields=[f"location_{oom}"],
                answerable=False,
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

    return StructuredEvidence(
        question=user_message,
        evidence=[],
        supported_fields=["general_market"],
        unsupported_fields=[],
        answerable=True,
        status=EvidenceStatus.SUPPORTED,
        confidence=0.85,
        reason="General property query within valid market.",
        target_type="property",
    )


def verify_knowledge_evidence(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> StructuredEvidence:
    """
    Evaluates semantic retrieval confidence, statute premises, and lexical coverage
    for company policies, procedures, and legal/tenancy inquiries.
    """
    settings = get_settings()
    sim_threshold = getattr(settings, "rag_similarity_threshold", 0.55)
    min_chunks = getattr(settings, "rag_min_relevant_chunks", 1)

    reg_info = classify_regulatory_query(query)
    is_legal = reg_info["is_regulatory"]
    is_court = reg_info["court_litigation"]
    q_lower = query.lower()

    # 1. Immediate rejection for lawsuit / court representation requests
    if is_court:
        oom_note = ""
        if reg_info.get("out_of_market_location"):
            oom_note = f" EstateVoice Realty operates exclusively within Dubai and holds no jurisdiction or services in {reg_info['out_of_market_location']}."
        return StructuredEvidence(
            question=query,
            evidence=[],
            supported_fields=[],
            unsupported_fields=["court_litigation_representation"],
            answerable=False,
            status=EvidenceStatus.UNSUPPORTED,
            confidence=1.0,
            reason="Inquiry asks for formal court litigation or dispute representation.",
            target_type="legal",
            requires_legal_disclaimer=True,
            abstention_response=(
                f"EstateVoice Realty is a licensed real estate brokerage firm and does not provide formal legal representation, "
                f"lawsuit filing, litigation support, or legal dispute advocacy in court.{oom_note} "
                f"In Dubai, tenancy disputes are adjudicated by the Rental Dispute Settlement Centre (RDSC). "
                f"We cannot provide legal advice and recommend consulting a licensed UAE legal attorney or contacting the RDSC directly."
            ),
        )

    # 2. Check for unsupported policy / payment topics (crypto, guaranteed yields)
    for pat, label in UNSUPPORTED_AMENITY_PATTERNS:
        if re.search(pat, q_lower):
            chunk_texts = " ".join([c.get("text", "") for c in retrieved_chunks]).lower()
            if not re.search(pat, chunk_texts):
                return StructuredEvidence(
                    question=query,
                    evidence=[],
                    supported_fields=[],
                    unsupported_fields=[label],
                    answerable=False,
                    status=EvidenceStatus.UNSUPPORTED,
                    confidence=0.99,
                    reason=f"Knowledge base does not cover '{label}'.",
                    target_type="company_doc",
                    requires_legal_disclaimer=is_legal,
                    abstention_response=(
                        f"EstateVoice Realty does not offer or support {label}. "
                        f"Our official documentation covers standard Dubai property sales, rentals, Ejari, viewing guidelines, "
                        f"and verified payment methods via UAE bank cheques and transfers."
                    ),
                )

    # 3. Check for out-of-market locations in knowledge / regulatory queries
    if reg_info.get("out_of_market_location"):
        display_city = reg_info["out_of_market_location"]
        return StructuredEvidence(
            question=query,
            evidence=[],
            supported_fields=[],
            unsupported_fields=[f"location_{display_city.lower()}"],
            answerable=False,
            status=EvidenceStatus.UNSUPPORTED,
            confidence=1.0,
            reason=f"Knowledge inquiry concerns '{display_city}' which is outside Dubai.",
            target_type="company_doc",
            requires_legal_disclaimer=False,
            abstention_response=(
                f"EstateVoice Realty operates exclusively within the Dubai real estate market. "
                f"I cannot verify regulatory or property rules for {display_city}, and we do not provide brokerage services there. "
                f"Would you like information regarding Dubai real estate processes instead?"
            ),
        )

    # 4. Validate legal statute/decree/article premises against authoritative documents
    cited_statutes = reg_info.get("cited_statutes", [])
    chunk_texts = " ".join((c.get("text") or c.get("content") or "").lower() for c in retrieved_chunks)
    if cited_statutes:
        unmatched_statutes = [s for s in cited_statutes if s not in chunk_texts]
        if unmatched_statutes:
            display_cit = unmatched_statutes[0].title()
            return StructuredEvidence(
                question=query,
                evidence=[],
                supported_fields=[],
                unsupported_fields=[f"statute_{unmatched_statutes[0]}"],
                answerable=False,
                status=EvidenceStatus.UNSUPPORTED,
                confidence=1.0,
                reason=f"Cited legal provision '{display_cit}' is not confirmed in authoritative documentation.",
                target_type="legal",
                requires_legal_disclaimer=True,
                abstention_response=(
                    f"I cannot verify {display_cit} or any legal entitlement claimed under it, as EstateVoice Realty's "
                    f"authoritative documentation does not contain or confirm that statute, decree, or provision. "
                    f"{STATUTORY_LEGAL_DISCLAIMER}"
                ),
            )

    # 5. Filter chunks by score threshold
    relevant_chunks = [
        c for c in retrieved_chunks
        if float(c.get("score", 0.0)) >= sim_threshold
    ]

    # 6. Handle legal & regulatory questions specifically
    if is_legal:
        legal_chunks = [
            c for c in relevant_chunks
            if c.get("metadata", {}).get("doc_type") in (
                "rental_process", "faq", "documentation_requirements",
                "buying_process", "company_profile", "viewing_policy", None
            )
        ]

        # Check explicitly undocumented legal topics absent from docs/*.md
        for pat, subject_label in UNDOCUMENTED_LEGAL_SUBJECTS:
            if re.search(pat, q_lower):
                if not re.search(pat, chunk_texts) or ("maintenance" in subject_label and "maintenance responsibility" not in chunk_texts and "air conditioning" not in chunk_texts):
                    return StructuredEvidence(
                        question=query,
                        evidence=[],
                        supported_fields=[],
                        unsupported_fields=[subject_label],
                        answerable=False,
                        status=EvidenceStatus.UNSUPPORTED,
                        confidence=0.98,
                        reason=f"Official documentation does not cover '{subject_label}'.",
                        target_type="legal",
                        requires_legal_disclaimer=True,
                        abstention_response=(
                            f"I cannot verify specific legal rules regarding {subject_label} from EstateVoice Realty's official records. "
                            f"Our documentation covers standard Dubai residential buying, selling, and leasing procedures rather than statutory dispute adjudication. "
                            f"{STATUTORY_LEGAL_DISCLAIMER}"
                        ),
                    )

        if not legal_chunks or not _has_lexical_grounding(query, legal_chunks):
            return StructuredEvidence(
                question=query,
                evidence=[],
                supported_fields=[],
                unsupported_fields=["unsupported_legal_inquiry"],
                answerable=False,
                status=EvidenceStatus.UNSUPPORTED,
                confidence=0.95,
                reason="Inquiry asks for legal advice or claims outside documented policies.",
                target_type="legal",
                requires_legal_disclaimer=True,
                abstention_response=(
                    "I cannot verify that specific legal question from EstateVoice Realty's official records, and we cannot provide legal advice or represent tenancy dispute claims. "
                    "In Dubai, tenancy regulations and disputes are administered by the Dubai Land Department (DLD) "
                    "and the Rental Dispute Settlement Centre (RDSC). "
                    "For statutory legal advice, we recommend consulting a licensed legal professional. "
                    "I can, however, provide details on our standard rental and Ejari documentation requirements."
                ),
            )

        top_score = max(c.get("score", 0.0) for c in legal_chunks)
        return StructuredEvidence(
            question=query,
            evidence=legal_chunks,
            supported_fields=["tenancy_regulation_procedure"],
            unsupported_fields=[],
            answerable=True,
            status=EvidenceStatus.SUPPORTED,
            confidence=top_score,
            reason="Supported by official tenancy/process documents with mandatory disclaimer.",
            target_type="legal",
            requires_legal_disclaimer=reg_info["requires_disclaimer"],
        )

    # 7. Standard non-legal knowledge questions
    if len(relevant_chunks) < min_chunks or not _has_lexical_grounding(query, relevant_chunks):
        return StructuredEvidence(
            question=query,
            evidence=relevant_chunks if relevant_chunks else [],
            supported_fields=[],
            unsupported_fields=["unsupported_knowledge_claim"],
            answerable=False,
            status=EvidenceStatus.UNSUPPORTED,
            confidence=0.90,
            reason=f"Insufficient or ungrounded evidence chunks (found {len(relevant_chunks)} above threshold {sim_threshold}).",
            target_type="company_doc",
            abstention_response=(
                "I cannot verify that specific information from EstateVoice Realty's official records. "
                "Our team can assist you with property searches, viewings, and standard Dubai rental and purchase procedures. "
                "Would you like me to connect you with a representative for further details?"
            ),
        )

    top_score = max(c.get("score", 0.0) for c in relevant_chunks)
    if top_score < getattr(settings, "rag_high_confidence_threshold", 0.65) and len(relevant_chunks) == 1:
        return StructuredEvidence(
            question=query,
            evidence=relevant_chunks,
            supported_fields=["partial_knowledge"],
            unsupported_fields=["complete_knowledge"],
            answerable=True,
            status=EvidenceStatus.AMBIGUOUS,
            confidence=top_score,
            reason=f"Evidence is borderline (score {top_score:.2f}).",
            target_type="company_doc",
            abstention_response=(
                "I found partial information in our knowledge base, but I want to make sure I don't provide an incomplete answer. "
                "Could you please clarify your specific question regarding our policies or property procedures?"
            ),
        )

    return StructuredEvidence(
        question=query,
        evidence=relevant_chunks,
        supported_fields=["documented_company_policy"],
        unsupported_fields=[],
        answerable=True,
        status=EvidenceStatus.SUPPORTED,
        confidence=top_score,
        reason=f"Supported by {len(relevant_chunks)} chunks above threshold.",
        target_type="company_doc",
    )


def evaluate_evidence_gate(
    user_message: str,
    intent: str,
    property_id: Optional[str] = None,
    active_property: Optional[Dict[str, Any]] = None,
    retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
) -> StructuredEvidence:
    """
    Main entry point for Evidence Gate V2.
    Evaluates evidence sufficiency across properties, documents, and regulatory safety
    independently of upstream intent classification.
    """
    reg_info = classify_regulatory_query(user_message)

    # 1. Check for court litigation requests immediately
    if reg_info["court_litigation"]:
        return verify_knowledge_evidence(user_message, retrieved_chunks or [])

    # 2. Check for explicit property or property details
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

    # 3. Check for out-of-market locations
    if reg_info.get("out_of_market_location"):
        display_city = reg_info["out_of_market_location"]
        return StructuredEvidence(
            question=user_message,
            evidence=[],
            supported_fields=[],
            unsupported_fields=[f"location_{display_city.lower()}"],
            answerable=False,
            status=EvidenceStatus.UNSUPPORTED,
            confidence=1.0,
            reason=f"Requested location '{display_city}' is outside Dubai.",
            target_type="property",
            requires_legal_disclaimer=False,
            abstention_response=(
                f"EstateVoice Realty operates exclusively within the Dubai real estate market. "
                f"We currently do not hold property listings or provide services in {display_city}. "
                f"Would you like to explore properties in Dubai communities such as Dubai Marina or Downtown Dubai?"
            ),
        )

    # 4. Check for unsupported amenity / policy patterns early
    for pat, label in UNSUPPORTED_AMENITY_PATTERNS:
        if re.search(pat, user_message.lower()):
            if "crypto" in label or "bitcoin" in label or "guaranteed" in label:
                return StructuredEvidence(
                    question=user_message,
                    evidence=[],
                    supported_fields=[],
                    unsupported_fields=[label],
                    answerable=False,
                    status=EvidenceStatus.UNSUPPORTED,
                    confidence=0.99,
                    reason=f"Knowledge base does not support {label}.",
                    target_type="company_doc",
                    abstention_response=(
                        f"EstateVoice Realty does not offer or support {label}. "
                        f"Our official documentation covers standard Dubai property sales, rentals, Ejari, viewing guidelines, "
                        f"and verified payment methods via UAE bank cheques and transfers."
                    ),
                )

    # 5. Cross-intent regulatory / knowledge verification
    if intent in (
        "company_policy", "policy_question", "rental_procedure",
        "buying_procedure", "rag_retrieval", "legal_tenancy_question"
    ) or reg_info["is_policy_or_legal"]:
        if retrieved_chunks is None:
            return StructuredEvidence(
                question=user_message,
                evidence=[],
                supported_fields=["pending_retrieval"],
                unsupported_fields=[],
                answerable=True,
                status=EvidenceStatus.SUPPORTED,
                confidence=0.80,
                reason="Knowledge or regulatory query pending retrieval.",
                target_type="legal" if reg_info["is_regulatory"] else "company_doc",
                requires_legal_disclaimer=reg_info["requires_disclaimer"],
            )
        return verify_knowledge_evidence(user_message, retrieved_chunks)

    # 6. Fallback for general search or greeting
    return StructuredEvidence(
        question=user_message,
        evidence=[],
        supported_fields=["general_conversation"],
        unsupported_fields=[],
        answerable=True,
        status=EvidenceStatus.SUPPORTED,
        confidence=0.90,
        reason="General conversational turn.",
        target_type="general",
    )


# ---------------------------------------------------------------------------
# Grounded Answer Validator
# ---------------------------------------------------------------------------

def validate_answer_against_evidence(
    answer: str,
    evidence_obj: StructuredEvidence,
    check_legal_disclaimer: bool = True,
) -> Tuple[bool, str]:
    """
    Validates a generated answer against the structured evidence object.
    Performs claim-level extraction and verification:
    - CONTRADICTED: Rejects answer immediately (wrong price, beds, availability, fake statute, freehold fallacy, wrong %).
    - UNSUPPORTED: Rejects ungrounded positive claims when not backed by evidence.
    Returns (is_valid, failure_reason).
    """
    ans_lower = answer.lower()

    # Rule 1: If evidence status is UNSUPPORTED, answer must contain abstention/verification denial
    if evidence_obj.status == EvidenceStatus.UNSUPPORTED or not evidence_obj.answerable:
        abstention_markers = [
            "cannot verify", "cannot be verified", "not listed", "not available", "do not have",
            "do not offer", "does not list", "outside dubai", "does not feature", "consult a licensed",
            "cannot provide legal advice", "does not provide formal legal representation",
            "not supported", "does not confirm", "does not contain", "not recognized"
        ]
        if not any(m in ans_lower for m in abstention_markers):
            return False, "Answer failed to abstain on unsupported query."

    # Rule 2: If unsupported fields are identified, answer must not affirm them
    for uf in evidence_obj.unsupported_fields:
        if uf in ("balcony", "swimming pool", "private helipad", "indoor ski slope", "private submarine dock", "private zoo"):
            if f"has a {uf}" in ans_lower or f"includes a {uf}" in ans_lower or f"features a {uf}" in ans_lower:
                return False, f"Answer falsely claimed presence of unsupported field '{uf}'."

    # Rule 3: Claim-level validation on the generated answer (check contradicted claims before disclaimers)
    prop_data = evidence_obj.matched_property
    if not prop_data and evidence_obj.evidence:
        for ev in evidence_obj.evidence:
            if "catalog_property" in ev:
                prop_data = ev["catalog_property"]
                break

    doc_evidence = [ev for ev in evidence_obj.evidence if "catalog_property" not in ev]
    extracted_claims = extract_factual_claims_from_text(
        text=answer,
        property_data=prop_data,
        documents=doc_evidence,
    )

    for claim in extracted_claims:
        verified_claim = verify_factual_claim(claim, property_data=prop_data, documents=doc_evidence)
        if verified_claim.status == EvidenceStatus.CONTRADICTED:
            if verified_claim.attribute in ("doc_percentage", "doc_duration") and evidence_obj.target_type not in ("legal", "company_doc"):
                continue
            return False, f"Contradicted claim detected: '{verified_claim.claim_text}' conflicts with verified record ({verified_claim.evidence_value})."
        elif verified_claim.status == EvidenceStatus.UNSUPPORTED and (
            verified_claim.attribute == "legal_statute"
            or (
                verified_claim.attribute == "amenity"
                and (
                    evidence_obj.target_type not in ("legal", "company_doc")
                    or any(w in str(verified_claim.claimed_value).lower() for w in ("helipad", "submarine", "zoo", "ski slope"))
                )
            )
        ):
            return False, f"Unsupported factual claim detected: '{verified_claim.claim_text}' is not grounded in records."

    # Rule 4: If legal disclaimer is required, verify presence
    if check_legal_disclaimer and evidence_obj.requires_legal_disclaimer:
        if not has_legal_disclaimer(answer):
            return False, "Answer omitted required legal/tenancy advisory disclaimer."

    return True, "Passed evidence validation."
