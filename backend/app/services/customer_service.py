"""
customer_service.py — EstateVoice AI Phase 7

Persistent SQLite storage, lead qualification scoring engine, and human escalation
subsystem for customer profiles.
Logically and physically separate from LangGraph checkpoints.
Includes PII log masking, duplicate prevention, and privacy consent management.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.config import get_settings
from app.models.customer import (
    ConsentStatus,
    CustomerAnonymizeResponse,
    CustomerCreate,
    CustomerIntent,
    CustomerProfile,
    CustomerUpdate,
    EscalationCreate,
    EscalationPriority,
    EscalationReason,
    EscalationRecord,
    EscalationStatus,
    EscalationUpdate,
    LeadCategory,
    LeadScoreBreakdown,
    LeadScoreFactor,
    LeadStatus,
    PreferredContactMethod,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PII Log Redaction / Masking
# ---------------------------------------------------------------------------

def mask_pii(text: str) -> str:
    """Masks phone numbers and email addresses in log messages."""
    if not text:
        return text
    # Mask email: john.doe@example.com -> j***e@example.com
    def _mask_email(match):
        name, domain = match.group(1), match.group(2)
        if len(name) <= 2:
            masked_name = name[0] + "***"
        else:
            masked_name = name[0] + "***" + name[-1]
        return f"{masked_name}@{domain}"

    masked = re.sub(r"\b([a-zA-Z0-9_.+-]+)@([a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)\b", _mask_email, text)

    # Mask phone: +971 50 123 4567 -> +971 50 *** 4567
    def _mask_phone(match):
        val = match.group(0)
        digits = re.sub(r"\D", "", val)
        if len(digits) >= 7:
            return val[:4] + " *** " + val[-4:]
        return "***"

    masked = re.sub(r"(?:\+?\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}", _mask_phone, masked)
    return masked


# ---------------------------------------------------------------------------
# Database Initialization & Connection
# ---------------------------------------------------------------------------

def get_customer_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Returns an open connection to the dedicated customer SQLite database."""
    if db_path is None:
        settings = get_settings()
        db_path = getattr(settings, "customer_db_path", "data/customer_profiles.db")

    parent = os.path.dirname(os.path.abspath(db_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_customer_db(db_path: Optional[str] = None) -> None:
    """Creates the customer and escalation tables if they do not exist."""
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            full_name TEXT,
            phone TEXT,
            email TEXT,
            preferred_contact_method TEXT DEFAULT 'any',
            intent TEXT,
            property_type TEXT,
            preferred_location TEXT,
            min_budget REAL,
            max_budget REAL,
            bedrooms INTEGER,
            additional_requirements TEXT,
            timeline TEXT,
            consent_status TEXT DEFAULT 'not_requested',
            consent_timestamp TEXT,
            linked_conversation_id TEXT,
            lead_status TEXT DEFAULT 'new',
            lead_score INTEGER DEFAULT 0,
            lead_category TEXT DEFAULT 'Low',
            lead_score_breakdown TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_customers_conv_id ON customers(linked_conversation_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_customers_email ON customers(email)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_customers_phone ON customers(phone)")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS escalations (
            escalation_id TEXT PRIMARY KEY,
            customer_id TEXT,
            conversation_id TEXT NOT NULL,
            reason TEXT NOT NULL,
            priority TEXT NOT NULL,
            conversation_summary TEXT NOT NULL,
            status TEXT DEFAULT 'pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_escalations_conv_id ON escalations(conversation_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_escalations_cust_id ON escalations(customer_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_escalations_status ON escalations(status)")

    conn.commit()


# ---------------------------------------------------------------------------
# Rule-Based Lead Qualification Scoring Engine (0–100)
# ---------------------------------------------------------------------------

def calculate_lead_score(cust_data: Dict[str, Any], conversation_turn_count: int = 0) -> Tuple[int, LeadCategory, Dict[str, Any]]:
    """
    Computes a transparent, rule-based qualification score (0-100) and breakdown
    based on verified customer profile attributes.
    """
    factors: List[LeadScoreFactor] = []
    total = 0

    # 1. Clear customer intent (20 pts)
    intent = str(cust_data.get("intent") or "").lower()
    if intent in ("buy", "rent", "investment"):
        factors.append(LeadScoreFactor(
            factor="Clear Customer Intent",
            points_awarded=20,
            max_points=20,
            verified=True,
            reason=f"Explicit transaction intent specified ({intent}).",
        ))
        total += 20
    else:
        factors.append(LeadScoreFactor(
            factor="Clear Customer Intent",
            points_awarded=0,
            max_points=20,
            verified=False,
            reason="Transaction intent is unknown or general.",
        ))

    # 2. Budget provided (15 pts)
    max_b = cust_data.get("max_budget")
    min_b = cust_data.get("min_budget")
    if (max_b is not None and max_b > 0) or (min_b is not None and min_b > 0):
        factors.append(LeadScoreFactor(
            factor="Budget Provided",
            points_awarded=15,
            max_points=15,
            verified=True,
            reason=f"Valid price budget verified (AED {max_b or min_b:,.0f}).",
        ))
        total += 15
    else:
        factors.append(LeadScoreFactor(
            factor="Budget Provided",
            points_awarded=0,
            max_points=15,
            verified=False,
            reason="No verified budget provided.",
        ))

    # 3. Preferred location (10 pts)
    loc = cust_data.get("preferred_location")
    if loc and str(loc).strip():
        factors.append(LeadScoreFactor(
            factor="Preferred Location",
            points_awarded=10,
            max_points=10,
            verified=True,
            reason=f"Specific community requested ({loc}).",
        ))
        total += 10
    else:
        factors.append(LeadScoreFactor(
            factor="Preferred Location",
            points_awarded=0,
            max_points=10,
            verified=False,
            reason="Location preference is unspecified.",
        ))

    # 4. Property type & requirements (10 pts)
    ptype = cust_data.get("property_type")
    beds = cust_data.get("bedrooms")
    reqs = cust_data.get("additional_requirements")
    if ptype or beds is not None or reqs:
        pts = 10
        desc = []
        if ptype:
            desc.append(f"Type: {ptype}")
        if beds is not None:
            desc.append(f"{beds} Beds")
        factors.append(LeadScoreFactor(
            factor="Property Type and Requirements",
            points_awarded=pts,
            max_points=10,
            verified=True,
            reason=f"Requirements specified ({', '.join(desc) if desc else 'custom requirements'}).",
        ))
        total += pts
    else:
        factors.append(LeadScoreFactor(
            factor="Property Type and Requirements",
            points_awarded=0,
            max_points=10,
            verified=False,
            reason="No property specifications or bedroom counts provided.",
        ))

    # 5. Timeline provided (15 pts)
    timeline = cust_data.get("timeline")
    if timeline and str(timeline).strip():
        factors.append(LeadScoreFactor(
            factor="Timeline Provided",
            points_awarded=15,
            max_points=15,
            verified=True,
            reason=f"Target moving/buying timeline provided ({timeline}).",
        ))
        total += 15
    else:
        factors.append(LeadScoreFactor(
            factor="Timeline Provided",
            points_awarded=0,
            max_points=15,
            verified=False,
            reason="Timeline is unspecified.",
        ))

    # 6. Contact information with consent (15 pts)
    consent = cust_data.get("consent_status")
    has_contact = bool(cust_data.get("email") or cust_data.get("phone"))
    if consent == ConsentStatus.granted and has_contact:
        factors.append(LeadScoreFactor(
            factor="Contact Information with Consent",
            points_awarded=15,
            max_points=15,
            verified=True,
            reason="Valid contact details verified with explicit customer consent.",
        ))
        total += 15
    else:
        factors.append(LeadScoreFactor(
            factor="Contact Information with Consent",
            points_awarded=0,
            max_points=15,
            verified=False,
            reason="Missing contact details or consent was not granted.",
        ))

    # 7. Genuine engagement and interest (15 pts)
    # Awarded if customer has engaged in >= 3 turns or provided >= 4 distinct preference attributes
    specified_count = sum(1 for k in ["intent", "preferred_location", "property_type", "max_budget", "bedrooms", "timeline"] if cust_data.get(k) is not None)
    if conversation_turn_count >= 3 or specified_count >= 4:
        factors.append(LeadScoreFactor(
            factor="Genuine Engagement and Interest",
            points_awarded=15,
            max_points=15,
            verified=True,
            reason="Customer demonstrated high engagement across conversation turns.",
        ))
        total += 15
    else:
        factors.append(LeadScoreFactor(
            factor="Genuine Engagement and Interest",
            points_awarded=0,
            max_points=15,
            verified=False,
            reason="Low engagement or early inquiry.",
        ))

    # Determine Category
    if total >= 80:
        cat = LeadCategory.very_high
    elif total >= 60:
        cat = LeadCategory.high
    elif total >= 30:
        cat = LeadCategory.medium
    else:
        cat = LeadCategory.low

    breakdown = {
        "total_score": total,
        "category": cat.value,
        "factors": [f.model_dump() for f in factors],
        "calculated_at": datetime.now(timezone.utc).isoformat(),
    }

    return total, cat, breakdown


# ---------------------------------------------------------------------------
# Customer Profile CRUD Operations
# ---------------------------------------------------------------------------

def create_customer(
    customer_in: CustomerCreate,
    db_path: Optional[str] = None,
    conversation_turns: int = 1,
) -> CustomerProfile:
    """
    Creates a new customer profile.
    Prevents duplicates by checking existing email, phone, or linked_conversation_id.
    """
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()

    # 1. Duplicate check by email or phone
    if customer_in.email:
        cur.execute("SELECT customer_id FROM customers WHERE email = ?", (customer_in.email,))
        row = cur.fetchone()
        if row:
            logger.info(f"Customer already exists with email {mask_pii(customer_in.email)}; updating existing.")
            return update_customer(row["customer_id"], CustomerUpdate(**customer_in.model_dump(exclude_unset=True)), db_path=db_path)

    if customer_in.phone:
        cur.execute("SELECT customer_id FROM customers WHERE phone = ?", (customer_in.phone,))
        row = cur.fetchone()
        if row:
            logger.info(f"Customer already exists with phone {mask_pii(customer_in.phone)}; updating existing.")
            return update_customer(row["customer_id"], CustomerUpdate(**customer_in.model_dump(exclude_unset=True)), db_path=db_path)

    if customer_in.linked_conversation_id:
        cur.execute("SELECT customer_id FROM customers WHERE linked_conversation_id = ?", (customer_in.linked_conversation_id,))
        row = cur.fetchone()
        if row:
            logger.info(f"Customer already linked to conversation {customer_in.linked_conversation_id}; updating.")
            return update_customer(row["customer_id"], CustomerUpdate(**customer_in.model_dump(exclude_unset=True)), db_path=db_path)

    # 2. Generate unique Customer ID
    cust_id = f"CUST-{uuid.uuid4().hex[:8].upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()
    consent_ts = now_iso if customer_in.consent_status == ConsentStatus.granted else None

    # 3. Calculate Lead Score
    cust_dict = customer_in.model_dump()
    score, category, breakdown = calculate_lead_score(cust_dict, conversation_turn_count=conversation_turns)

    # 4. Insert Record
    cur.execute(
        """
        INSERT INTO customers (
            customer_id, full_name, phone, email, preferred_contact_method,
            intent, property_type, preferred_location, min_budget, max_budget,
            bedrooms, additional_requirements, timeline, consent_status,
            consent_timestamp, linked_conversation_id, lead_status, lead_score,
            lead_category, lead_score_breakdown, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            cust_id,
            customer_in.full_name,
            customer_in.phone,
            customer_in.email,
            customer_in.preferred_contact_method.value if customer_in.preferred_contact_method else "any",
            customer_in.intent.value if customer_in.intent else None,
            customer_in.property_type,
            customer_in.preferred_location,
            customer_in.min_budget,
            customer_in.max_budget,
            customer_in.bedrooms,
            customer_in.additional_requirements,
            customer_in.timeline,
            customer_in.consent_status.value,
            consent_ts,
            customer_in.linked_conversation_id,
            LeadStatus.new.value,
            score,
            category.value,
            json.dumps(breakdown),
            now_iso,
            now_iso,
        ),
    )
    conn.commit()

    logger.info(f"Created customer profile {cust_id} with score {score} ({category.value}).")
    return get_customer_by_id(cust_id, db_path=db_path)


def get_customer_by_id(customer_id: str, db_path: Optional[str] = None) -> Optional[CustomerProfile]:
    """Retrieves a customer profile by ID."""
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,))
    row = cur.fetchone()
    if not row:
        return None

    d = dict(row)
    if d.get("lead_score_breakdown"):
        try:
            d["lead_score_breakdown"] = json.loads(d["lead_score_breakdown"])
        except Exception:
            pass

    return CustomerProfile(**d)


def get_customer_by_conversation_id(conversation_id: str, db_path: Optional[str] = None) -> Optional[CustomerProfile]:
    """Retrieves customer profile linked to a specific conversation thread."""
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM customers WHERE linked_conversation_id = ?", (conversation_id,))
    row = cur.fetchone()
    if not row:
        return None

    d = dict(row)
    if d.get("lead_score_breakdown"):
        try:
            d["lead_score_breakdown"] = json.loads(d["lead_score_breakdown"])
        except Exception:
            pass

    return CustomerProfile(**d)


def update_customer(
    customer_id: str,
    update_in: CustomerUpdate,
    db_path: Optional[str] = None,
    conversation_turns: int = 1,
) -> Optional[CustomerProfile]:
    """
    Updates fields on an existing customer profile and recalculates lead score.
    """
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()

    existing = get_customer_by_id(customer_id, db_path=db_path)
    if not existing:
        return None

    current_data = existing.model_dump()
    update_data = update_in.model_dump(exclude_unset=True)

    # Merge updates
    for k, v in update_data.items():
        if v is not None:
            if hasattr(v, "value"):
                current_data[k] = v.value
            else:
                current_data[k] = v

    now_iso = datetime.now(timezone.utc).isoformat()
    current_data["updated_at"] = now_iso

    # Handle consent status transitions
    if update_in.consent_status == ConsentStatus.granted and not existing.consent_timestamp:
        current_data["consent_timestamp"] = now_iso
    elif update_in.consent_status == ConsentStatus.withdrawn:
        current_data["full_name"] = None
        current_data["phone"] = None
        current_data["email"] = None

    # Recalculate lead score
    score, category, breakdown = calculate_lead_score(current_data, conversation_turn_count=conversation_turns)
    current_data["lead_score"] = score
    current_data["lead_category"] = category.value
    current_data["lead_score_breakdown"] = breakdown

    cur.execute(
        """
        UPDATE customers SET
            full_name = ?, phone = ?, email = ?, preferred_contact_method = ?,
            intent = ?, property_type = ?, preferred_location = ?, min_budget = ?,
            max_budget = ?, bedrooms = ?, additional_requirements = ?, timeline = ?,
            consent_status = ?, consent_timestamp = ?, lead_status = ?,
            lead_score = ?, lead_category = ?, lead_score_breakdown = ?, updated_at = ?
        WHERE customer_id = ?
        """,
        (
            current_data.get("full_name"),
            current_data.get("phone"),
            current_data.get("email"),
            current_data.get("preferred_contact_method"),
            current_data.get("intent"),
            current_data.get("property_type"),
            current_data.get("preferred_location"),
            current_data.get("min_budget"),
            current_data.get("max_budget"),
            current_data.get("bedrooms"),
            current_data.get("additional_requirements"),
            current_data.get("timeline"),
            current_data.get("consent_status"),
            current_data.get("consent_timestamp"),
            current_data.get("lead_status"),
            score,
            category.value,
            json.dumps(breakdown),
            now_iso,
            customer_id,
        ),
    )
    conn.commit()

    logger.info(f"Updated customer profile {customer_id}; new score: {score} ({category.value}).")
    return get_customer_by_id(customer_id, db_path=db_path)


def anonymize_customer(customer_id: str, db_path: Optional[str] = None) -> Optional[CustomerAnonymizeResponse]:
    """
    Deletes/anonymizes personal contact information upon consent withdrawal.
    """
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()

    existing = get_customer_by_id(customer_id, db_path=db_path)
    if not existing:
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    cur.execute(
        """
        UPDATE customers SET
            full_name = NULL,
            phone = NULL,
            email = NULL,
            consent_status = 'withdrawn',
            updated_at = ?
        WHERE customer_id = ?
        """,
        (now_iso, customer_id),
    )
    conn.commit()

    # Recalculate score without personal contact details
    updated = get_customer_by_id(customer_id, db_path=db_path)
    if updated:
        s, c, b = calculate_lead_score(updated.model_dump())
        cur.execute(
            "UPDATE customers SET lead_score = ?, lead_category = ?, lead_score_breakdown = ? WHERE customer_id = ?",
            (s, c.value, json.dumps(b), customer_id),
        )
        conn.commit()

    logger.info(f"Anonymized personal details for customer {customer_id} on consent withdrawal.")
    return CustomerAnonymizeResponse(
        customer_id=customer_id,
        status="anonymized",
        message="Personal contact information successfully deleted.",
        anonymized_at=now_iso,
    )


# ---------------------------------------------------------------------------
# Human Escalation CRUD Operations
# ---------------------------------------------------------------------------

def create_escalation(
    escalation_in: EscalationCreate,
    db_path: Optional[str] = None,
) -> EscalationRecord:
    """
    Creates a new local human escalation record.
    """
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()

    esc_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()

    # Auto-assign priority if omitted
    priority = escalation_in.priority
    if priority is None:
        if escalation_in.reason == EscalationReason.customer_complaint:
            priority = EscalationPriority.urgent
        elif escalation_in.reason == EscalationReason.high_priority_lead:
            priority = EscalationPriority.high
        elif escalation_in.reason == EscalationReason.human_requested:
            priority = EscalationPriority.medium
        else:
            priority = EscalationPriority.low

    cur.execute(
        """
        INSERT INTO escalations (
            escalation_id, customer_id, conversation_id, reason, priority,
            conversation_summary, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            esc_id,
            escalation_in.customer_id,
            escalation_in.conversation_id,
            escalation_in.reason.value,
            priority.value,
            escalation_in.conversation_summary,
            EscalationStatus.pending.value,
            now_iso,
            now_iso,
        ),
    )
    conn.commit()

    logger.info(f"Logged local human escalation {esc_id} (Reason: {escalation_in.reason.value}, Priority: {priority.value}).")
    return get_escalation_by_id(esc_id, db_path=db_path)


def get_escalation_by_id(escalation_id: str, db_path: Optional[str] = None) -> Optional[EscalationRecord]:
    """Retrieves an escalation record by ID."""
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM escalations WHERE escalation_id = ?", (escalation_id,))
    row = cur.fetchone()
    if not row:
        return None
    return EscalationRecord(**dict(row))


def update_escalation(
    escalation_id: str,
    update_in: EscalationUpdate,
    db_path: Optional[str] = None,
) -> Optional[EscalationRecord]:
    """Updates status or priority of an escalation."""
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()

    existing = get_escalation_by_id(escalation_id, db_path=db_path)
    if not existing:
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    new_status = update_in.status.value if update_in.status else existing.status.value
    new_priority = update_in.priority.value if update_in.priority else existing.priority.value

    cur.execute(
        """
        UPDATE escalations SET status = ?, priority = ?, updated_at = ?
        WHERE escalation_id = ?
        """,
        (new_status, new_priority, now_iso, escalation_id),
    )
    conn.commit()

    logger.info(f"Updated escalation {escalation_id} to status '{new_status}'.")
    return get_escalation_by_id(escalation_id, db_path=db_path)


def list_escalations(
    status: Optional[EscalationStatus] = None,
    db_path: Optional[str] = None,
) -> List[EscalationRecord]:
    """Lists escalations optionally filtered by status."""
    init_customer_db(db_path)
    conn = get_customer_db_connection(db_path)
    cur = conn.cursor()
    if status:
        cur.execute("SELECT * FROM escalations WHERE status = ? ORDER BY created_at DESC", (status.value,))
    else:
        cur.execute("SELECT * FROM escalations ORDER BY created_at DESC")
    rows = cur.fetchall()
    return [EscalationRecord(**dict(r)) for r in rows]
