"""
appointment_service.py — EstateVoice AI Phase 8

SQLite-backed appointment scheduling, deterministic availability checking,
and local email outbox.  No real-world bookings or SMTP — demo only.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import uuid
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.config import get_settings
from app.models.appointment import (
    AppointmentCreate,
    AppointmentRecord,
    AppointmentStatus,
    AppointmentUpdate,
    AvailabilityCheckResponse,
    AvailabilitySlot,
    EmailOutboxStatus,
    EmailRecord,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Database Initialisation
# ---------------------------------------------------------------------------

_appointment_conn: Optional[sqlite3.Connection] = None


def _get_conn() -> sqlite3.Connection:
    global _appointment_conn
    if _appointment_conn is not None:
        return _appointment_conn
    settings = get_settings()
    db_path = settings.appointment_db_path
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _appointment_conn = conn
    return conn


def init_appointment_db() -> None:
    """Create appointments and email_outbox tables if they do not exist."""
    conn = _get_conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS appointments (
            appointment_id   TEXT PRIMARY KEY,
            customer_id      TEXT,
            conversation_id  TEXT,
            property_id      TEXT NOT NULL,
            appointment_date TEXT NOT NULL,
            appointment_time TEXT NOT NULL,
            duration         INTEGER NOT NULL DEFAULT 30,
            status           TEXT NOT NULL DEFAULT 'pending_confirmation',
            customer_notes   TEXT,
            created_at       TEXT NOT NULL,
            updated_at       TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS email_outbox (
            email_id        TEXT PRIMARY KEY,
            appointment_id  TEXT NOT NULL,
            recipient_email TEXT,
            subject         TEXT,
            body            TEXT,
            status          TEXT NOT NULL DEFAULT 'queued',
            created_at      TEXT NOT NULL,
            FOREIGN KEY (appointment_id) REFERENCES appointments(appointment_id)
        );
        """
    )
    conn.commit()

    # Migration check for existing tables
    cols = [r[1] for r in conn.execute("PRAGMA table_info(appointments)").fetchall()]
    if cols and "duration" not in cols:
        conn.execute("ALTER TABLE appointments ADD COLUMN duration INTEGER DEFAULT 30")
        if "duration_minutes" in cols:
            conn.execute("UPDATE appointments SET duration = duration_minutes")
        conn.commit()

    email_cols = [r[1] for r in conn.execute("PRAGMA table_info(email_outbox)").fetchall()]
    if email_cols and "recipient_email" not in email_cols:
        conn.execute("ALTER TABLE email_outbox ADD COLUMN recipient_email TEXT")
        if "recipient" in email_cols:
            conn.execute("UPDATE email_outbox SET recipient_email = recipient")
        conn.commit()


# Auto-init on import
init_appointment_db()


# ---------------------------------------------------------------------------
# Date / Time Parsing Helper
# ---------------------------------------------------------------------------

WORD_TO_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "noon": 12, "midday": 12,
}


def parse_appointment_datetime(text: str) -> Dict[str, Optional[str]]:
    """
    Best-effort extraction of a date and time from conversational text.
    Handles spoken digits, words ('nine AM', 'at 9'), 24-hour and 12-hour formats.
    Returns ``{"date": "YYYY-MM-DD" | None, "time": "HH:MM" | None}``.
    """
    lower = text.lower().strip()
    today = date.today()
    result: Dict[str, Optional[str]] = {"date": None, "time": None}

    # --- Date extraction ---
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso_match:
        result["date"] = iso_match.group(1)
    elif "today" in lower:
        result["date"] = today.isoformat()
    elif "tomorrow" in lower:
        result["date"] = (today + timedelta(days=1)).isoformat()
    elif "day after tomorrow" in lower:
        result["date"] = (today + timedelta(days=2)).isoformat()
    else:
        # "next Monday", "this Friday", etc.
        day_names = {
            "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
            "friday": 4, "saturday": 5, "sunday": 6,
        }
        for name, weekday_num in day_names.items():
            if name in lower:
                days_ahead = (weekday_num - today.weekday()) % 7
                if days_ahead == 0:
                    days_ahead = 7
                result["date"] = (today + timedelta(days=days_ahead)).isoformat()
                break

    # --- Time extraction ---
    # 1. 24-hour format (e.g., "15:00", "09:30", "11:15")
    time24 = re.search(r"\b(\d{1,2}):(\d{2})\b", text)
    if time24:
        h, m = int(time24.group(1)), int(time24.group(2))
        if 0 <= h <= 23 and 0 <= m <= 59:
            result["time"] = f"{h:02d}:{m:02d}"

    word_pattern = r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"

    # 2. 12-hour with am/pm (e.g. "3 PM", "nine am", "9:30 am", "9am")
    if not result["time"]:
        t12 = re.search(rf"\b(\d{{1,2}}|{word_pattern})(?::(\d{{2}}))?\s*(am|pm|a\.m\.|p\.m\.)\b", lower)
        if t12:
            val = t12.group(1)
            h = WORD_TO_NUM.get(val, int(val) if val.isdigit() else 0)
            m = int(t12.group(2) or 0)
            period = t12.group(3).replace(".", "")
            if period == "pm" and h != 12:
                h += 12
            if period == "am" and h == 12:
                h = 0
            if 0 <= h <= 23 and 0 <= m <= 59:
                result["time"] = f"{h:02d}:{m:02d}"

    # 3. O'clock (e.g. "9 o'clock", "nine oclock")
    if not result["time"]:
        oclock = re.search(rf"\b(\d{{1,2}}|{word_pattern})\s*(?:o\s*\'?\s*clock)\b", lower)
        if oclock:
            val = oclock.group(1)
            h = WORD_TO_NUM.get(val, int(val) if val.isdigit() else 0)
            if 1 <= h <= 6:
                h += 12
            if 0 <= h <= 23:
                result["time"] = f"{h:02d}:00"

    # 4. Preposition phrases: "at 9", "for 9", "on 9", "visit on nine", "go for 9", "at 10"
    if not result["time"]:
        prep = re.search(rf"\b(?:at|for|on|around|by)\s+(\d{{1,2}}|{word_pattern})\b", lower)
        if prep:
            val = prep.group(1)
            h = WORD_TO_NUM.get(val, int(val) if val.isdigit() else 0)
            if 1 <= h <= 6:
                h += 12
            if 0 <= h <= 23:
                result["time"] = f"{h:02d}:00"

    # 5. Times of day words
    if not result["time"]:
        if "afternoon" in lower:
            result["time"] = "14:00"
        elif "noon" in lower or "midday" in lower:
            result["time"] = "12:00"
        elif "morning" in lower:
            result["time"] = "10:00"
        elif "evening" in lower:
            result["time"] = "17:00"

    # 6. Standalone or repeated numbers/words: "nine", "9", "nine, nine...", "10", "11"
    if not result["time"]:
        if not any(phrase in lower for phrase in ["first one", "option 1", "option 2", "option 3", "the first", "second", "third", "bedroom", "2-bedroom", "2 bedroom"]):
            words_found = re.findall(rf"\b(\d{{1,2}}|{word_pattern})\b", lower)
            if words_found:
                val = words_found[0]
                h = WORD_TO_NUM.get(val, int(val) if val.isdigit() else 0)
                if 1 <= h <= 18:
                    if 1 <= h <= 6:
                        h += 12
                    result["time"] = f"{h:02d}:00"

    return result


# ---------------------------------------------------------------------------
# Availability Checking
# ---------------------------------------------------------------------------

def _is_business_day(d: date) -> bool:
    settings = get_settings()
    return d.weekday() in settings.business_days


def _in_business_hours(t: time, duration: int = 30) -> bool:
    settings = get_settings()
    start = time(settings.business_start_hour, 0)
    end_dt = datetime.combine(date.today(), time(settings.business_end_hour, 0))
    end_limit = (end_dt - timedelta(minutes=duration)).time()
    return start <= t <= end_limit


def _has_conflict(property_id: str, d: str, t: str, duration: int, exclude_id: Optional[str] = None) -> bool:
    """Return True if the proposed slot overlaps an existing active appointment."""
    settings = get_settings()
    buffer = settings.appointment_buffer_minutes
    conn = _get_conn()
    rows = conn.execute(
        "SELECT appointment_time, duration FROM appointments "
        "WHERE property_id = ? AND appointment_date = ? AND status NOT IN ('cancelled') "
        "AND (appointment_id != ? OR ? IS NULL)",
        (property_id, d, exclude_id or "", exclude_id),
    ).fetchall()

    proposed_start = datetime.strptime(t, "%H:%M")
    proposed_end = proposed_start + timedelta(minutes=duration + buffer)

    for row in rows:
        existing_start = datetime.strptime(row["appointment_time"], "%H:%M")
        existing_end = existing_start + timedelta(minutes=row["duration"] + buffer)
        if proposed_start < existing_end and proposed_end > existing_start:
            return True
    return False


def check_availability(
    property_id: str,
    appointment_date: str,
    appointment_time: str,
    duration: int = 30,
) -> AvailabilityCheckResponse:
    """Deterministic availability check with alternative suggestions."""
    try:
        d = date.fromisoformat(appointment_date)
    except (ValueError, TypeError):
        return AvailabilityCheckResponse(
            available=False,
            property_id=property_id,
            requested_date=appointment_date,
            requested_time=appointment_time,
            duration=duration,
            conflict_reason="Invalid date format. Please use YYYY-MM-DD.",
        )

    try:
        t = datetime.strptime(appointment_time, "%H:%M").time()
    except (ValueError, TypeError):
        return AvailabilityCheckResponse(
            available=False,
            property_id=property_id,
            requested_date=appointment_date,
            requested_time=appointment_time,
            duration=duration,
            conflict_reason="Invalid time format. Please use HH:MM (24-hour).",
        )

    if d < date.today():
        return AvailabilityCheckResponse(
            available=False,
            property_id=property_id,
            requested_date=appointment_date,
            requested_time=appointment_time,
            duration=duration,
            conflict_reason="Cannot book appointments in the past.",
        )

    if not _is_business_day(d):
        alts = get_alternative_slots(property_id, appointment_date)
        return AvailabilityCheckResponse(
            available=False,
            property_id=property_id,
            requested_date=appointment_date,
            requested_time=appointment_time,
            duration=duration,
            conflict_reason="Selected date falls outside business days (Mon–Sat).",
            alternative_slots=alts,
        )

    if not _in_business_hours(t, duration):
        settings = get_settings()
        alts = get_alternative_slots(property_id, appointment_date)
        return AvailabilityCheckResponse(
            available=False,
            property_id=property_id,
            requested_date=appointment_date,
            requested_time=appointment_time,
            duration=duration,
            conflict_reason=f"Outside business hours ({settings.business_start_hour:02d}:00–{settings.business_end_hour:02d}:00).",
            alternative_slots=alts,
        )

    if _has_conflict(property_id, appointment_date, appointment_time, duration):
        alts = get_alternative_slots(property_id, appointment_date)
        return AvailabilityCheckResponse(
            available=False,
            property_id=property_id,
            requested_date=appointment_date,
            requested_time=appointment_time,
            duration=duration,
            conflict_reason="Time slot conflicts with an existing appointment.",
            alternative_slots=alts,
        )

    return AvailabilityCheckResponse(
        available=True,
        property_id=property_id,
        requested_date=appointment_date,
        requested_time=appointment_time,
        duration=duration,
    )


def get_alternative_slots(property_id: str, target_date: str, count: int = 3) -> List[AvailabilitySlot]:
    """Return up to `count` available slots on the target date or the next business day."""
    settings = get_settings()
    slots: List[AvailabilitySlot] = []
    duration = settings.default_appointment_duration

    try:
        d = date.fromisoformat(target_date)
    except (ValueError, TypeError):
        d = date.today() + timedelta(days=1)

    # Try the target date first, then subsequent business days
    for day_offset in range(0, 14):
        candidate_date = d + timedelta(days=day_offset)
        if not _is_business_day(candidate_date):
            continue
        t_cursor = time(settings.business_start_hour, 0)
        end_t = time(settings.business_end_hour, 0)
        while True:
            t_str = t_cursor.strftime("%H:%M")
            if not _in_business_hours(t_cursor, duration):
                break
            if not _has_conflict(property_id, candidate_date.isoformat(), t_str, duration):
                slots.append(AvailabilitySlot(
                    date=candidate_date.isoformat(),
                    time=t_str,
                    duration=duration,
                ))
                if len(slots) >= count:
                    return slots
            # Advance by duration + buffer
            next_dt = datetime.combine(candidate_date, t_cursor) + timedelta(
                minutes=duration + settings.appointment_buffer_minutes
            )
            if next_dt.time() >= end_t:
                break
            t_cursor = next_dt.time()
    return slots


# ---------------------------------------------------------------------------
# CRUD Operations
# ---------------------------------------------------------------------------

def create_appointment(appt_in: AppointmentCreate) -> AppointmentRecord:
    """Persist a new appointment with status pending_confirmation."""
    conn = _get_conn()
    appt_id = f"APPT-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.utcnow().isoformat()
    conn.execute(
        "INSERT INTO appointments (appointment_id, customer_id, conversation_id, "
        "property_id, appointment_date, appointment_time, duration, status, customer_notes, "
        "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            appt_id,
            appt_in.customer_id,
            appt_in.conversation_id or "",
            appt_in.property_id,
            appt_in.appointment_date,
            appt_in.appointment_time,
            appt_in.duration,
            AppointmentStatus.pending_confirmation.value,
            appt_in.customer_notes,
            now,
            now,
        ),
    )
    conn.commit()
    return get_appointment_by_id(appt_id)  # type: ignore[return-value]


def confirm_appointment(appointment_id: str) -> Optional[AppointmentRecord]:
    conn = _get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute(
        "UPDATE appointments SET status = ?, updated_at = ? WHERE appointment_id = ?",
        (AppointmentStatus.confirmed.value, now, appointment_id),
    )
    conn.commit()
    return get_appointment_by_id(appointment_id)


def reschedule_appointment(
    appointment_id: str,
    new_date: str,
    new_time: str,
) -> Optional[AppointmentRecord]:
    """Reschedule after checking availability for the new slot."""
    existing = get_appointment_by_id(appointment_id)
    if not existing:
        return None
    avail = check_availability(existing.property_id, new_date, new_time, existing.duration)
    if not avail.available:
        return None
    conn = _get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute(
        "UPDATE appointments SET appointment_date = ?, appointment_time = ?, "
        "status = ?, updated_at = ? WHERE appointment_id = ?",
        (new_date, new_time, AppointmentStatus.confirmed.value, now, appointment_id),
    )
    conn.commit()
    return get_appointment_by_id(appointment_id)


def cancel_appointment(appointment_id: str) -> Optional[AppointmentRecord]:
    """Set status to cancelled — record is preserved, never deleted."""
    conn = _get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute(
        "UPDATE appointments SET status = ?, updated_at = ? WHERE appointment_id = ?",
        (AppointmentStatus.cancelled.value, now, appointment_id),
    )
    conn.commit()
    return get_appointment_by_id(appointment_id)


def get_appointment_by_id(appointment_id: str) -> Optional[AppointmentRecord]:
    conn = _get_conn()
    row = conn.execute(
        "SELECT * FROM appointments WHERE appointment_id = ?", (appointment_id,)
    ).fetchone()
    if not row:
        return None
    return _row_to_record(row)


def get_appointments_by_customer(customer_id: str) -> List[AppointmentRecord]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM appointments WHERE customer_id = ? ORDER BY created_at DESC",
        (customer_id,),
    ).fetchall()
    return [_row_to_record(r) for r in rows]


def get_appointments_by_conversation(conversation_id: str) -> List[AppointmentRecord]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM appointments WHERE conversation_id = ? ORDER BY created_at DESC",
        (conversation_id,),
    ).fetchall()
    return [_row_to_record(r) for r in rows]


def _row_to_record(row: sqlite3.Row) -> AppointmentRecord:
    duration_val = 30
    if "duration" in row.keys() and row["duration"] is not None:
        duration_val = int(row["duration"])
    elif "duration_minutes" in row.keys() and row["duration_minutes"] is not None:
        duration_val = int(row["duration_minutes"])

    return AppointmentRecord(
        appointment_id=row["appointment_id"],
        customer_id=row["customer_id"],
        conversation_id=row["conversation_id"],
        property_id=row["property_id"],
        appointment_date=row["appointment_date"],
        appointment_time=row["appointment_time"],
        duration=duration_val,
        status=AppointmentStatus(row["status"]),
        customer_notes=row["customer_notes"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


# ---------------------------------------------------------------------------
# Email Outbox (Local Demo — No SMTP)
# ---------------------------------------------------------------------------

def generate_confirmation_email(appointment_id: str) -> Optional[EmailRecord]:
    """Create a local confirmation email in the outbox."""
    appt = get_appointment_by_id(appointment_id)
    if not appt:
        return None

    email_id = f"EMAIL-{uuid.uuid4().hex[:8].upper()}"
    subject = f"Viewing Confirmation — {appt.property_id} on {appt.appointment_date}"
    body = (
        f"Dear Valued Client,\n\n"
        f"Your property viewing has been confirmed.\n\n"
        f"  Appointment ID : {appt.appointment_id}\n"
        f"  Property       : {appt.property_id}\n"
        f"  Date           : {appt.appointment_date}\n"
        f"  Time           : {appt.appointment_time}\n"
        f"  Duration       : {appt.duration} minutes\n\n"
        f"Please arrive 5 minutes early and bring a valid Emirates ID or passport.\n\n"
        f"If you need to reschedule or cancel, please contact us at least 24 hours in advance.\n\n"
        f"Best regards,\n"
        f"EstateVoice Realty\n"
        f"[LOCAL DEMO — no real email sent]"
    )

    conn = _get_conn()
    now = datetime.utcnow().isoformat()
    email_val = "client@demo.estatevoice.ae"
    cols = [r[1] for r in conn.execute("PRAGMA table_info(email_outbox)").fetchall()]
    if "recipient" in cols and "recipient_email" in cols:
        conn.execute(
            "INSERT INTO email_outbox (email_id, appointment_id, recipient, recipient_email, subject, body, status, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (email_id, appointment_id, email_val, email_val, subject, body, EmailOutboxStatus.sent_simulated.value, now),
        )
    elif "recipient" in cols:
        conn.execute(
            "INSERT INTO email_outbox (email_id, appointment_id, recipient, subject, body, status, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (email_id, appointment_id, email_val, subject, body, EmailOutboxStatus.sent_simulated.value, now),
        )
    else:
        conn.execute(
            "INSERT INTO email_outbox (email_id, appointment_id, recipient_email, subject, body, status, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (email_id, appointment_id, email_val, subject, body, EmailOutboxStatus.sent_simulated.value, now),
        )
    conn.commit()
    return get_email_by_id(email_id)


def _row_to_email_record(row: sqlite3.Row) -> EmailRecord:
    recip = None
    if "recipient_email" in row.keys() and row["recipient_email"] is not None:
        recip = row["recipient_email"]
    elif "recipient" in row.keys() and row["recipient"] is not None:
        recip = row["recipient"]
    return EmailRecord(
        email_id=row["email_id"],
        appointment_id=row["appointment_id"],
        recipient_email=recip,
        subject=row["subject"],
        body=row["body"],
        status=EmailOutboxStatus(row["status"]),
        created_at=row["created_at"],
    )


def get_email_by_id(email_id: str) -> Optional[EmailRecord]:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM email_outbox WHERE email_id = ?", (email_id,)).fetchone()
    if not row:
        return None
    return _row_to_email_record(row)


def get_emails_by_appointment(appointment_id: str) -> List[EmailRecord]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM email_outbox WHERE appointment_id = ? ORDER BY created_at DESC",
        (appointment_id,),
    ).fetchall()
    return [_row_to_email_record(r) for r in rows]
