'''Memory service layer for Phase 11

Implements raw sqlite3 operations mirroring the style of ``customer_service.py``.
All timestamps are stored as ISO‑8601 UTC strings.
''' 

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.models.memory import (
    CustomerMemory,
    CustomerMemoryUpdate,
    ConversationSummary,
)

# ---------------------------------------------------------------------------
# Helper – singleton connection
# ---------------------------------------------------------------------------

def _get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Return a SQLite connection for the memory DB.

    The connection is created with ``check_same_thread=False`` to allow FastAPI
    workers to reuse it. The caller is responsible for closing if they open a
    temporary connection, but the typical pattern is a short‑lived connection per
    request.
    """
    if db_path is None:
        settings = get_settings()
        db_path = getattr(settings, "memory_db_path", "data/memory.db")

    parent = os.path.dirname(os.path.abspath(db_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # Self-healing schema guarantee: ensure tables always exist
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS customer_memory (
            customer_id TEXT PRIMARY KEY,
            memory_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            action TEXT NOT NULL,
            changes_json TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customer_memory(customer_id)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            customer_id TEXT,
            summary TEXT NOT NULL,
            customer_intent TEXT,
            unresolved_questions TEXT,
            properties_discussed TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customer_memory(customer_id)
        )
        """
    )
    conn.commit()
    return conn

# ---------------------------------------------------------------------------
# DB initialization
# ---------------------------------------------------------------------------

def init_memory_db(db_path: Optional[str] = None) -> None:
    """Create the three tables required for the memory subsystem.

    * ``customer_memory`` – stores the JSON representation of ``CustomerMemory``.
    * ``memory_audit_log`` – immutable audit trail of every update.
    * ``conversation_summaries`` – compact summaries for long conversations.
    """
    conn = _get_connection(db_path)
    cur = conn.cursor()

    # Customer memory table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS customer_memory (
            customer_id TEXT PRIMARY KEY,
            memory_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )

    # Audit log – one row per update
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            action TEXT NOT NULL,
            changes_json TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customer_memory(customer_id)
        )
        """
    )

    # Conversation summaries
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            customer_id TEXT,
            summary TEXT NOT NULL,
            customer_intent TEXT,
            unresolved_questions TEXT,
            properties_discussed TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customer_memory(customer_id)
        )
        """
    )

    conn.commit()
    conn.close()

# ---------------------------------------------------------------------------
# Customer memory CRUD
# ---------------------------------------------------------------------------

def get_customer_memory(customer_id: str, db_path: Optional[str] = None) -> Optional[CustomerMemory]:
    conn = _get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT memory_json FROM customer_memory WHERE customer_id = ?",
        (customer_id,),
    )
    row = cur.fetchone()
    conn.close()
    if row:
        data = json.loads(row["memory_json"])
        return CustomerMemory(**data)
    return None


def update_customer_memory(
    customer_id: str,
    updates: Dict[str, Any],
    db_path: Optional[str] = None,
) -> CustomerMemory:
    """Merge ``updates`` into the stored ``preferences`` JSON.

    If the customer does not exist, a new record is created with the supplied
    updates as the initial ``preferences`` dict.
    An audit log entry records the operation.
    """
    conn = _get_connection(db_path)
    cur = conn.cursor()

    now_iso = datetime.utcnow().isoformat()
    # Load existing memory (if any)
    cur.execute(
        "SELECT memory_json FROM customer_memory WHERE customer_id = ?",
        (customer_id,),
    )
    row = cur.fetchone()
    if row:
        existing = json.loads(row["memory_json"])
        # Merge dictionaries – shallow merge is sufficient for our free‑form prefs
        merged_prefs = {**existing.get("preferences", {}), **updates.get("preferences", {})}
        existing["preferences"] = merged_prefs
        existing["updated_at"] = now_iso
        memory_json = json.dumps(existing)
        cur.execute(
            "UPDATE customer_memory SET memory_json = ?, updated_at = ? WHERE customer_id = ?",
            (memory_json, now_iso, customer_id),
        )
        action = "update"
    else:
        # New record
        new_mem = {
            "customer_id": customer_id,
            "preferences": updates.get("preferences", {}),
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        memory_json = json.dumps(new_mem)
        cur.execute(
            "INSERT INTO customer_memory (customer_id, memory_json, created_at, updated_at) VALUES (?,?,?,?)",
            (customer_id, memory_json, now_iso, now_iso),
        )
        action = "create"

    # Audit log – store the raw update dict for traceability
    audit_entry = {
        "action": action,
        "changes": updates,
    }
    cur.execute(
        "INSERT INTO memory_audit_log (customer_id, action, changes_json, timestamp) VALUES (?,?,?,?)",
        (customer_id, action, json.dumps(updates), now_iso),
    )

    conn.commit()
    # Return the freshly stored model
    result = CustomerMemory(**json.loads(memory_json))
    conn.close()
    return result


def get_memory_audit_log(customer_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = _get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT action, changes_json, timestamp FROM memory_audit_log WHERE customer_id = ? ORDER BY id",
        (customer_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return [
        {"action": r["action"], "changes": json.loads(r["changes_json"]), "timestamp": r["timestamp"]}
        for r in rows
    ]


def delete_customer_memory(customer_id: str, db_path: Optional[str] = None) -> bool:
    conn = _get_connection(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM customer_memory WHERE customer_id = ?", (customer_id,))
    affected = cur.rowcount
    conn.commit()
    conn.close()
    return affected > 0

# ---------------------------------------------------------------------------
# Conversation summary handling
# ---------------------------------------------------------------------------

def save_conversation_summary(
    conversation_id: str,
    customer_id: Optional[str],
    summary: str,
    intent: Optional[str] = None,
    unresolved: Optional[List[str]] = None,
    properties_discussed: Optional[List[str]] = None,
    db_path: Optional[str] = None,
) -> ConversationSummary:
    conn = _get_connection(db_path)
    cur = conn.cursor()
    now_iso = datetime.utcnow().isoformat()

    cur.execute(
        "SELECT conversation_id FROM conversation_summaries WHERE conversation_id = ?",
        (conversation_id,),
    )
    exists = cur.fetchone()
    if exists:
        cur.execute(
            """
            UPDATE conversation_summaries
            SET customer_id = ?, summary = ?, customer_intent = ?,
                unresolved_questions = ?, properties_discussed = ?, updated_at = ?
            WHERE conversation_id = ?
            """,
            (
                customer_id,
                summary,
                intent,
                json.dumps(unresolved) if unresolved is not None else None,
                json.dumps(properties_discussed) if properties_discussed is not None else None,
                now_iso,
                conversation_id,
            ),
        )
    else:
        cur.execute(
            """
            INSERT INTO conversation_summaries (
                conversation_id, customer_id, summary, customer_intent,
                unresolved_questions, properties_discussed, created_at, updated_at
            ) VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                conversation_id,
                customer_id,
                summary,
                intent,
                json.dumps(unresolved) if unresolved is not None else None,
                json.dumps(properties_discussed) if properties_discussed is not None else None,
                now_iso,
                now_iso,
            ),
        )
    conn.commit()
    conn.close()
    return ConversationSummary(
        conversation_id=conversation_id,
        customer_id=customer_id,
        summary=summary,
        customer_intent=intent,
        unresolved_questions=unresolved,
        properties_discussed=properties_discussed,
        created_at=now_iso,
        updated_at=now_iso,
    )


def get_conversation_summary(
    conversation_id: str, db_path: Optional[str] = None
) -> Optional[ConversationSummary]:
    conn = _get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM conversation_summaries WHERE conversation_id = ?",
        (conversation_id,),
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return ConversationSummary(
        conversation_id=row["conversation_id"],
        customer_id=row["customer_id"],
        summary=row["summary"],
        customer_intent=row["customer_intent"],
        unresolved_questions=json.loads(row["unresolved_questions"]) if row["unresolved_questions"] else None,
        properties_discussed=json.loads(row["properties_discussed"]) if row["properties_discussed"] else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def summarize_conversation_if_needed(
    messages: List[Dict[str, Any]],
    conversation_id: str,
    customer_id: Optional[str],
    db_path: Optional[str] = None,
    threshold: int = 15,
) -> Optional[str]:
    """Very light‑weight summarisation.

    If the number of messages exceeds ``threshold`` we generate a summary by
    extracting the first user intent sentence and any property IDs that appear.
    The function stores the summary via ``save_conversation_summary`` and
    returns the generated text.
    """
    if len(messages) <= threshold:
        return None

    # Simple heuristic – concatenate the user messages' content
    user_texts = [m.get("content", "") for m in messages if m.get("role") == "user"]
    combined = " ".join(user_texts)

    # Extract property IDs (EV-###) for reference
    import re

    ids = list(set(re.findall(r"EV-\d+", combined)))
    # Grab a rough intent – look for buy/rent/invest words
    intent_match = re.search(r"\b(buy|rent|invest|investment)\b", combined, re.IGNORECASE)
    intent = intent_match.group(1).lower() if intent_match else None

    summary_parts = []
    if intent:
        summary_parts.append(f"Customer intent appears to be '{intent}'.")
    if ids:
        summary_parts.append(f"Property IDs mentioned: {', '.join(ids)}.")
    summary = " ".join(summary_parts) or "Conversation summarised."

    save_conversation_summary(
        conversation_id=conversation_id,
        customer_id=customer_id,
        summary=summary,
        intent=intent,
        unresolved=None,
        properties_discussed=ids,
        db_path=db_path,
    )
    return summary


def get_memory_context_for_agent(
    customer_id: str, conversation_id: Optional[str] = None, db_path: Optional[str] = None
) -> str:
    """Return a short natural‑language paragraph describing known preferences.

    The string can be injected into the LangGraph system prompt.
    """
    mem = get_customer_memory(customer_id, db_path)
    if not mem:
        return ""
    prefs = mem.preferences
    fragments = []
    if "buy_rent_intent" in prefs:
        fragments.append(f"wants to {prefs['buy_rent_intent']}")
    if "property_type" in prefs:
        fragments.append(f"looking for a {prefs['property_type']}")
    if "preferred_locations" in prefs:
        locs = ", ".join(prefs["preferred_locations"])
        fragments.append(f"in {locs}")
    if "bedrooms" in prefs:
        fragments.append(f"with {prefs['bedrooms']} bedroom(s)")
    if "budget_min" in prefs or "budget_max" in prefs:
        min_b = prefs.get("budget_min")
        max_b = prefs.get("budget_max")
        if min_b and max_b:
            fragments.append(f"budget between AED {min_b:,} and AED {max_b:,}")
        elif max_b:
            fragments.append(f"budget up to AED {max_b:,}")
        elif min_b:
            fragments.append(f"budget at least AED {min_b:,}")
    if "requirements" in prefs and prefs["requirements"]:
        reqs = ", ".join(prefs["requirements"])
        fragments.append(f"requirements include {reqs}")
    if not fragments:
        return ""
    return "Customer " + ", ".join(fragments) + "."
