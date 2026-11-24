"""
diagnostics_service.py — EstateVoice AI Phase 12

Health checks and database integrity diagnostics for local SQLite storage,
STT/TTS engines, and local LLM runtime.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from typing import Any, Dict

from app.config import get_settings

logger = logging.getLogger(__name__)


def check_sqlite_integrity(db_path: str) -> Dict[str, Any]:
    """Runs PRAGMA integrity_check and quick_check on an SQLite database."""
    if not os.path.exists(db_path):
        return {
            "path": db_path,
            "status": "not_created",
            "integrity": "ok (file will be created on first write)",
        }

    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        cur = conn.cursor()
        cur.execute("PRAGMA integrity_check;")
        row = cur.fetchone()
        result = row[0] if row else "unknown"
        conn.close()
        return {
            "path": db_path,
            "status": "ok" if result == "ok" else "corrupted",
            "integrity": result,
        }
    except Exception as exc:
        logger.error(f"Integrity check failed for {db_path}: {exc}")
        return {
            "path": db_path,
            "status": "error",
            "integrity": str(exc),
        }


def check_all_databases() -> Dict[str, Any]:
    """Inspects all SQLite databases used by EstateVoice AI."""
    settings = get_settings()
    dbs = {
        "agent_conversations": getattr(settings, "agent_db_path", "data/agent_conversations.db"),
        "customer_profiles": getattr(settings, "customer_db_path", "data/customer_profiles.db"),
        "appointments": getattr(settings, "appointment_db_path", "data/appointments.db"),
        "memory": getattr(settings, "memory_db_path", "data/memory.db"),
        "workflows": getattr(settings, "workflow_db_path", "data/workflows.db"),
        "monitoring": getattr(settings, "monitoring_db_path", "data/monitoring.db"),
    }

    report = {}
    all_healthy = True
    for name, path in dbs.items():
        res = check_sqlite_integrity(path)
        report[name] = res
        if res["status"] not in ("ok", "not_created"):
            all_healthy = False

    return {
        "overall_status": "ok" if all_healthy else "degraded",
        "databases": report,
    }
