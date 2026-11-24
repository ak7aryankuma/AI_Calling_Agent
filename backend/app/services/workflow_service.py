import json
import logging
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

logger = logging.getLogger(__name__)

from app.models.workflow import (
    WorkflowCreate,
    WorkflowRecord,
    WorkflowStatus,
    WorkflowTrigger,
    WorkflowAction,
    WorkflowHistoryEntry,
)

# Helper to get DB connection
def _get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    return conn

def init_workflow_db(db_path: Optional[str] = None) -> None:
    """Create tables if they don't exist."""
    if db_path is None:
        from app.config import get_settings
        db_path = getattr(get_settings(), "workflow_db_path", "data/workflows.db")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with _get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS workflows (
                workflow_id TEXT PRIMARY KEY,
                customer_id TEXT,
                trigger TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                action TEXT NOT NULL,
                payload TEXT NOT NULL,
                scheduled_at TEXT NOT NULL,
                retry_count INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 3,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS workflow_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                execution_time TEXT NOT NULL,
                result TEXT NOT NULL,
                success INTEGER NOT NULL,
                FOREIGN KEY (workflow_id) REFERENCES workflows(workflow_id)
            );
            """
        )
        conn.commit()

def _serialize(payload: Dict[str, Any]) -> str:
    return json.dumps(payload)

def _deserialize(payload_str: str) -> Dict[str, Any]:
    return json.loads(payload_str)

def _row_to_record(row: sqlite3.Row) -> WorkflowRecord:
    return WorkflowRecord(
        workflow_id=row["workflow_id"],
        customer_id=row["customer_id"],
        trigger=WorkflowTrigger(row["trigger"]),
        status=WorkflowStatus(row["status"]),
        action=WorkflowAction(row["action"]),
        payload=_deserialize(row["payload"]),
        scheduled_at=row["scheduled_at"],
        retry_count=row["retry_count"],
        max_retries=row["max_retries"],
        last_error=row["last_error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )

def create_workflow(workflow_in: WorkflowCreate, db_path: Optional[str] = None) -> WorkflowRecord:
    """Insert a new workflow, preventing duplicates of pending same (customer_id, trigger, action)."""
    if db_path is None:
        from app.config import get_settings
        db_path = getattr(get_settings(), "workflow_db_path", "data/workflows.db")
    with _get_connection(db_path) as conn:
        cur = conn.cursor()
        # Duplicate check
        if workflow_in.customer_id:
            cur.execute(
                """SELECT workflow_id FROM workflows WHERE customer_id = ? AND trigger = ? AND action = ? AND status = ?""",
                (workflow_in.customer_id, workflow_in.trigger.value, workflow_in.action.value, WorkflowStatus.pending.value),
            )
            if cur.fetchone():
                raise ValueError(
                    f"Pending workflow already exists for customer {workflow_in.customer_id}, trigger {workflow_in.trigger}, action {workflow_in.action}"
                )
        now_iso = datetime.utcnow().isoformat()
        workflow_id = str(uuid.uuid4())
        scheduled_at = workflow_in.scheduled_at or now_iso
        payload_str = _serialize(workflow_in.payload)
        cur.execute(
            """
            INSERT INTO workflows (
                workflow_id, customer_id, trigger, status, action, payload, scheduled_at,
                retry_count, max_retries, last_error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workflow_id,
                workflow_in.customer_id,
                workflow_in.trigger.value,
                WorkflowStatus.pending.value,
                workflow_in.action.value,
                payload_str,
                scheduled_at,
                0,
                3,
                None,
                now_iso,
                now_iso,
            ),
        )
        conn.commit()
        return get_workflow_by_id(workflow_id, db_path)  # type: ignore

def get_workflow_by_id(workflow_id: str, db_path: Optional[str] = None) -> Optional[WorkflowRecord]:
    if db_path is None:
        from app.config import get_settings
        db_path = getattr(get_settings(), "workflow_db_path", "data/workflows.db")
    with _get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM workflows WHERE workflow_id = ?", (workflow_id,))
        row = cur.fetchone()
        if row:
            return _row_to_record(row)
        return None

def list_workflows(
    status: Optional[WorkflowStatus] = None,
    customer_id: Optional[str] = None,
    db_path: str = "data/workflows.db",
) -> List[WorkflowRecord]:
    with _get_connection(db_path) as conn:
        cur = conn.cursor()
        query = "SELECT * FROM workflows"
        clauses = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status.value)
        if customer_id:
            clauses.append("customer_id = ?")
            params.append(customer_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        cur.execute(query, tuple(params))
        rows = cur.fetchall()
        return [_row_to_record(r) for r in rows]

def cancel_workflow(workflow_id: str, db_path: Optional[str] = None) -> Optional[WorkflowRecord]:
    if db_path is None:
        from app.config import get_settings
        db_path = getattr(get_settings(), "workflow_db_path", "data/workflows.db")
    with _get_connection(db_path) as conn:
        cur = conn.cursor()
        now_iso = datetime.utcnow().isoformat()
        cur.execute(
            """UPDATE workflows SET status = ?, updated_at = ? WHERE workflow_id = ? AND status = ?""",
            (WorkflowStatus.cancelled.value, now_iso, workflow_id, WorkflowStatus.pending.value),
        )
        conn.commit()
        return get_workflow_by_id(workflow_id, db_path)

def retry_workflow(workflow_id: str, db_path: Optional[str] = None) -> Optional[WorkflowRecord]:
    if db_path is None:
        from app.config import get_settings
        db_path = getattr(get_settings(), "workflow_db_path", "data/workflows.db")
    with _get_connection(db_path) as conn:
        cur = conn.cursor()
        now_iso = datetime.utcnow().isoformat()
        cur.execute(
            """UPDATE workflows SET status = ?, retry_count = 0, last_error = NULL, updated_at = ? WHERE workflow_id = ? AND status = ?""",
            (WorkflowStatus.pending.value, now_iso, workflow_id, WorkflowStatus.failed.value),
        )
        conn.commit()
        return get_workflow_by_id(workflow_id, db_path)

def execute_workflow(workflow_id: str, db_path: Optional[str] = None) -> WorkflowRecord:
    """Run the workflow action, update status, and log history.
    The actual action execution is delegated to `workflow_actions.execute_action`.
    """
    if db_path is None:
        from app.config import get_settings
        db_path = getattr(get_settings(), "workflow_db_path", "data/workflows.db")
    from app.services.workflow_actions import execute_action

    with _get_connection(db_path) as conn:
        cur = conn.cursor()
        # Atomically claim the workflow by updating from 'pending' to 'running'.
        # If another worker already claimed it, rowcount will be 0.
        now_iso = datetime.now(timezone.utc).isoformat()
        cur.execute(
            """UPDATE workflows SET status = ?, updated_at = ? WHERE workflow_id = ? AND status = ?""",
            (WorkflowStatus.running.value, now_iso, workflow_id, WorkflowStatus.pending.value),
        )
        if cur.rowcount == 0:
            # Workflow was already claimed, cancelled, or completed by another process/worker
            conn.commit()
            existing = get_workflow_by_id(workflow_id, db_path)
            if not existing:
                raise ValueError(f"Workflow {workflow_id} not found")
            logger.info(f"Workflow {workflow_id} already transitioned to '{existing.status.value}', skipping execution.")
            return existing

        conn.commit()
        workflow = get_workflow_by_id(workflow_id, db_path)
        if not workflow:
            raise ValueError(f"Workflow {workflow_id} not found")
        t0 = datetime.now(timezone.utc).timestamp()
        try:
            result = execute_action(workflow.action.value, workflow.payload)
            # Success path
            cur.execute(
                """UPDATE workflows SET status = ?, updated_at = ? WHERE workflow_id = ?""",
                (WorkflowStatus.completed.value, datetime.utcnow().isoformat(), workflow_id),
            )
            success = 1
        except Exception as exc:  # noqa: BLE001
            # Failure path – increment retry count
            cur.execute(
                """UPDATE workflows SET status = ?, retry_count = retry_count + 1, last_error = ?, updated_at = ? WHERE workflow_id = ?""",
                (
                    WorkflowStatus.failed.value,
                    str(exc),
                    datetime.utcnow().isoformat(),
                    workflow_id,
                ),
            )
            result = {"error": str(exc)}
            success = 0

        # Insert history entry
        cur.execute(
            """
            INSERT INTO workflow_history (workflow_id, execution_time, result, success)
            VALUES (?, ?, ?, ?)
            """,
            (
                workflow_id,
                datetime.utcnow().isoformat(),
                json.dumps(result),
                success,
            ),
        )
        conn.commit()

        # Phase 13 Observability event logging
        try:
            from app.services.observability_service import record_event
            duration_ms = (datetime.now(timezone.utc).timestamp() - t0) * 1000.0
            record_event(
                category="workflow",
                event_type="workflow_executed",
                duration_ms=duration_ms,
                status="success" if success == 1 else "error",
                payload={"workflow_id": workflow_id, "action": workflow.action.value},
                error_message=str(result.get("error")) if not success else None,
            )
        except Exception:
            pass
        return get_workflow_by_id(workflow_id, db_path)  # type: ignore

def cancel_workflows_for_cancelled_appointment(appointment_id: str, db_path: Optional[str] = None) -> None:
    """Find pending workflows whose payload contains the given appointment_id and cancel them."""
    if db_path is None:
        from app.config import get_settings
        db_path = getattr(get_settings(), "workflow_db_path", "data/workflows.db")
    with _get_connection(db_path) as conn:
        cur = conn.cursor()
        # Simple JSON LIKE search – assumes payload stored as JSON string
        pattern = f"%\"appointment_id\": \"{appointment_id}\"%"
        cur.execute(
            """SELECT workflow_id FROM workflows WHERE status = ? AND payload LIKE ?""",
            (WorkflowStatus.pending.value, pattern),
        )
        rows = cur.fetchall()
        for row in rows:
            cancel_workflow(row["workflow_id"], db_path)
        conn.commit()
