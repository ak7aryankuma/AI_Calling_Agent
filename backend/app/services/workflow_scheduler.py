"""
workflow_scheduler.py — EstateVoice AI Phase 11

Lightweight persistent background scheduler that polls for due workflows
and executes them. Runs as a daemon thread inside the FastAPI process.
Tasks survive application restart because they are stored in SQLite.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.config import get_settings
from app.models.workflow import WorkflowStatus
from app.services.workflow_service import (
    execute_workflow,
    get_workflow_by_id,
    init_workflow_db,
    list_workflows,
)

logger = logging.getLogger(__name__)


class WorkflowScheduler:
    """Background scheduler that polls for and executes due workflows."""

    def __init__(
        self,
        polling_interval: Optional[int] = None,
        db_path: Optional[str] = None,
    ):
        settings = get_settings()
        self.polling_interval = polling_interval or getattr(settings, "workflow_polling_interval", 60)
        self.db_path = db_path or getattr(settings, "workflow_db_path", "data/workflows.db")
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self) -> None:
        """Launch the background polling thread and perform startup crash recovery."""
        if self._running:
            logger.warning("WorkflowScheduler is already running.")
            return

        init_workflow_db(self.db_path)
        # Recover workflows left in 'running' state after application crash
        self.recover_crashed_workflows()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="workflow-scheduler")
        self._thread.start()
        self._running = True
        logger.info(
            f"WorkflowScheduler started (polling every {self.polling_interval}s, db={self.db_path})"
        )

    def recover_crashed_workflows(self, lease_duration_seconds: int = 300) -> int:
        """Finds workflows left in 'running' status that haven't been updated within the lease
        duration (e.g. from an unclean shutdown/crash) and resets them to 'pending'.

        Workflows updated within lease_duration_seconds are treated as actively running by another
        worker and are NOT reset, preventing multi-worker task interference.
        Passing lease_duration_seconds=0 forces recovery of all running tasks.
        """
        import sqlite3
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        recovered = 0
        try:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            if lease_duration_seconds > 0:
                cutoff_dt = now_dt - timedelta(seconds=lease_duration_seconds)
                cutoff_iso = cutoff_dt.isoformat()
                cur = conn.execute(
                    """UPDATE workflows
                       SET status = ?, last_error = 'Recovered from lease timeout / crashed worker', updated_at = ?
                       WHERE status = ? AND (updated_at <= ? OR updated_at IS NULL OR updated_at = '')""",
                    (WorkflowStatus.pending.value, now_iso, WorkflowStatus.running.value, cutoff_iso),
                )
            else:
                cur = conn.execute(
                    """UPDATE workflows
                       SET status = ?, last_error = 'Recovered from unclean shutdown/crash', updated_at = ?
                       WHERE status = ?""",
                    (WorkflowStatus.pending.value, now_iso, WorkflowStatus.running.value),
                )
            recovered = cur.rowcount
            conn.commit()
            conn.close()
            if recovered > 0:
                logger.warning(
                    f"WorkflowScheduler recovered {recovered} abandoned 'running' workflow(s) to 'pending' "
                    f"(lease_timeout={lease_duration_seconds}s)."
                )
        except Exception:
            logger.exception("Failed to recover crashed workflows")
        return recovered

    def stop(self) -> None:
        """Signal the polling thread to stop and wait for it."""
        if not self._running:
            return
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
        self._running = False
        logger.info("WorkflowScheduler stopped.")

    @property
    def is_running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    def _poll_loop(self) -> None:
        """Main polling loop — runs in a daemon thread."""
        logger.info("WorkflowScheduler poll loop started.")
        while not self._stop_event.is_set():
            try:
                self._execute_due_workflows()
            except Exception:
                logger.exception("Error in scheduler poll loop")
            # Wait for the polling interval or until stop is signalled
            self._stop_event.wait(timeout=self.polling_interval)
        logger.info("WorkflowScheduler poll loop exiting.")

    def _execute_due_workflows(self) -> int:
        """Find and execute all workflows that are pending and due.

        Returns the number of workflows processed.
        """
        import sqlite3
        import json

        now_iso = datetime.now(timezone.utc).isoformat()
        processed = 0

        try:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row

            # Find all pending workflows that are scheduled at or before now
            cur = conn.execute(
                """SELECT workflow_id, retry_count, max_retries
                   FROM workflows
                   WHERE status = ? AND scheduled_at <= ?
                   ORDER BY scheduled_at ASC""",
                (WorkflowStatus.pending.value, now_iso),
            )
            due_workflows = cur.fetchall()
            conn.close()
        except Exception:
            logger.exception("Failed to query due workflows")
            return 0

        for row in due_workflows:
            wf_id = row["workflow_id"]
            retry_count = row["retry_count"]
            max_retries = row["max_retries"]

            try:
                result = execute_workflow(wf_id, self.db_path)
                processed += 1

                if result.status == WorkflowStatus.failed:
                    # Check if we should retry
                    if result.retry_count < max_retries:
                        # Reschedule with exponential backoff
                        backoff_seconds = min(300, 30 * (2 ** result.retry_count))
                        new_scheduled = (
                            datetime.now(timezone.utc) + timedelta(seconds=backoff_seconds)
                        ).isoformat()

                        conn = sqlite3.connect(self.db_path, check_same_thread=False)
                        conn.execute(
                            """UPDATE workflows
                               SET status = ?, scheduled_at = ?, updated_at = ?
                               WHERE workflow_id = ?""",
                            (
                                WorkflowStatus.pending.value,
                                new_scheduled,
                                datetime.now(timezone.utc).isoformat(),
                                wf_id,
                            ),
                        )
                        conn.commit()
                        conn.close()
                        logger.info(
                            f"Workflow {wf_id} failed (attempt {result.retry_count}/{max_retries}), "
                            f"rescheduled in {backoff_seconds}s"
                        )
                    else:
                        logger.warning(
                            f"Workflow {wf_id} failed and exhausted all {max_retries} retries."
                        )
                else:
                    logger.info(f"Workflow {wf_id} completed successfully.")

            except Exception:
                logger.exception(f"Failed to execute workflow {wf_id}")

        if processed:
            logger.info(f"Scheduler processed {processed} workflow(s).")

        return processed


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_scheduler_instance: Optional[WorkflowScheduler] = None


def get_workflow_scheduler() -> WorkflowScheduler:
    """Return the singleton WorkflowScheduler instance."""
    global _scheduler_instance
    if _scheduler_instance is None:
        _scheduler_instance = WorkflowScheduler()
    return _scheduler_instance
