"""
workflows.py — EstateVoice AI Phase 11

FastAPI router for workflow management:
- GET  /workflows              — list workflows (optional status/customer_id filters)
- GET  /workflows/{workflow_id} — get a single workflow
- POST /workflows              — create a new workflow
- POST /workflows/{workflow_id}/cancel — cancel a pending workflow
- POST /workflows/{workflow_id}/retry  — retry a failed workflow
"""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.config import get_settings
from app.models.workflow import (
    WorkflowCreate,
    WorkflowRecord,
    WorkflowStatus,
)
from app.services.security import verify_admin_access
from app.services.workflow_service import (
    cancel_workflow,
    create_workflow,
    get_workflow_by_id,
    init_workflow_db,
    list_workflows,
    retry_workflow,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/workflows",
    tags=["Workflows"],
    dependencies=[Depends(verify_admin_access)],
)


def _db_path() -> str:
    settings = get_settings()
    return getattr(settings, "workflow_db_path", "data/workflows.db")


@router.get(
    "",
    response_model=List[WorkflowRecord],
    summary="List Workflows",
    description="Lists all workflows, optionally filtered by status or customer_id.",
)
async def list_all_workflows(
    status_filter: Optional[str] = Query(None, alias="status"),
    customer_id: Optional[str] = Query(None),
) -> List[WorkflowRecord]:
    db = _db_path()
    init_workflow_db(db)
    ws = None
    if status_filter:
        try:
            ws = WorkflowStatus(status_filter)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status: '{status_filter}'. Valid: {[s.value for s in WorkflowStatus]}",
            )
    return list_workflows(status=ws, customer_id=customer_id, db_path=db)


@router.get(
    "/{workflow_id}",
    response_model=WorkflowRecord,
    summary="Get Workflow",
    description="Retrieves a workflow by its unique ID.",
)
async def get_workflow(workflow_id: str) -> WorkflowRecord:
    db = _db_path()
    init_workflow_db(db)
    wf = get_workflow_by_id(workflow_id.strip(), db)
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow '{workflow_id}' not found.",
        )
    return wf


@router.post(
    "",
    response_model=WorkflowRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Create Workflow",
    description="Creates a new workflow task.",
)
async def create_new_workflow(payload: WorkflowCreate) -> WorkflowRecord:
    db = _db_path()
    init_workflow_db(db)
    try:
        wf = create_workflow(payload, db)
        return wf
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception(f"Error creating workflow: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create workflow: {str(exc)}",
        )


@router.post(
    "/{workflow_id}/cancel",
    response_model=WorkflowRecord,
    summary="Cancel Workflow",
    description="Cancels a pending workflow.",
)
async def cancel_existing_workflow(workflow_id: str) -> WorkflowRecord:
    db = _db_path()
    init_workflow_db(db)
    wf = cancel_workflow(workflow_id.strip(), db)
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow '{workflow_id}' not found.",
        )
    if wf.status != WorkflowStatus.cancelled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Workflow '{workflow_id}' could not be cancelled (current status: {wf.status.value}).",
        )
    return wf


@router.post(
    "/{workflow_id}/retry",
    response_model=WorkflowRecord,
    summary="Retry Workflow",
    description="Resets a failed workflow to pending for re-execution.",
)
async def retry_failed_workflow(workflow_id: str) -> WorkflowRecord:
    db = _db_path()
    init_workflow_db(db)
    wf = retry_workflow(workflow_id.strip(), db)
    if not wf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow '{workflow_id}' not found.",
        )
    if wf.status != WorkflowStatus.pending:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Workflow '{workflow_id}' could not be retried (current status: {wf.status.value}).",
        )
    return wf
