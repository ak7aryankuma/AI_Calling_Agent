"""
customers_memory.py — EstateVoice AI Phase 11

FastAPI router for customer long-term memory management:
- GET   /customers/{customer_id}/memory: Retrieve persistent memory
- PATCH /customers/{customer_id}/memory: Update/merge persistent memory
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status

from app.models.memory import CustomerMemory, CustomerMemoryUpdate
from app.services.memory_service import (
    get_customer_memory,
    init_memory_db,
    update_customer_memory,
)
from app.services.security import verify_customer_access

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/customers", tags=["Customer Memory"])


@router.get(
    "/{customer_id}/memory",
    response_model=CustomerMemory,
    summary="Get Customer Long-Term Memory",
    description="Retrieves the persistent cross-conversation memory for a customer.",
    dependencies=[Depends(verify_customer_access)],
)
async def read_customer_memory(customer_id: str) -> CustomerMemory:
    cid = customer_id.strip()
    if not cid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="customer_id cannot be empty.",
        )
    init_memory_db()
    mem = get_customer_memory(cid)
    if not mem:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer memory not found for customer '{cid}'.",
        )
    return mem


@router.patch(
    "/{customer_id}/memory",
    response_model=CustomerMemory,
    summary="Update Customer Long-Term Memory",
    description="Updates or merges preferences into the customer's persistent memory.",
    dependencies=[Depends(verify_customer_access)],
)
async def patch_customer_memory(
    customer_id: str,
    payload: CustomerMemoryUpdate,
) -> CustomerMemory:
    cid = customer_id.strip()
    if not cid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="customer_id cannot be empty.",
        )
    init_memory_db()
    update_dict = payload.model_dump(exclude_unset=True)
    if not update_dict or not update_dict.get("preferences"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No preference updates provided.",
        )
    mem = update_customer_memory(cid, update_dict)
    return mem
