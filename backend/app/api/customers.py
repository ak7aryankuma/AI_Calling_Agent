"""
customers.py — EstateVoice AI Phase 7

FastAPI router for customer profile management and privacy compliance:
- POST /customers: Create a persistent customer profile (prevents duplicates).
- GET /customers/{customer_id}: Retrieve customer profile by ID.
- PATCH /customers/{customer_id}: Update customer profile attributes and recalculate lead score.
- DELETE /customers/{customer_id}: Anonymize customer profile upon consent withdrawal (GDPR / UAE Data Privacy).
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.models.customer import (
    CustomerAnonymizeResponse,
    CustomerCreate,
    CustomerProfile,
    CustomerUpdate,
)
from app.services.customer_service import (
    anonymize_customer,
    create_customer,
    get_customer_by_conversation_id,
    get_customer_by_id,
    update_customer,
)
from app.services.security import verify_customer_access

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/customers", tags=["Customers"])


@router.post(
    "",
    response_model=CustomerProfile,
    status_code=status.HTTP_201_CREATED,
    summary="Create Customer Profile",
    description="Creates a new customer profile or updates existing if email/phone/conversation ID already exists.",
)
async def create_customer_profile(payload: CustomerCreate) -> CustomerProfile:
    try:
        profile = create_customer(payload)
        return profile
    except Exception as exc:
        logger.exception(f"Error creating customer: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create customer profile: {str(exc)}",
        )


@router.get(
    "/{customer_id}",
    response_model=CustomerProfile,
    summary="Get Customer Profile",
    description="Retrieves a customer profile by its unique customer_id (e.g. CUST-1234ABCD).",
    dependencies=[Depends(verify_customer_access)],
)
async def get_customer(customer_id: str) -> CustomerProfile:
    clean_id = (customer_id or "").strip()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="customer_id cannot be empty.",
        )

    profile = get_customer_by_id(clean_id)
    if not profile:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer with ID '{clean_id}' was not found.",
        )
    return profile


@router.patch(
    "/{customer_id}",
    response_model=CustomerProfile,
    summary="Update Customer Profile",
    description="Updates existing customer profile fields and automatically recalculates the lead score.",
    dependencies=[Depends(verify_customer_access)],
)
async def update_customer_profile(
    customer_id: str,
    payload: CustomerUpdate,
) -> CustomerProfile:
    clean_id = (customer_id or "").strip()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="customer_id cannot be empty.",
        )

    updated = update_customer(clean_id, payload)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer with ID '{clean_id}' was not found.",
        )
    return updated


@router.delete(
    "/{customer_id}",
    response_model=CustomerAnonymizeResponse,
    summary="Anonymize Customer Profile",
    description="Permanently anonymizes PII and revokes consent for a customer profile in compliance with data privacy regulations.",
    dependencies=[Depends(verify_customer_access)],
)
async def delete_or_anonymize_customer(customer_id: str) -> CustomerAnonymizeResponse:
    clean_id = (customer_id or "").strip()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="customer_id cannot be empty.",
        )

    res = anonymize_customer(clean_id)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer with ID '{clean_id}' was not found.",
        )
    return res
