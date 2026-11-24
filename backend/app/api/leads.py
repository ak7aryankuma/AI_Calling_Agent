"""
leads.py — EstateVoice AI Phase 7

FastAPI router for lead qualification inspection:
- GET /leads/{customer_id}: Retrieve lead score, category, and status.
- GET /leads/{customer_id}/qualification: Retrieve transparent factor-by-factor scoring breakdown.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, status

from app.models.customer import LeadCategory, LeadResponse, LeadScoreBreakdown, LeadStatus
from app.services.customer_service import get_customer_by_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/leads", tags=["Leads"])


@router.get(
    "/{customer_id}",
    response_model=LeadResponse,
    summary="Get Lead Summary",
    description="Returns the current lead qualification status, score (0-100), and tier for a customer.",
)
async def get_lead_summary(customer_id: str) -> LeadResponse:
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

    return LeadResponse(**profile.model_dump())


@router.get(
    "/{customer_id}/qualification",
    response_model=LeadScoreBreakdown,
    summary="Get Lead Qualification Breakdown",
    description="Returns detailed scoring criteria and points awarded across all 7 evaluation factors.",
)
async def get_lead_qualification(customer_id: str) -> LeadScoreBreakdown:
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

    breakdown_data = dict(profile.lead_score_breakdown or {})
    breakdown_data["customer_id"] = profile.customer_id
    if "category" in breakdown_data and isinstance(breakdown_data["category"], str):
        breakdown_data["category"] = LeadCategory(breakdown_data["category"])

    return LeadScoreBreakdown(**breakdown_data)
