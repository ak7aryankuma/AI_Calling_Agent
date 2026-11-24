"""
Property API router — EstateVoice AI Phase 2.

Endpoints:
    GET /properties                    — list / filter properties
    GET /properties/locations          — unique locations
    GET /properties/types              — unique property types
    GET /properties/{property_id}      — single property detail
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.models.property import (
    AvailabilityStatus,
    PropertyFilter,
    PropertyListResponse,
    PropertyDetailResponse,
    LocationsResponse,
    PropertyType,
    TransactionType,
    TypesResponse,
)
from app.services.property_service import (
    get_property_by_id,
    get_unique_locations,
    get_unique_property_types,
    search_properties,
)

router = APIRouter(prefix="/properties", tags=["Properties"])


# ---------------------------------------------------------------------------
# Static sub-routes MUST be defined before /{property_id} to avoid
# FastAPI interpreting "locations" and "types" as a path parameter.
# ---------------------------------------------------------------------------

@router.get("/locations", response_model=LocationsResponse, summary="List unique locations")
def list_locations():
    """Return all unique community / district names present in the dataset."""
    return LocationsResponse(locations=get_unique_locations())


@router.get("/types", response_model=TypesResponse, summary="List unique property types")
def list_types():
    """Return all unique property types present in the dataset."""
    return TypesResponse(types=get_unique_property_types())


# ---------------------------------------------------------------------------
# Property list / search
# ---------------------------------------------------------------------------

@router.get("", response_model=PropertyListResponse, summary="Search properties")
def list_properties(
    location: Optional[str] = Query(None, description="Filter by location (partial match)"),
    min_price: Optional[float] = Query(None, gt=0, description="Minimum price in AED"),
    max_price: Optional[float] = Query(None, gt=0, description="Maximum price in AED"),
    transaction_type: Optional[TransactionType] = Query(None, description="buy or rent"),
    property_type: Optional[PropertyType] = Query(None, description="apartment, villa, etc."),
    bedrooms: Optional[int] = Query(None, ge=0, description="Exact bedroom count (0 = studio)"),
    furnished: Optional[bool] = Query(None, description="true or false"),
    availability_status: Optional[AvailabilityStatus] = Query(None, description="available, rented, sold, under_offer"),
):
    """
    Return a list of properties matching the supplied filters.

    All query parameters are optional and can be combined freely.

    **Example:** `GET /properties?transaction_type=rent&bedrooms=2&furnished=true&location=marina`
    """
    filters = PropertyFilter(
        location=location,
        min_price=min_price,
        max_price=max_price,
        transaction_type=transaction_type,
        property_type=property_type,
        bedrooms=bedrooms,
        furnished=furnished,
        availability_status=availability_status,
    )
    results = search_properties(filters)
    return PropertyListResponse(total=len(results), properties=results)


# ---------------------------------------------------------------------------
# Single property detail
# ---------------------------------------------------------------------------

@router.get("/{property_id}", response_model=PropertyDetailResponse, summary="Get property by ID")
def get_property(property_id: str):
    """
    Return the full detail of a single property by its ID.

    Returns **404** if the property does not exist.
    """
    prop = get_property_by_id(property_id.upper())
    if prop is None:
        raise HTTPException(
            status_code=404,
            detail=f"Property '{property_id}' not found.",
        )
    return PropertyDetailResponse(property=prop)
