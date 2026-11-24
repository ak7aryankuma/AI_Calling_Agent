"""
Property Pydantic models — EstateVoice AI Phase 2.

Validates and serialises property records loaded from properties.json.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class PropertyType(str, Enum):
    apartment = "apartment"
    villa = "villa"
    townhouse = "townhouse"
    penthouse = "penthouse"
    studio = "studio"


class TransactionType(str, Enum):
    buy = "buy"
    rent = "rent"


class AvailabilityStatus(str, Enum):
    available = "available"
    rented = "rented"
    sold = "sold"
    under_offer = "under_offer"


# ---------------------------------------------------------------------------
# Property model
# ---------------------------------------------------------------------------

class Property(BaseModel):
    """
    Represents a single real estate property listing.

    All prices are in AED (UAE Dirhams).
    All sizes are in square feet.
    This model is for fictional demonstration data only.
    """

    property_id: str = Field(..., description="Unique property identifier (e.g. EV-001)")
    title: str = Field(..., min_length=5, max_length=200, description="Short listing title")
    description: str = Field(..., min_length=10, description="Detailed property description")
    location: str = Field(..., min_length=2, description="Community or district name")
    property_type: PropertyType = Field(..., description="Type of property")
    transaction_type: TransactionType = Field(..., description="buy or rent")
    price: float = Field(..., gt=0, description="Price in AED — must be positive")
    currency: str = Field(default="AED", description="Currency code")
    bedrooms: int = Field(..., ge=0, le=20, description="Number of bedrooms (0 = studio)")
    bathrooms: int = Field(..., ge=1, le=20, description="Number of bathrooms")
    size_sqft: float = Field(..., gt=0, description="Property size in square feet")
    furnished: bool = Field(..., description="True if the property is furnished")
    parking: int = Field(..., ge=0, description="Number of parking spaces")
    amenities: List[str] = Field(default_factory=list, description="List of amenity names")
    availability_status: AvailabilityStatus = Field(..., description="Current availability")
    viewing_hours: str = Field(..., description="When viewings are available")
    property_features: List[str] = Field(default_factory=list, description="Highlight features")

    @field_validator("property_id")
    @classmethod
    def validate_property_id(cls, v: str) -> str:
        """Ensure IDs follow the EV-NNN format."""
        if not v.startswith("EV-"):
            raise ValueError("property_id must start with 'EV-'")
        return v

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str) -> str:
        allowed = {"AED", "USD", "GBP", "EUR"}
        if v.upper() not in allowed:
            raise ValueError(f"currency must be one of {allowed}")
        return v.upper()

    @field_validator("bedrooms")
    @classmethod
    def studio_has_zero_bedrooms(cls, v: int) -> int:
        """Studios are stored with 0 bedrooms — just ensure non-negative."""
        if v < 0:
            raise ValueError("bedrooms cannot be negative")
        return v

    model_config = {"use_enum_values": True}


# ---------------------------------------------------------------------------
# Filter / search schema
# ---------------------------------------------------------------------------

class PropertyFilter(BaseModel):
    """Optional filters for the property search endpoint."""

    location: Optional[str] = Field(None, description="Partial or full location name (case-insensitive)")
    min_price: Optional[float] = Field(None, gt=0, description="Minimum price in AED")
    max_price: Optional[float] = Field(None, gt=0, description="Maximum price in AED")
    transaction_type: Optional[TransactionType] = None
    property_type: Optional[PropertyType] = None
    bedrooms: Optional[int] = Field(None, ge=0, description="Exact bedroom count (0 = studio)")
    furnished: Optional[bool] = None
    availability_status: Optional[AvailabilityStatus] = None


# ---------------------------------------------------------------------------
# API response wrappers
# ---------------------------------------------------------------------------

class PropertyListResponse(BaseModel):
    """Paginated list of properties returned by GET /properties."""

    total: int = Field(..., description="Total number of matching properties")
    properties: List[Property]


class PropertyDetailResponse(BaseModel):
    """Single property detail returned by GET /properties/{property_id}."""

    property: Property


class LocationsResponse(BaseModel):
    """Unique locations returned by GET /properties/locations."""

    locations: List[str]


class TypesResponse(BaseModel):
    """Unique property types returned by GET /properties/types."""

    types: List[str]
