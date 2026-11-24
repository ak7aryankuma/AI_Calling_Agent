"""
Property service — EstateVoice AI Phase 2.

Loads the JSON knowledge base from disk and provides filtering/search
functionality. No database is required — the JSON file is the data store
for Phase 2.
"""

import json
from pathlib import Path
from typing import List, Optional

from app.models.property import Property, PropertyFilter


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _resolve_data_path() -> Path:
    """
    Locate properties.json relative to this file's position in the repo.

    Layout:
        <repo_root>/
            backend/app/services/property_service.py   ← this file
            data/properties.json                       ← target
    """
    # Walk up: services/ -> app/ -> backend/ -> repo root
    here = Path(__file__).resolve()
    repo_root = here.parents[3]  # 3 levels up from services/
    return repo_root / "data" / "properties.json"


def load_properties() -> List[Property]:
    """
    Read properties.json from disk and return a validated list of Property objects.

    Raises:
        FileNotFoundError: if properties.json cannot be found.
        ValueError: if the JSON structure is invalid.
    """
    data_path = _resolve_data_path()

    if not data_path.exists():
        raise FileNotFoundError(
            f"Property dataset not found at: {data_path}. "
            "Ensure data/properties.json exists in the repository root."
        )

    with data_path.open(encoding="utf-8") as fh:
        raw = json.load(fh)

    records = raw.get("properties", [])
    return [Property.model_validate(record) for record in records]


# ---------------------------------------------------------------------------
# In-memory "database" (simple module-level cache for Phase 2)
# ---------------------------------------------------------------------------

_properties_cache: Optional[List[Property]] = None


def get_all_properties() -> List[Property]:
    """Return cached properties, loading from disk on first call."""
    global _properties_cache
    if _properties_cache is None:
        _properties_cache = load_properties()
    return _properties_cache


def reset_cache() -> None:
    """Force a reload on the next call to get_all_properties (useful in tests)."""
    global _properties_cache
    _properties_cache = None


# ---------------------------------------------------------------------------
# Search / filtering
# ---------------------------------------------------------------------------

def search_properties(filters: PropertyFilter) -> List[Property]:
    """
    Return properties matching all supplied filters.

    All filters are optional and combinable. String comparisons are
    case-insensitive. Unset filters (None) are ignored.

    Args:
        filters: A PropertyFilter instance describing the desired criteria.

    Returns:
        A list of matching Property objects (may be empty).
    """
    results = get_all_properties()

    # Location — partial, case-insensitive match
    if filters.location is not None:
        needle = filters.location.strip().lower()
        results = [p for p in results if needle in p.location.lower()]

    # Transaction type (buy / rent)
    if filters.transaction_type is not None:
        results = [p for p in results if p.transaction_type == filters.transaction_type]

    # Property type (apartment / villa / …)
    if filters.property_type is not None:
        results = [p for p in results if p.property_type == filters.property_type]

    # Price range
    if filters.min_price is not None:
        results = [p for p in results if p.price >= filters.min_price]
    if filters.max_price is not None:
        results = [p for p in results if p.price <= filters.max_price]

    # Bedrooms — exact match
    if filters.bedrooms is not None:
        results = [p for p in results if p.bedrooms == filters.bedrooms]

    # Furnished
    if filters.furnished is not None:
        results = [p for p in results if p.furnished == filters.furnished]

    # Availability status
    if filters.availability_status is not None:
        results = [p for p in results if p.availability_status == filters.availability_status]

    # Deduplicate results by property_id to prevent duplicate listings
    seen_ids = set()
    deduped: List[Property] = []
    for p in results:
        if p.property_id not in seen_ids:
            seen_ids.add(p.property_id)
            deduped.append(p)

    return deduped


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def get_property_by_id(property_id: str) -> Optional[Property]:
    """Return a single property by its ID, or None if not found."""
    for prop in get_all_properties():
        if prop.property_id == property_id:
            return prop
    return None


def get_unique_locations() -> List[str]:
    """Return a sorted list of unique location names."""
    return sorted({p.location for p in get_all_properties()})


def get_unique_property_types() -> List[str]:
    """Return a sorted list of unique property type strings."""
    return sorted({p.property_type for p in get_all_properties()})
