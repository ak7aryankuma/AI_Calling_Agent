"""
Property service — EstateVoice AI Phase 2.

Loads the JSON knowledge base from disk and provides filtering/search
functionality. No database is required — the JSON file is the data store
for Phase 2.
"""

import json
import re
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
# Query Normalization & Hybrid Candidate Reranking (Phase 14.7)
# ---------------------------------------------------------------------------

QUERY_SYNONYMS = {
    r"\bflat\b|\bflats\b": "apartment",
    r"\bhome\b|\bhomes\b|\bhouse\b|\bhouses\b": "villa",
    r"\bbr\b|\bbed\b|\bbeds\b": "bedroom",
    r"\bchiller free\b": "chiller included ac included",
    r"\bpet friendly\b|\bpets allowed\b": "pets allowed",
    r"\bsea view\b|\bocean view\b": "sea view marina view water view",
    r"\bprivate pool\b|\bprivate swimming pool\b": "private pool",
    r"\bmaid\b|\bmaid's room\b|\bmaids room\b": "maid room",
}


def normalize_property_query(query: str) -> str:
    """Normalizes natural language search queries with standard real estate synonyms."""
    q_norm = query.lower().strip()
    for pattern, repl in QUERY_SYNONYMS.items():
        q_norm = re.sub(pattern, repl, q_norm)
    return q_norm


def hybrid_search_properties(
    filters: PropertyFilter,
    query: Optional[str] = None,
    limit: int = 5,
) -> List[Property]:
    """
    Hybrid property search combining structured attribute filtering
    with deterministic feature/amenity scoring and exact-code matching.
    
    Order of preference in deterministic reranking:
    1. Exact Property Code Match (e.g. "EV-001")
    2. Exact Hard Filter Match
    3. Soft/Unstructured Feature Score (e.g. "sea view", "pet friendly", "private pool")
    4. Price Proximity to target budget
    5. Deterministic tie-break by property_id
    """
    # Step 1: Run structured filtering on core constraints
    candidates = search_properties(filters)

    if not query or not query.strip():
        # Default sort by price ascending, tie-break by property_id
        candidates.sort(key=lambda p: (p.price, p.property_id))
        return candidates[:limit]

    norm_q = normalize_property_query(query)
    tokens = set(re.findall(r"\w+", norm_q))

    # Extract explicit ID from query if present
    code_match = re.search(r"\bEV[\s\-]*0*(\d{1,4})\b", query, re.IGNORECASE)
    exact_code = f"EV-{int(code_match.group(1)):03d}" if code_match else None

    # Step 2: Score candidates deterministically
    scored_candidates = []
    target_price = filters.max_price or filters.min_price

    for prop in candidates:
        score = 0.0

        # Exact code match gets maximum priority
        if exact_code and prop.property_id == exact_code:
            score += 1000.0

        # Combine text fields for feature & keyword scoring
        features_str = " ".join(prop.property_features).lower()
        amenities_str = " ".join(getattr(prop, "amenities", []) or []).lower()
        desc_str = (prop.description or "").lower()
        title_str = prop.title.lower()
        loc_str = prop.location.lower()
        all_text = f"{title_str} {loc_str} {features_str} {amenities_str} {desc_str}"

        # Soft feature matches
        for token in tokens:
            if token in ("and", "or", "in", "for", "with", "the", "a", "an", "dubai"):
                continue
            if token in all_text:
                score += 5.0
            if token in features_str or token in amenities_str:
                score += 10.0  # Higher weight for explicit feature tags

        # Special phrases
        if "sea view" in norm_q and ("sea view" in all_text or "water view" in all_text or "marina view" in all_text):
            score += 20.0
        if "pet friendly" in norm_q and "pet" in all_text:
            score += 20.0
        if "maid" in norm_q and "maid" in all_text:
            score += 20.0
        if "private pool" in norm_q and "private pool" in all_text:
            score += 20.0
        if "chiller free" in norm_q and "chiller" in all_text:
            score += 20.0

        # Proximity penalty if target price specified
        price_dist = 0.0
        if target_price:
            price_dist = abs(prop.price - target_price)

        scored_candidates.append((score, -price_dist, prop.property_id, prop))

    # Step 3: Deterministic sort: highest score first, closest price, tie-break by property_id
    scored_candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return [item[3] for item in scored_candidates[:limit]]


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
