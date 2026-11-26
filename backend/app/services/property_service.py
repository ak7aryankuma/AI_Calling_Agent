"""
Property service — EstateVoice AI Phase 2.

Loads the JSON knowledge base from disk and provides filtering/search
functionality. No database is required — the JSON file is the data store
for Phase 2.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models.property import Property, PropertyFilter


def _enum_lower(val: Any) -> str:
    """Safely extract string value from an Enum (Python 3.12+) or raw string, lowercased."""
    raw = val.value if hasattr(val, "value") else val
    return str(raw or "").strip().lower()


def _read_prop_field(prop: Any, field: str, default: Any = None) -> Any:
    """Read a property attribute uniformly from a Property model or dictionary."""
    if isinstance(prop, dict):
        return prop.get(field, default)
    return getattr(prop, field, default)


def matches_property_constraints(prop: Any, constraints: Dict[str, Any]) -> bool:
    """
    Deterministically verifies whether a single property (Property model or dict)
    satisfies every explicit structured constraint in `constraints`.
    """
    if not constraints:
        return True

    # Location — case-insensitive partial match
    loc_val = constraints.get("location")
    if loc_val is not None and _enum_lower(loc_val):
        needle = _enum_lower(loc_val)
        prop_loc = _enum_lower(_read_prop_field(prop, "location", ""))
        if needle not in prop_loc:
            return False

    # Transaction type (buy / rent)
    ttype_val = constraints.get("transaction_type")
    if ttype_val is not None and _enum_lower(ttype_val):
        prop_ttype = _enum_lower(_read_prop_field(prop, "transaction_type", ""))
        if prop_ttype != _enum_lower(ttype_val):
            return False

    # Property type (apartment / villa / townhouse / penthouse / studio)
    ptype_val = constraints.get("property_type")
    if ptype_val is not None and _enum_lower(ptype_val):
        prop_ptype = _enum_lower(_read_prop_field(prop, "property_type", ""))
        if prop_ptype != _enum_lower(ptype_val):
            return False

    # Bedrooms — exact integer match (0 for studio)
    beds_val = constraints.get("bedrooms")
    if beds_val is not None:
        try:
            target_beds = int(beds_val)
            prop_beds = int(_read_prop_field(prop, "bedrooms"))
            if prop_beds != target_beds:
                return False
        except (ValueError, TypeError):
            return False

    # Bathrooms — exact integer match if specified
    baths_val = constraints.get("bathrooms")
    if baths_val is not None:
        try:
            target_baths = int(baths_val)
            prop_baths = int(_read_prop_field(prop, "bathrooms"))
            if prop_baths != target_baths:
                return False
        except (ValueError, TypeError):
            return False

    # Price bounds
    min_p = constraints.get("min_price")
    if min_p is not None:
        try:
            if float(_read_prop_field(prop, "price", 0)) < float(min_p):
                return False
        except (ValueError, TypeError):
            return False

    max_p = constraints.get("max_price")
    if max_p is not None:
        try:
            if float(_read_prop_field(prop, "price", 0)) > float(max_p):
                return False
        except (ValueError, TypeError):
            return False

    # Furnished — strict boolean match
    furn_val = constraints.get("furnished")
    if furn_val is not None:
        if isinstance(furn_val, bool):
            target_furn = furn_val
        elif str(furn_val).strip().lower() in ("true", "yes", "1"):
            target_furn = True
        elif str(furn_val).strip().lower() in ("false", "no", "0"):
            target_furn = False
        else:
            target_furn = None
        if target_furn is not None and bool(_read_prop_field(prop, "furnished")) is not target_furn:
            return False

    # Availability status
    avail_val = constraints.get("availability_status")
    if avail_val is not None and _enum_lower(avail_val):
        prop_avail = _enum_lower(_read_prop_field(prop, "availability_status", ""))
        if prop_avail != _enum_lower(avail_val):
            return False

    return True


def filter_properties_by_constraints(
    properties: List[Any],
    constraints: Dict[str, Any],
) -> List[Any]:
    """
    Applies `matches_property_constraints` deterministically and deduplicates by property_id.
    """
    seen_ids = set()
    filtered: List[Any] = []
    for prop in properties or []:
        if not matches_property_constraints(prop, constraints):
            continue
        pid = _read_prop_field(prop, "property_id")
        if pid and pid in seen_ids:
            continue
        if pid:
            seen_ids.add(pid)
        filtered.append(prop)
    return filtered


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
    constraints = filters.model_dump(exclude_none=True)
    return filter_properties_by_constraints(results, constraints)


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
