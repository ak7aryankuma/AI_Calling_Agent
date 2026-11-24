"""
Phase 2 property tests — EstateVoice AI.

Tests cover:
- Loading property data from JSON
- Pydantic model validation
- Filtering by location, price, transaction type, bedrooms, furnished
- Combined multi-filter search
- GET /properties endpoint
- GET /properties/{id} — found and not-found
- GET /properties/locations
- GET /properties/types
- Phase 1 health and root endpoints still work
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.property import Property, PropertyFilter, PropertyType, TransactionType, AvailabilityStatus
from app.services.property_service import (
    load_properties,
    search_properties,
    get_property_by_id,
    get_unique_locations,
    get_unique_property_types,
    reset_cache,
)

client = TestClient(app)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(autouse=True)
def clear_cache():
    """Reset the in-memory cache before every test for isolation."""
    reset_cache()
    yield
    reset_cache()


# ===========================================================================
# Task 1 — Data loading
# ===========================================================================

class TestDataLoading:
    def test_loads_at_least_30_properties(self):
        """The dataset must contain at least 30 fictional property records."""
        properties = load_properties()
        assert len(properties) >= 30, f"Expected ≥30 properties, got {len(properties)}"

    def test_all_records_pass_pydantic_validation(self):
        """Every record in properties.json must parse without errors."""
        properties = load_properties()
        for prop in properties:
            assert isinstance(prop, Property)

    def test_property_ids_are_unique(self):
        """property_id must be unique across all records."""
        properties = load_properties()
        ids = [p.property_id for p in properties]
        assert len(ids) == len(set(ids)), "Duplicate property_id values found"

    def test_all_prices_are_positive(self):
        """Every property price must be strictly positive."""
        for prop in load_properties():
            assert prop.price > 0, f"{prop.property_id} has non-positive price: {prop.price}"

    def test_all_sizes_are_positive(self):
        """Every property size must be strictly positive."""
        for prop in load_properties():
            assert prop.size_sqft > 0, f"{prop.property_id} has non-positive size: {prop.size_sqft}"

    def test_all_property_types_are_valid(self):
        """Every property_type must be a recognised enum value."""
        valid_types = {t.value for t in PropertyType}
        for prop in load_properties():
            assert prop.property_type in valid_types

    def test_all_transaction_types_are_valid(self):
        """Every transaction_type must be buy or rent."""
        valid_types = {t.value for t in TransactionType}
        for prop in load_properties():
            assert prop.transaction_type in valid_types

    def test_all_availability_statuses_are_valid(self):
        """Every availability_status must be a recognised enum value."""
        valid_statuses = {s.value for s in AvailabilityStatus}
        for prop in load_properties():
            assert prop.availability_status in valid_statuses

    def test_bedrooms_non_negative(self):
        """Bedrooms must be 0 (studio) or more."""
        for prop in load_properties():
            assert prop.bedrooms >= 0

    def test_bathrooms_at_least_one(self):
        """Every property must have at least one bathroom."""
        for prop in load_properties():
            assert prop.bathrooms >= 1


# ===========================================================================
# Task 2 — Pydantic model validation
# ===========================================================================

class TestPropertyModel:
    def _base_data(self) -> dict:
        return {
            "property_id": "EV-TEST",
            "title": "Test Property Title",
            "description": "A fictional test property for validation purposes.",
            "location": "Test Location",
            "property_type": "apartment",
            "transaction_type": "rent",
            "price": 100000.0,
            "currency": "AED",
            "bedrooms": 2,
            "bathrooms": 2,
            "size_sqft": 1000.0,
            "furnished": True,
            "parking": 1,
            "amenities": ["Pool", "Gym"],
            "availability_status": "available",
            "viewing_hours": "Monday to Friday, 9 AM - 5 PM",
            "property_features": ["Sea View"],
        }

    def test_valid_property_passes(self):
        prop = Property.model_validate(self._base_data())
        assert prop.property_id == "EV-TEST"

    def test_negative_price_fails(self):
        data = self._base_data()
        data["price"] = -1000
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_zero_price_fails(self):
        data = self._base_data()
        data["price"] = 0
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_negative_size_fails(self):
        data = self._base_data()
        data["size_sqft"] = -500
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_invalid_transaction_type_fails(self):
        data = self._base_data()
        data["transaction_type"] = "lease"
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_invalid_property_type_fails(self):
        data = self._base_data()
        data["property_type"] = "bungalow"
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_invalid_availability_status_fails(self):
        data = self._base_data()
        data["availability_status"] = "maybe"
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_invalid_property_id_prefix_fails(self):
        data = self._base_data()
        data["property_id"] = "PROP-001"
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_zero_bedrooms_valid_for_studio(self):
        data = self._base_data()
        data["bedrooms"] = 0
        data["property_type"] = "studio"
        prop = Property.model_validate(data)
        assert prop.bedrooms == 0

    def test_negative_bedrooms_fails(self):
        data = self._base_data()
        data["bedrooms"] = -1
        with pytest.raises(Exception):
            Property.model_validate(data)

    def test_zero_bathrooms_fails(self):
        data = self._base_data()
        data["bathrooms"] = 0
        with pytest.raises(Exception):
            Property.model_validate(data)


# ===========================================================================
# Task 3 — Search / filtering
# ===========================================================================

class TestPropertySearch:
    def test_no_filters_returns_all(self):
        """Empty filter returns all properties."""
        all_props = load_properties()
        results = search_properties(PropertyFilter())
        assert len(results) == len(all_props)

    def test_filter_by_location_case_insensitive(self):
        """Location filter must be case-insensitive."""
        results = search_properties(PropertyFilter(location="dubai marina"))
        assert len(results) > 0
        for p in results:
            assert "dubai marina" in p.location.lower()

    def test_filter_by_location_partial_match(self):
        """Partial location string should match."""
        results = search_properties(PropertyFilter(location="Marina"))
        assert len(results) > 0

    def test_filter_by_transaction_type_rent(self):
        results = search_properties(PropertyFilter(transaction_type="rent"))
        assert len(results) > 0
        for p in results:
            assert p.transaction_type == "rent"

    def test_filter_by_transaction_type_buy(self):
        results = search_properties(PropertyFilter(transaction_type="buy"))
        assert len(results) > 0
        for p in results:
            assert p.transaction_type == "buy"

    def test_filter_by_property_type_apartment(self):
        results = search_properties(PropertyFilter(property_type="apartment"))
        assert len(results) > 0
        for p in results:
            assert p.property_type == "apartment"

    def test_filter_by_property_type_villa(self):
        results = search_properties(PropertyFilter(property_type="villa"))
        assert len(results) > 0
        for p in results:
            assert p.property_type == "villa"

    def test_filter_by_max_price(self):
        max_p = 100000
        results = search_properties(PropertyFilter(max_price=max_p))
        for p in results:
            assert p.price <= max_p

    def test_filter_by_min_price(self):
        min_p = 1000000
        results = search_properties(PropertyFilter(min_price=min_p))
        for p in results:
            assert p.price >= min_p

    def test_filter_by_price_range(self):
        results = search_properties(PropertyFilter(min_price=50000, max_price=120000))
        for p in results:
            assert 50000 <= p.price <= 120000

    def test_filter_by_bedrooms(self):
        results = search_properties(PropertyFilter(bedrooms=2))
        assert len(results) > 0
        for p in results:
            assert p.bedrooms == 2

    def test_filter_by_furnished_true(self):
        results = search_properties(PropertyFilter(furnished=True))
        assert len(results) > 0
        for p in results:
            assert p.furnished is True

    def test_filter_by_furnished_false(self):
        results = search_properties(PropertyFilter(furnished=False))
        assert len(results) > 0
        for p in results:
            assert p.furnished is False

    def test_filter_by_availability_available(self):
        results = search_properties(PropertyFilter(availability_status="available"))
        for p in results:
            assert p.availability_status == "available"

    def test_combined_filter_marina_rent_2br(self):
        """Find furnished 2BR apartments for rent in Dubai Marina."""
        results = search_properties(PropertyFilter(
            location="Dubai Marina",
            transaction_type="rent",
            bedrooms=2,
            furnished=True,
        ))
        for p in results:
            assert "dubai marina" in p.location.lower()
            assert p.transaction_type == "rent"
            assert p.bedrooms == 2
            assert p.furnished is True

    def test_combined_filter_buy_villa_min_price(self):
        """Find villas for sale above AED 10M."""
        results = search_properties(PropertyFilter(
            transaction_type="buy",
            property_type="villa",
            min_price=10_000_000,
        ))
        for p in results:
            assert p.transaction_type == "buy"
            assert p.property_type == "villa"
            assert p.price >= 10_000_000

    def test_no_match_returns_empty_list(self):
        """Impossible filter combination returns an empty list, not an error."""
        results = search_properties(PropertyFilter(
            location="Nonexistent Place XYZ",
            bedrooms=15,
        ))
        assert results == []


# ===========================================================================
# Task 4 — API endpoints
# ===========================================================================

class TestPropertiesAPI:
    # -- GET /properties ------------------------------------------------------

    def test_get_all_properties_200(self):
        resp = client.get("/properties")
        assert resp.status_code == 200

    def test_get_all_properties_returns_total_field(self):
        resp = client.get("/properties")
        body = resp.json()
        assert "total" in body
        assert body["total"] >= 30

    def test_get_all_properties_returns_list(self):
        resp = client.get("/properties")
        body = resp.json()
        assert isinstance(body["properties"], list)

    def test_filter_by_location_query_param(self):
        resp = client.get("/properties?location=marina")
        assert resp.status_code == 200
        body = resp.json()
        for p in body["properties"]:
            assert "marina" in p["location"].lower()

    def test_filter_by_transaction_type_query_param(self):
        resp = client.get("/properties?transaction_type=rent")
        assert resp.status_code == 200
        body = resp.json()
        for p in body["properties"]:
            assert p["transaction_type"] == "rent"

    def test_filter_by_max_price_query_param(self):
        resp = client.get("/properties?max_price=100000")
        assert resp.status_code == 200
        body = resp.json()
        for p in body["properties"]:
            assert p["price"] <= 100000

    def test_filter_by_bedrooms_query_param(self):
        resp = client.get("/properties?bedrooms=2")
        assert resp.status_code == 200
        body = resp.json()
        for p in body["properties"]:
            assert p["bedrooms"] == 2

    def test_filter_combined_query_params(self):
        resp = client.get("/properties?transaction_type=rent&furnished=true&bedrooms=2")
        assert resp.status_code == 200
        body = resp.json()
        for p in body["properties"]:
            assert p["transaction_type"] == "rent"
            assert p["furnished"] is True
            assert p["bedrooms"] == 2

    # -- GET /properties/locations -------------------------------------------

    def test_locations_endpoint_200(self):
        resp = client.get("/properties/locations")
        assert resp.status_code == 200

    def test_locations_returns_list(self):
        body = client.get("/properties/locations").json()
        assert isinstance(body["locations"], list)
        assert len(body["locations"]) > 0

    def test_locations_sorted(self):
        locations = client.get("/properties/locations").json()["locations"]
        assert locations == sorted(locations)

    # -- GET /properties/types -----------------------------------------------

    def test_types_endpoint_200(self):
        resp = client.get("/properties/types")
        assert resp.status_code == 200

    def test_types_returns_list(self):
        body = client.get("/properties/types").json()
        assert isinstance(body["types"], list)
        assert len(body["types"]) > 0

    # -- GET /properties/{id} ------------------------------------------------

    def test_get_existing_property_200(self):
        resp = client.get("/properties/EV-001")
        assert resp.status_code == 200

    def test_get_existing_property_body(self):
        body = client.get("/properties/EV-001").json()
        assert "property" in body
        assert body["property"]["property_id"] == "EV-001"

    def test_get_missing_property_404(self):
        resp = client.get("/properties/EV-999")
        assert resp.status_code == 404

    def test_get_missing_property_error_detail(self):
        body = client.get("/properties/EV-999").json()
        assert "detail" in body

    def test_property_id_case_insensitive(self):
        """API should handle lowercase IDs gracefully."""
        resp = client.get("/properties/ev-001")
        assert resp.status_code == 200


# ===========================================================================
# Phase 1 regression — health & root
# ===========================================================================

class TestPhase1Regression:
    def test_health_check_still_works(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_root_still_works(self):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "EstateVoice AI" in resp.json()["message"]
