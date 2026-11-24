"""
test_document_loader.py — EstateVoice AI Phase 3

Tests for document_loader.py:
- Loads property documents
- Loads company markdown documents
- Metadata is preserved correctly
- Empty / missing files handled
"""

import pytest
from app.rag.document_loader import (
    Document,
    load_all_documents,
    load_company_documents,
    load_property_documents,
)


class TestPropertyDocumentLoading:
    def test_loads_at_least_30_property_docs(self):
        docs = load_property_documents()
        assert len(docs) >= 30

    def test_all_docs_are_document_instances(self):
        for doc in load_property_documents():
            assert isinstance(doc, Document)

    def test_property_doc_text_is_non_empty(self):
        for doc in load_property_documents():
            assert doc.text.strip() != ""

    def test_property_doc_has_doc_type_property(self):
        for doc in load_property_documents():
            assert doc.metadata["doc_type"] == "property"

    def test_property_doc_has_property_id(self):
        for doc in load_property_documents():
            assert doc.metadata.get("property_id", "").startswith("EV-")

    def test_property_doc_has_location(self):
        for doc in load_property_documents():
            assert doc.metadata.get("location") is not None

    def test_property_doc_has_transaction_type(self):
        for doc in load_property_documents():
            assert doc.metadata.get("transaction_type") in ("buy", "rent")

    def test_property_doc_has_source(self):
        for doc in load_property_documents():
            assert "properties.json" in doc.metadata["source"]

    def test_property_text_contains_title(self):
        docs = load_property_documents()
        # First property is EV-001 — Dubai Marina
        first = next(d for d in docs if d.metadata["property_id"] == "EV-001")
        assert "Dubai Marina" in first.text

    def test_property_text_contains_price(self):
        docs = load_property_documents()
        first = next(d for d in docs if d.metadata["property_id"] == "EV-001")
        assert "AED" in first.text

    def test_property_metadata_has_furnished_flag(self):
        for doc in load_property_documents():
            assert isinstance(doc.metadata.get("furnished"), bool)

    def test_property_metadata_has_bedrooms(self):
        for doc in load_property_documents():
            assert isinstance(doc.metadata.get("bedrooms"), int)


class TestCompanyDocumentLoading:
    def test_loads_6_company_docs(self):
        docs = load_company_documents()
        assert len(docs) == 6

    def test_all_docs_are_document_instances(self):
        for doc in load_company_documents():
            assert isinstance(doc, Document)

    def test_company_doc_text_non_empty(self):
        for doc in load_company_documents():
            assert doc.text.strip() != ""

    def test_company_doc_types_known(self):
        known = {
            "company_profile", "buying_process", "rental_process",
            "faq", "viewing_policy", "documentation_requirements",
        }
        for doc in load_company_documents():
            assert doc.metadata["doc_type"] in known

    def test_company_doc_has_source_path(self):
        for doc in load_company_documents():
            assert doc.metadata["source"].startswith("docs/")
            assert doc.metadata["source"].endswith(".md")

    def test_company_doc_property_id_is_none(self):
        for doc in load_company_documents():
            assert doc.metadata.get("property_id") is None

    def test_faq_doc_exists(self):
        types = {d.metadata["doc_type"] for d in load_company_documents()}
        assert "faq" in types


class TestCombinedLoading:
    def test_load_all_returns_property_plus_company(self):
        all_docs = load_all_documents()
        prop_docs = load_property_documents()
        company_docs = load_company_documents()
        assert len(all_docs) == len(prop_docs) + len(company_docs)

    def test_load_all_has_mixed_doc_types(self):
        all_docs = load_all_documents()
        types = {d.metadata["doc_type"] for d in all_docs}
        assert "property" in types
        assert len(types) > 1
